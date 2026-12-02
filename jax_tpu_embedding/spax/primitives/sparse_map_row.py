# Copyright 2024 The JAX SC Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""SparseMapRow generic primitive for SparseCore."""

from collections.abc import Callable, Sequence
import functools
import json
from typing import Any, Literal

import jax
from jax import core
import jax.extend as jex
from jax.extend import source_info_util
from jax.extend.mlir import ir
from jax.extend.mlir.dialects import func as func_dialect
from jax.extend.mlir.dialects import stablehlo as hlo
from jax.interpreters import mlir
from jax.interpreters import xla
import jax.numpy as jnp

_INT32_MAX = int(jnp.iinfo(jnp.int32).max)

sparse_map_row_p = jex.core.Primitive("sparse_map_row")
sparse_map_row_p.multiple_results = True


def sparse_map_row(
    f: Callable[..., Any],
    csrs: tuple[Any, ...] | Sequence[tuple[Any, ...]],
    *dense_args: Any,
    max_non_zeroes_per_row: int | None = None,
    output_format: Literal["csr", "ell"] = "csr",
    pad_value: int = _INT32_MAX,
    extra_backend_configs: dict[str, Any] | None = None,
) -> Any:
  """Applies a generic custom function to each row of a sparse matrix in CSR format.

  Args:
    f: JAX-traceable function that takes `(row_idx, nnz, cols, values, *args)`
      and returns `(new_cols, new_values)`. `cols` and `values` hold one row,
      i.e. their leading dimension is `max_non_zeroes_per_row`.
    csrs: A single tuple `(row_ptrs, indices, ...)` or a sequence of such tuples
      representing the CSR matrices for the mapped function.
    *dense_args: The remaining operands, which are scalars or dense vectors.
    max_non_zeroes_per_row: Upper bound on the number of elements in any row of
      the input CSR matrices; sizes the per-row buffers `f` sees and the
      SparseCore tile memory. Defaults to the whole column buffer, i.e. no
      bound. Rows holding more elements are truncated.
    output_format: `"csr"` lays the outputs of `f` out like the input columns,
      so each has the input column shape and shares the input row pointers.
      `"ell"` stores row `i`'s outputs in row `i` of `[num_rows, ...]` tables
      (XLA ELL format), whose leading output dimension bounds the elements per
      row; the row sizes replace the row pointers and are the number of elements
      the scatter producing `f`'s first output wrote (or the input row size when
      it is not a scatter).
    pad_value: Sentinel integer written by `SparseMapRow` into the padded tail
      of each row's `cols` (and into the alignment gap of 1D integer CSR
      outputs). Defaults to `INT32_MAX` (`2147483647`).
    extra_backend_configs: Extra backend configurations as a dictionary.

  Returns:
    A tuple containing:
      - row_ptrs: The row pointers (CSR) or row sizes (ELL) of the output sparse
        matrix.
      - new_cols: The new column indices returned by `f`.
      - new_values: The new values returned by `f` (if any).
  """
  if isinstance(csrs, tuple) and not isinstance(csrs[0], tuple):
    csrs = [csrs]
  if output_format not in ("csr", "ell"):
    raise ValueError(
        f"output_format must be 'csr' or 'ell', got {output_format!r}."
    )

  csr_lengths = tuple(len(c) for c in csrs)
  csr_args = []
  for c in csrs:
    csr_args.extend(c)

  # Build arguments for the mapped function.
  row_idx_struct = jax.ShapeDtypeStruct((), jnp.int32)
  structs = [row_idx_struct]
  for c in csrs:
    # nnz
    structs.append(jax.ShapeDtypeStruct((), jnp.int32))
    # cols and vals, one row at a time.
    row_size = max_non_zeroes_per_row or c[1].shape[0]
    for i in range(1, len(c)):
      structs.append(
          jax.ShapeDtypeStruct((row_size, *c[i].shape[1:]), c[i].dtype)
      )

  # Extra arguments for the mapped function.
  args_structs = [
      jax.ShapeDtypeStruct(jnp.shape(a), jax.dtypes.result_type(a))
      for a in dense_args
  ]
  structs.extend(args_structs)

  closed_jaxpr = jax.make_jaxpr(f)(*structs)

  backend_configs = (
      json.dumps(extra_backend_configs) if extra_backend_configs else None
  )

  return sparse_map_row_p.bind(
      *csr_args,
      *dense_args,
      *closed_jaxpr.consts,
      jaxpr=closed_jaxpr,
      num_consts=len(closed_jaxpr.consts),
      csr_lengths=csr_lengths,
      max_non_zeroes_per_row=max_non_zeroes_per_row,
      output_format=output_format,
      pad_value=int(pad_value),
      extra_backend_configs=backend_configs,
  )


def _sparse_map_row_abstract_eval(
    *args,
    jaxpr,
    num_consts,
    csr_lengths,
    max_non_zeroes_per_row,
    output_format: Literal["csr", "ell"] = "csr",
    pad_value: int = _INT32_MAX,
    extra_backend_configs=None,
):
  """Evaluates abstract output shapes and dtypes for `sparse_map_row`."""
  del num_consts, csr_lengths, max_non_zeroes_per_row
  del pad_value, extra_backend_configs
  row_ptrs, cols = args[0], args[1]
  if output_format == "ell":
    # One `f` output per row.
    outs = [
        core.ShapedArray((row_ptrs.shape[0], *out.shape), out.dtype)
        for out in jaxpr.out_avals
    ]
  elif output_format == "csr":
    # `f`'s outputs laid out like the input columns.
    outs = [
        core.ShapedArray((cols.shape[0], *out.shape[1:]), out.dtype)
        for out in jaxpr.out_avals
    ]
  else:
    raise ValueError(
        f"output_format must be 'csr' or 'ell', got {output_format!r}."
    )
  return (core.ShapedArray(row_ptrs.shape, row_ptrs.dtype), *outs)


def _sparse_map_row_lowering(
    ctx,
    *args,
    jaxpr,
    num_consts,
    csr_lengths,
    max_non_zeroes_per_row,
    output_format: Literal["csr", "ell"] = "csr",
    pad_value: int = _INT32_MAX,
    extra_backend_configs=None,
):
  """Lowers the sparse_map_row primitive to MLIR."""
  del output_format  # XLA infers ELL from the rank-2 columns output.
  result_types = [
      mlir.aval_to_ir_type(ctx.module_context, out) for out in ctx.avals_out
  ]
  operands = args[:-num_consts] if num_consts > 0 else args
  consts = args[-num_consts:] if num_consts > 0 else []

  total_csr = sum(csr_lengths)
  csr_args = operands[:total_csr]
  dense_args = operands[total_csr:]

  backend_config = {
      "device_type": "DEVICE_TYPE_SPARSECORE",
      "csr_config": {
          "max_non_zeroes_per_row": (
              max_non_zeroes_per_row or ctx.avals_in[1].shape[0]
          ),
          "pad_value": int(pad_value),
      },
      "sparse_map_row_config": {
          "is_output_parallel": True,
          "result_row_pointer_op_index": 0,
      },
  }

  if extra_backend_configs:
    backend_config.update(json.loads(extra_backend_configs))

  computation_name = f"sparse_map_row_wrapper_{id(jaxpr)}"

  # Types for mapped function lowering.
  const_types = [
      mlir.aval_to_ir_type(ctx.module_context, c.aval) for c in jaxpr.constvars
  ]
  row_idx_type = ir.RankedTensorType.get([], ir.IntegerType.get_signless(32))
  non_zeroes_type = ir.RankedTensorType.get([], ir.IntegerType.get_signless(32))

  # The mapped function sees one row of each CSR component at a time.
  in_avals = iter(jaxpr.in_avals[1:])
  wrapper_input_types: list[ir.Type] = [row_idx_type]
  for length in csr_lengths:
    wrapper_input_types.append(non_zeroes_type)
    next(in_avals)  # nnz
    for _ in range(1, length):
      wrapper_input_types.append(
          mlir.aval_to_ir_type(ctx.module_context, next(in_avals))
      )

  arg_types = [
      mlir.aval_to_ir_type(ctx.module_context, ctx.avals_in[total_csr + i])
      for i in range(len(dense_args))
  ]

  wrapper_input_types.extend(const_types)
  wrapper_input_types.extend(arg_types)

  output_types = [
      mlir.aval_to_ir_type(ctx.module_context, a) for a in jaxpr.out_avals
  ]

  # Create the wrapper function.
  wrapper_func = func_dialect.FuncOp(
      computation_name,
      (
          wrapper_input_types,
          [ir.TupleType.get_tuple(output_types)],
      ),
      ip=ctx.module_context.ip,
      visibility="private",
  )

  entry_block = wrapper_func.add_entry_block()
  with ir.InsertionPoint(entry_block):
    wa = list(entry_block.arguments)

    # row id and csr args
    num_csr_args = sum(csr_lengths) + 1
    inner_args = wa[:num_csr_args]

    in_args = inner_args + wa[num_csr_args + len(consts) :]
    consts_wa = wa[num_csr_args : num_csr_args + len(consts)]

    # Inline the jaxpr directly into this block using jaxpr_subcomp

    name_stack = source_info_util.NameStack()
    tokens_in = mlir.TokenSet()

    # Format for jaxpr_subcomp: consts, *args
    # jaxpr_subcomp expects each element to be an IrValues (either ir.Value or
    # tuple of multiple values).
    # Since all our arguments correspond to single arrays/scalars, they are just
    # ir.Value.

    out_vals, _ = mlir.jaxpr_subcomp(
        ctx.module_context,
        jaxpr.jaxpr,
        name_stack,
        tokens_in,
        consts_wa,
        *in_args,
        dim_var_values=[],
        const_lowering={},
        outer_traceback=None,
    )

    # out_vals is a list of IrValues. Flatten into a list of ir.Value
    flat_out_vals = []
    for v in out_vals:
      if isinstance(v, (list, tuple)):
        flat_out_vals.extend(v)
      else:
        flat_out_vals.append(v)

    result_tuple = hlo.tuple(flat_out_vals)
    func_dialect.ReturnOp([result_tuple])

  # Input CSRs in hlo tuple format.
  csr_inputs = []
  idx = 0
  for length in csr_lengths:
    csr_inputs.append(hlo.tuple(csr_args[idx : idx + length]))
    idx += length

  return jax.ffi.ffi_lowering(
      "SparseMapRow",
      result_types=result_types,
      api_version=1,
      backend_config=json.dumps(backend_config),
      skip_ffi_layout_processing=True,
      called_computations=[computation_name],
  )(ctx, *csr_inputs, *consts, *dense_args)


sparse_map_row_p.def_abstract_eval(_sparse_map_row_abstract_eval)
sparse_map_row_p.def_impl(
    functools.partial(xla.apply_primitive, sparse_map_row_p)
)
mlir.register_lowering(sparse_map_row_p, _sparse_map_row_lowering)
