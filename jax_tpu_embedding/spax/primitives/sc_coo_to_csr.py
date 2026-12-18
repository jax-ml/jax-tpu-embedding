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
"""SparseCore CooToCsr primitive for JAX."""

import functools
import json
from typing import NoReturn

import jax
from jax import core
import jax.extend as jex
from jax.extend.mlir import ir
from jax.extend.mlir.dialects import stablehlo as hlo
from jax.interpreters import ad
from jax.interpreters import batching
from jax.interpreters import mlir
from jax.interpreters import xla
import jax.numpy as jnp

sc_coo_to_csr_p = jex.core.Primitive("sc_coo_to_csr")
sc_coo_to_csr_p.multiple_results = True

_INT32_MAX = 2147483647


def sc_coo_to_csr(
    row_ids: jax.Array,
    *values: jax.Array,
    num_rows: int,
    padded_row_count: int | None = None,
    max_non_zeroes_per_row: int | None = None,
    dynamic_size: jax.Array | None = None,
    is_input_padded: bool = False,
    merge_row_and_col_ids: bool = False,
    num_col_ids: int | None = None,
    enable_megacore: bool = False,
    unroll_factor: int = 2,
) -> tuple[jax.Array, ...]:
  """Groups 1D COO arrays into CSR rows by ``row_ids`` on SparseCore.

  Emits the ``CooToCsr`` SparseCore custom call. When ``dynamic_size`` is
  provided, each 1D input buffer is wrapped in a ``ConvertStaticToDynamic``
  custom call so that ``CooToCsr`` operates on the active prefix
  ``[0 : dynamic_size]`` and injects 8-element HBM alignment padding
  (``INT_MAX``) at the end of each row. When ``is_input_padded=True``, entries
  with ``row_ids == INT_MAX`` inside the active prefix are ignored when
  computing row metadata and sorted to the end.

  Args:
    row_ids: Destination row IDs in ``[0, num_rows)`` (or ``INT_MAX`` for
      masked/padding entries when ``is_input_padded=True``).
    *values: Additional payload arrays of the same length as ``row_ids``,
      permuted alongside ``row_ids``. The first array in ``values`` is treated
      as ``col_ids`` (``local_ids``).
    num_rows: Number of logical CSR rows (e.g. ``num_sparsecores``). Must be in
      ``[1, padded_row_count]``.
    padded_row_count: Physical length of the output ``row_pointers`` array (must
      be a multiple of 8, or 16 when ``enable_megacore=True``). Defaults to
      ``max(16, ((num_rows + 15) // 16) * 16)``.
    max_non_zeroes_per_row: Maximum number of non-zero elements expected in any
      single CSR row. Defaults to ``row_ids.shape[0]``.
    dynamic_size: Active prefix length (must be a multiple of 8). When provided,
      the static length of ``row_ids`` must be at least
      ``dynamic_size + padded_row_count * 8``.
    is_input_padded: Whether ``row_ids`` can contain ``INT_MAX`` padding entries
      within the active prefix.
    merge_row_and_col_ids: Whether to merge ``row_ids`` and ``values[0]``
      (``col_ids``) into a single 32-bit sort key so that each row is also
      sorted by ``col_ids`` inside ``CooToCsr``.
    num_col_ids: Upper bound on ``col_ids`` (``shard_vocab_size``) used when
      ``merge_row_and_col_ids=True``.
    enable_megacore: Whether to execute in SparseCore MegaCore mode.
    unroll_factor: Loop unroll factor for the SparseCore sort.

  Returns:
    A tuple ``(row_pointers, *sorted_values)`` where ``row_pointers`` has shape
    ``(padded_row_count,)`` containing the unpadded end offsets of each row,
    and ``sorted_values`` are the permuted ``values`` arrays with each row
    aligned to an 8-element boundary.
  """
  if row_ids.ndim != 1 or row_ids.dtype != jnp.int32:
    raise ValueError(
        "row_ids must be a 1D int32 array, got"
        f" shape={row_ids.shape}, dtype={row_ids.dtype}"
    )
  if not values:
    raise ValueError("sc_coo_to_csr requires at least one value array")
  for i, arr in enumerate(values):
    if arr.shape != row_ids.shape:
      raise ValueError(
          f"values[{i}] shape {arr.shape} must match row_ids shape"
          f" {row_ids.shape}"
      )
    if arr.dtype not in (jnp.int32, jnp.float32):
      raise ValueError(
          f"values[{i}] dtype must be int32 or float32, got {arr.dtype}"
      )
  if padded_row_count is None:
    padded_row_count = max(16, ((num_rows + 15) // 16) * 16)
  if num_rows <= 0 or num_rows > padded_row_count:
    raise ValueError(
        f"num_rows ({num_rows}) must be in [1, {padded_row_count}]"
    )
  if max_non_zeroes_per_row is None:
    max_non_zeroes_per_row = int(row_ids.shape[0])
  if merge_row_and_col_ids and num_col_ids is None:
    raise ValueError(
        "num_col_ids must be specified when merge_row_and_col_ids=True"
    )
  if dynamic_size is not None:
    if dynamic_size.ndim != 0 or dynamic_size.dtype != jnp.int32:
      raise ValueError(
          "dynamic_size must be a scalar int32 array, got"
          f" shape={dynamic_size.shape}, dtype={dynamic_size.dtype}"
      )
    operands = [dynamic_size, row_ids, *values]
    has_dynamic_size = True
  else:
    operands = [row_ids, *values]
    has_dynamic_size = False

  return tuple(
      sc_coo_to_csr_p.bind(
          *operands,
          num_rows=num_rows,
          padded_row_count=padded_row_count,
          max_non_zeroes_per_row=max_non_zeroes_per_row,
          has_dynamic_size=has_dynamic_size,
          is_input_padded=is_input_padded,
          merge_row_and_col_ids=merge_row_and_col_ids,
          num_col_ids=num_col_ids,
          enable_megacore=enable_megacore,
          unroll_factor=unroll_factor,
      )
  )


def _sc_coo_to_csr_abstract_eval(
    *avals: core.ShapedArray,
    num_rows: int,
    padded_row_count: int,
    max_non_zeroes_per_row: int,
    has_dynamic_size: bool,
    is_input_padded: bool,
    merge_row_and_col_ids: bool,
    num_col_ids: int | None,
    enable_megacore: bool,
    unroll_factor: int,
) -> tuple[core.ShapedArray, ...]:
  """Abstract evaluation rule for `sc_coo_to_csr`."""
  del num_rows, max_non_zeroes_per_row, is_input_padded
  del merge_row_and_col_ids, num_col_ids, enable_megacore, unroll_factor
  value_avals = avals[2:] if has_dynamic_size else avals[1:]
  row_ptrs_aval = core.ShapedArray((padded_row_count,), jnp.int32)
  return (
      row_ptrs_aval,
      *[core.ShapedArray(aval.shape, aval.dtype) for aval in value_avals],
  )


def _sc_coo_to_csr_lowering(
    ctx: mlir.LoweringRuleContext,
    *operands: ir.Value,
    num_rows: int,
    padded_row_count: int,
    max_non_zeroes_per_row: int,
    has_dynamic_size: bool,
    is_input_padded: bool,
    merge_row_and_col_ids: bool,
    num_col_ids: int | None,
    enable_megacore: bool,
    unroll_factor: int,
) -> list[ir.Value]:
  """MLIR lowering for `sc_coo_to_csr`."""
  del num_rows, padded_row_count
  i32_type = ir.IntegerType.get_signless(32)
  api_v1 = ir.IntegerAttr.get(i32_type, 1)

  if has_dynamic_size:
    dyn_size_val = operands[0]
    coo_operands = list(operands[1:])
    dyn_backend_cfg: dict[str, object] = {
        "device_type": "DEVICE_TYPE_SPARSECORE",
    }
    if enable_megacore:
      dyn_backend_cfg["sparse_core_config"] = {"enable_megacore": True}
    dyn_backend_attr = ir.StringAttr.get(json.dumps(dyn_backend_cfg))
    wrapped_operands = []
    for op in coo_operands:
      op_type = ir.RankedTensorType(op.type)
      bound = op_type.shape[0]
      encoding = ir.Attribute.parse(f"#stablehlo.bounds<{bound}>")
      dyn_type = ir.RankedTensorType.get(
          [ir.ShapedType.get_dynamic_size()],
          op_type.element_type,
          encoding=encoding,
      )
      dyn_op = hlo.CustomCallOp(
          [dyn_type],
          [op, dyn_size_val],
          call_target_name=ir.StringAttr.get("ConvertStaticToDynamic"),
          backend_config=dyn_backend_attr,
          api_version=api_v1,
      ).result
      wrapped_operands.append(dyn_op)
  else:
    wrapped_operands = list(operands)

  input_tuple = hlo.TupleOp(wrapped_operands).result
  result_types = [
      mlir.aval_to_ir_type(ctx.module_context, aval) for aval in ctx.avals_out
  ]
  output_tuple_type = ir.TupleType.get_tuple(result_types)

  csr_config: dict[str, object] = {
      "max_non_zeroes_per_row": max_non_zeroes_per_row,
      "pad_value": _INT32_MAX,
  }
  sort_config: dict[str, object] = {
      "merge_row_and_col_ids": merge_row_and_col_ids,
      "is_input_padded": is_input_padded,
  }
  if num_col_ids is not None:
    sort_config["num_col_ids"] = num_col_ids

  backend_config: dict[str, object] = {
      "device_type": "DEVICE_TYPE_SPARSECORE",
      "csr_config": csr_config,
      "sort_config": sort_config,
      "loop_config": {
          "loop_order": [0],
          "unrolled_loops": [
              {"unroll_dimension": 0, "unroll_factor": unroll_factor}
          ],
      },
  }
  if enable_megacore:
    backend_config["sparse_core_config"] = {"enable_megacore": True}

  call_op = hlo.CustomCallOp(
      [output_tuple_type],
      [input_tuple],
      call_target_name=ir.StringAttr.get("CooToCsr"),
      backend_config=ir.StringAttr.get(json.dumps(backend_config)),
      api_version=api_v1,
  )
  return [
      hlo.GetTupleElementOp(
          call_op.result, ir.IntegerAttr.get(i32_type, i)
      ).result
      for i in range(len(result_types))
  ]


def _unsupported_autodiff(*args: object, **kwargs: object) -> NoReturn:
  del args, kwargs
  raise NotImplementedError(
      "Autodiff is not supported for SparseCore CooToCsr."
  )


def _unsupported_batching(*args: object, **kwargs: object) -> NoReturn:
  del args, kwargs
  raise NotImplementedError("vmap is not supported for SparseCore CooToCsr.")


sc_coo_to_csr_p.def_impl(
    functools.partial(xla.apply_primitive, sc_coo_to_csr_p)
)
sc_coo_to_csr_p.def_abstract_eval(_sc_coo_to_csr_abstract_eval)
mlir.register_lowering(sc_coo_to_csr_p, _sc_coo_to_csr_lowering)
ad.primitive_jvps[sc_coo_to_csr_p] = _unsupported_autodiff
ad.primitive_transposes[sc_coo_to_csr_p] = _unsupported_autodiff
batching.primitive_batchers[sc_coo_to_csr_p] = _unsupported_batching
