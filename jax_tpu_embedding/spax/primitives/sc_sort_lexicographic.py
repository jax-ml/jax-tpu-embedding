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
"""SparseCore SortLexicographic primitive for JAX."""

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

sc_sort_lexicographic_p = jex.core.Primitive("sc_sort_lexicographic")
sc_sort_lexicographic_p.multiple_results = True

_INT32_MAX = 2147483647


def sc_sort_lexicographic(
    row_pointers: jax.Array,
    col_ids: jax.Array,
    *values: jax.Array,
    num_rows: int | None = None,
    max_non_zeroes_per_row: int | None = None,
    key_bitwidth: int = 32,
    is_input_padded: bool = True,
    enable_megacore: bool = False,
    unroll_factor: int = 2,
) -> tuple[jax.Array, ...]:
  """Sorts elements within each CSR row stably by ``col_ids`` on SparseCore.

  Emits the ``SortLexicographic`` SparseCore custom call. Each row ``row_idx``
  in ``[0, num_rows)`` starts at ``0`` (for ``row_idx == 0``) or
  ``(row_pointers[row_idx - 1] + 7) & ~7`` (for ``row_idx > 0`` when
  ``is_input_padded=True``) and ends at ``row_pointers[row_idx]``. Because
  ``SortLexicographic`` uses a stable radix sort, payload elements in
  ``*values`` (such as ``sample_ids`` and ``gains``) preserve their relative
  order for identical ``col_ids``.

  Args:
    row_pointers: Unpadded end offsets of each row (as returned by
      ``sc_coo_to_csr``), with shape ``(padded_row_count,)``.
    col_ids: Column/local IDs to sort by within each row.
    *values: Additional payload arrays of the same length as ``col_ids``,
      permuted alongside ``col_ids``.
    num_rows: Number of logical CSR rows in ``[1, row_pointers.shape[0]]``.
      Defaults to ``row_pointers.shape[0]``.
    max_non_zeroes_per_row: Maximum number of non-zero elements in any single
      CSR row (allocated in ``TileSPMEM``, must be a multiple of 8). Defaults
      to ``col_ids.shape[0]``.
    key_bitwidth: Bitwidth of non-negative keys in ``col_ids`` in ``[1, 32]``.
    is_input_padded: Whether the input CSR rows contain 8-element alignment
      padding (``max_pad_per_row = 8``).
    enable_megacore: Whether to execute in SparseCore MegaCore mode.
    unroll_factor: Loop unroll factor for the SparseCore sort.

  Returns:
    A tuple ``(out_row_pointers, sorted_col_ids, *sorted_values)`` with the same
    shapes and dtypes as ``(row_pointers, col_ids, *values)``.
  """
  if row_pointers.ndim != 1 or row_pointers.dtype != jnp.int32:
    raise ValueError(
        "row_pointers must be a 1D int32 array, got"
        f" shape={row_pointers.shape}, dtype={row_pointers.dtype}"
    )
  if col_ids.ndim != 1 or col_ids.dtype != jnp.int32:
    raise ValueError(
        "col_ids must be a 1D int32 array, got"
        f" shape={col_ids.shape}, dtype={col_ids.dtype}"
    )
  buf_shape = col_ids.shape
  for i, arr in enumerate(values):
    if arr.ndim != 1 or arr.shape != buf_shape:
      raise ValueError(
          f"values[{i}] shape {arr.shape} must be 1D and match {buf_shape}"
      )
    if arr.dtype not in (jnp.int32, jnp.float32):
      raise ValueError(
          f"values[{i}] dtype must be int32 or float32, got {arr.dtype}"
      )
  if num_rows is None:
    num_rows = int(row_pointers.shape[0])
  if max_non_zeroes_per_row is None:
    max_non_zeroes_per_row = int(col_ids.shape[0])
  if key_bitwidth < 1 or key_bitwidth > 32:
    raise ValueError(f"key_bitwidth must be in [1, 32], got {key_bitwidth}")

  return tuple(
      sc_sort_lexicographic_p.bind(
          row_pointers,
          col_ids,
          *values,
          num_rows=num_rows,
          max_non_zeroes_per_row=max_non_zeroes_per_row,
          key_bitwidth=key_bitwidth,
          is_input_padded=is_input_padded,
          enable_megacore=enable_megacore,
          unroll_factor=unroll_factor,
      )
  )


def _sc_sort_lexicographic_abstract_eval(
    row_pointers_aval: core.ShapedArray,
    col_ids_aval: core.ShapedArray,
    *values_avals: core.ShapedArray,
    num_rows: int,
    max_non_zeroes_per_row: int,
    key_bitwidth: int,
    is_input_padded: bool,
    enable_megacore: bool,
    unroll_factor: int,
) -> tuple[core.ShapedArray, ...]:
  """Abstract evaluation rule for `sc_sort_lexicographic`."""
  del num_rows, max_non_zeroes_per_row, key_bitwidth
  del is_input_padded, enable_megacore, unroll_factor
  return (
      core.ShapedArray(row_pointers_aval.shape, row_pointers_aval.dtype),
      core.ShapedArray(col_ids_aval.shape, col_ids_aval.dtype),
      *[core.ShapedArray(aval.shape, aval.dtype) for aval in values_avals],
  )


def _sc_sort_lexicographic_lowering(
    ctx: mlir.LoweringRuleContext,
    row_pointers: ir.Value,
    col_ids: ir.Value,
    *values: ir.Value,
    num_rows: int,
    max_non_zeroes_per_row: int,
    key_bitwidth: int,
    is_input_padded: bool,
    enable_megacore: bool,
    unroll_factor: int,
) -> list[ir.Value]:
  """MLIR lowering for `sc_sort_lexicographic`."""
  del num_rows
  i32_type = ir.IntegerType.get_signless(32)
  api_v1 = ir.IntegerAttr.get(i32_type, 1)

  input_tuple = hlo.TupleOp([row_pointers, col_ids, *values]).result
  result_types = [
      mlir.aval_to_ir_type(ctx.module_context, aval) for aval in ctx.avals_out
  ]
  output_tuple_type = ir.TupleType.get_tuple(result_types)

  csr_config: dict[str, object] = {
      "max_non_zeroes_per_row": max_non_zeroes_per_row,
      "pad_value": _INT32_MAX,
      "max_pad_per_row": 8 if is_input_padded else 1,
  }
  sort_config: dict[str, object] = {
      "key_bitwidth": key_bitwidth,
  }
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
      call_target_name=ir.StringAttr.get("SortLexicographic"),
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
      "Autodiff is not supported for SparseCore SortLexicographic."
  )


def _unsupported_batching(*args: object, **kwargs: object) -> NoReturn:
  del args, kwargs
  raise NotImplementedError(
      "vmap is not supported for SparseCore SortLexicographic."
  )


sc_sort_lexicographic_p.def_impl(
    functools.partial(xla.apply_primitive, sc_sort_lexicographic_p)
)
sc_sort_lexicographic_p.def_abstract_eval(_sc_sort_lexicographic_abstract_eval)
mlir.register_lowering(sc_sort_lexicographic_p, _sc_sort_lexicographic_lowering)
ad.primitive_jvps[sc_sort_lexicographic_p] = _unsupported_autodiff
ad.primitive_transposes[sc_sort_lexicographic_p] = _unsupported_autodiff
batching.primitive_batchers[sc_sort_lexicographic_p] = _unsupported_batching
