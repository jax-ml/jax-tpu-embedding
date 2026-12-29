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
"""Primitive sc_sparse_gather."""

import json

import jax
from jax import core
import jax.extend as jex
from jax.extend.mlir.dialects import stablehlo as hlo
from jax.interpreters import mlir
import jax.numpy as jnp

# sc_sparse_gather primitive

sc_sparse_gather_p = jex.core.Primitive("sc_sparse_gather")

PAD_WIDTH = 8


# Abstract evaluation rule for sc_sparse_gather.
def _sc_sparse_gather_abstract_eval(
    row_ptrs: core.ShapedArray,
    indices: core.ShapedArray,
    operand: core.ShapedArray,
    *,
    max_non_zeroes_per_row: int,
):
  """Abstract evaluation for sc_sparse_gather."""
  del max_non_zeroes_per_row
  assert row_ptrs.ndim == 1, "Row pointers must be 1D."
  assert indices.ndim == 1, "Indices must be 1D."
  assert operand.ndim == 2, "Operand must be 2D."
  dtype = operand.dtype
  # output is a 2D array with the same number of rows as the indices and the
  # same number of columns as the operand.
  out_shape = (indices.shape[0], operand.shape[1])
  return core.ShapedArray(out_shape, dtype)


sc_sparse_gather_p.def_abstract_eval(_sc_sparse_gather_abstract_eval)


# Define the mlir lowering rule for the sc_sparse_gather primitive.
def _sc_sparse_gather_lowering(
    ctx,
    row_ptrs: mlir.ir.Value,
    indices: mlir.ir.Value,
    operand: mlir.ir.Value,
    *,
    max_non_zeroes_per_row: int,
):
  """Lowering for sc_sparse_gather on TPU (SparseCore)."""
  out_aval = ctx.avals_out[0]
  out_type = mlir.aval_to_ir_type(ctx.module_context, out_aval)

  csr_tuple = hlo.TupleOp([row_ptrs, indices]).result

  # Target the "SparseGather" operation in SparseCore
  backend_config = json.dumps({
      "device_type": "DEVICE_TYPE_SPARSECORE",
      "csr_config": {
          "max_non_zeroes_per_row": max_non_zeroes_per_row,
          "max_pad_per_row": PAD_WIDTH,
      },
      "sparse_map_row_config": {
          "wait_threshold": 0.5,
      },
  })

  custom_call = hlo.CustomCallOp(
      [out_type],
      [operand, csr_tuple],
      call_target_name=mlir.ir.StringAttr.get("SparseGather"),
      backend_config=mlir.ir.StringAttr.get(backend_config),
      api_version=mlir.ir.IntegerAttr.get(
          mlir.ir.IntegerType.get_signless(32), 1
      ),
  )
  return custom_call.results


mlir.register_lowering(
    sc_sparse_gather_p, _sc_sparse_gather_lowering, platform="tpu"
)


def sc_sparse_gather(
    operand: jax.Array,
    row_ptrs: jax.Array,
    indices: jax.Array,
    max_non_zeroes_per_row: int | None = None,
) -> jax.Array:
  """Gathers rows from a 2D table using a CSR index buffer on SparseCore.

  Each CSR row ``i`` spans ``[round_up(row_ptrs[i - 1], 8), row_ptrs[i])``
  (starting at ``0`` for ``i == 0``), skipping inter-row 8-element alignment
  padding (``PAD_WIDTH``, re-exported as ``SPARSE_GATHER_PAD_WIDTH``) and
  packing gathered rows contiguously into the output buffer.

  Args:
    operand: 2D table of shape ``[vocab_size, dim]`` to gather rows from.
    row_ptrs: 1D ``int32`` CSR row end offsets (length must be a multiple of
      ``PAD_WIDTH``).
    indices: 1D ``int32`` flattened CSR column indices with 8-element row
      alignment padding.
    max_non_zeroes_per_row: Upper bound on elements in any single CSR row.
      Defaults to ``indices.shape[0] // row_ptrs.shape[0]``.

  Returns:
    2D array of shape ``[indices.shape[0], dim]`` holding the gathered rows
    packed contiguously across CSR rows.
  """
  # `jnp.squeeze` without an axis does not support symbolic (polymorphic) dims,
  # so leave 1-D inputs as-is.
  if indices.ndim != 1:
    indices = jnp.atleast_1d(jnp.squeeze(indices))
  if row_ptrs.ndim != 1:
    row_ptrs = jnp.atleast_1d(jnp.squeeze(row_ptrs))
  if max_non_zeroes_per_row is None:
    max_nnz = int(indices.shape[0] // row_ptrs.shape[0])
  else:
    max_nnz = int(max_non_zeroes_per_row)

  return sc_sparse_gather_p.bind(
      row_ptrs, indices, operand, max_non_zeroes_per_row=max_nnz
  )
