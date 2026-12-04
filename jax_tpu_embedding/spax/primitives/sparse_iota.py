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
"""SparseIota primitive for SparseCore."""

from collections.abc import Sequence
import functools
import json

import jax
from jax import core
import jax.extend as jex
from jax.interpreters import mlir
from jax.interpreters import xla
import jax.numpy as jnp

sparse_iota_p = jex.core.Primitive("sparse_iota")
sparse_iota_p.multiple_results = True


def sparse_iota(
    csr_row_pointers: jax.Array,
    *,
    max_non_zeroes: int,
    max_non_zeroes_per_row: int,
    pad_value: int,
    max_pad_per_row: int,
) -> Sequence[jax.Array]:
  """Generates sequential CSR element indices with row padding on SparseCore.

  For each CSR row represented by ``csr_row_pointers``, emits consecutive
  ``int32`` indices across valid elements (counting densely across rows) and
  fills each row's alignment gap up to ``max_pad_per_row`` with ``pad_value``.

  Args:
    csr_row_pointers: 1D ``int32`` CSR row end offsets.
    max_non_zeroes: Static length of the output ``int32`` index buffer.
    max_non_zeroes_per_row: Upper bound on non-zero elements in any single row.
    pad_value: Sentinel integer written into per-row alignment padding slots.
    max_pad_per_row: Alignment width (in elements) applied to each row.

  Returns:
    A 1-element sequence containing the ``[max_non_zeroes]`` ``int32`` CSR
    index array.
  """
  return sparse_iota_p.bind(
      csr_row_pointers,
      max_non_zeroes=max_non_zeroes,
      max_non_zeroes_per_row=max_non_zeroes_per_row,
      pad_value=pad_value,
      max_pad_per_row=max_pad_per_row,
  )


def _sparse_iota_abstract_eval(
    csr_row_pointers,
    *,
    max_non_zeroes: int,
    max_non_zeroes_per_row: int,
    pad_value: int,
    max_pad_per_row: int,
):
  del csr_row_pointers, max_non_zeroes_per_row, pad_value, max_pad_per_row
  return (core.ShapedArray((max_non_zeroes,), jnp.int32),)


def _sparse_iota_lowering(
    ctx,
    csr_row_pointers,
    *,
    max_non_zeroes: int,
    max_non_zeroes_per_row: int,
    pad_value: int,
    max_pad_per_row: int,
):
  """Lowering for SparseIota."""
  del max_non_zeroes
  result_type = mlir.aval_to_ir_type(ctx.module_context, ctx.avals_out[0])

  backend_config = json.dumps({
      "device_type": "DEVICE_TYPE_SPARSECORE",
      "csr_config": {
          "max_non_zeroes_per_row": max_non_zeroes_per_row,
          "pad_value": pad_value,
          "max_pad_per_row": max_pad_per_row,
      },
      "sparse_map_row_config": {
          "wait_threshold": 0.5,
      },
  })

  return jax.ffi.ffi_lowering(
      "SparseIota",
      result_types=[result_type],
      api_version=1,
      backend_config=backend_config,
      skip_ffi_layout_processing=True,
  )(ctx, csr_row_pointers)


sparse_iota_p.def_abstract_eval(_sparse_iota_abstract_eval)

sparse_iota_p.def_impl(functools.partial(xla.apply_primitive, sparse_iota_p))

mlir.register_lowering(
    sparse_iota_p,
    _sparse_iota_lowering,
)
