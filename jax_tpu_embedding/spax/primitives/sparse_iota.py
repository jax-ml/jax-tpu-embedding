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
    csr_row_pointers,
    *,
    max_non_zeroes: int,
    max_non_zeroes_per_row: int,
    pad_value: int,
    max_pad_per_row: int,
    wait_threshold: float = 0.5,
):
  """Applies SparseIota to a CSR matrix represented by its row pointers.

  Args:
    csr_row_pointers: Row pointers of the sparse matrix.
    max_non_zeroes: Maximum total number of non-zero elements.
    max_non_zeroes_per_row: Maximum number of non-zeros per row.
    pad_value: Value used for padding elements.
    max_pad_per_row: Maximum padding applied per row.
    wait_threshold: Synchronization wait threshold.

  Returns:
    A tuple containing the result of SparseIota.
  """
  return sparse_iota_p.bind(
      csr_row_pointers,
      max_non_zeroes=max_non_zeroes,
      max_non_zeroes_per_row=max_non_zeroes_per_row,
      pad_value=pad_value,
      max_pad_per_row=max_pad_per_row,
      wait_threshold=wait_threshold,
  )


def _sparse_iota_abstract_eval(
    csr_row_pointers,
    *,
    max_non_zeroes: int,
    max_non_zeroes_per_row: int,
    pad_value: int,
    max_pad_per_row: int,
    wait_threshold: float,
):
  del csr_row_pointers, max_non_zeroes_per_row, pad_value
  del max_pad_per_row, wait_threshold
  return (core.ShapedArray((max_non_zeroes,), jnp.int32),)


def _sparse_iota_lowering(
    ctx,
    csr_row_pointers,
    *,
    max_non_zeroes: int,
    max_non_zeroes_per_row: int,
    pad_value: int,
    max_pad_per_row: int,
    wait_threshold: float,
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
          "wait_threshold": wait_threshold,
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
