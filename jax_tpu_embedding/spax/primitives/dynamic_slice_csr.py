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
"""The DynamicSliceCsr primitive for SparseCore."""

from collections.abc import Sequence
import functools
import json
import jax
from jax import core
import jax.extend as jex
from jax.interpreters import mlir
from jax.interpreters import xla
import jax.numpy as jnp

# Define the DynamicSliceCsr primitive
dynamic_slice_csr_p = jex.core.Primitive("dynamic_slice_csr")
dynamic_slice_csr_p.multiple_results = True


################################################################################
# Functions used by callers.
################################################################################
def dynamic_slice_csr(
    csr_row_pointers: jax.Array,
    minibatch_ptr: jax.typing.ArrayLike,
    csr_pointer_size: jax.typing.ArrayLike,
    num_minibatches: int,
) -> Sequence[jax.Array]:
  """Slices CSR row pointers for a specific SparseCore minibatch.

  Args:
    csr_row_pointers: 1D ``int32`` array of concatenated row pointers across
      all minibatches.
    minibatch_ptr: ``int32`` scalar index where the current minibatch starts in
      ``csr_row_pointers``.
    csr_pointer_size: ``int32`` scalar number of rows in the minibatch.
    num_minibatches: Static number of minibatches partitioning
      ``csr_row_pointers``.

  Returns:
    A 3-element sequence ``[sliced_row_pointers, begin_ptr, end_ptr]``, where
    ``sliced_row_pointers`` has shape
    ``[csr_row_pointers.shape[0] // num_minibatches]`` (``int32``), and
    ``begin_ptr`` / ``end_ptr`` are ``int32`` scalars giving the element range
    of the minibatch in the CSR column buffer.
  """
  return dynamic_slice_csr_p.bind(
      csr_row_pointers,
      minibatch_ptr,
      csr_pointer_size,
      num_minibatches=num_minibatches,
  )


################################################################################
# Internal functions to implement the primitive.
################################################################################
def _dynamic_slice_csr_abstract_eval(
    csr_row_pointers,
    minibatch_ptr,
    csr_pointer_size,
    *,
    num_minibatches: int,
):
  """Specifies the output shapes and dtypes."""
  del minibatch_ptr, csr_pointer_size
  # Returns (sliced_row_pointers, begin_ptr, end_ptr), where the output row
  # pointers hold one minibatch slice (total length // num_minibatches).
  return (
      core.ShapedArray(
          (csr_row_pointers.shape[0] // num_minibatches,), jnp.int32
      ),
      core.ShapedArray((), jnp.int32),
      core.ShapedArray((), jnp.int32),
  )


def _dynamic_slice_csr_lowering(
    ctx,
    csr_row_pointers,
    minibatch_ptr,
    csr_pointer_size,
    *,
    num_minibatches: int,
):
  """Lowers the primitive to a CustomCall for XLA."""
  del num_minibatches
  out_aval_ptrs, out_aval_begin, out_aval_end = ctx.avals_out

  result_types = [
      mlir.aval_to_ir_type(ctx.module_context, out_aval_ptrs),
      mlir.aval_to_ir_type(ctx.module_context, out_aval_begin),
      mlir.aval_to_ir_type(ctx.module_context, out_aval_end),
  ]

  # Target the "DynamicSliceCsr" operation in SparseCore
  backend_config = json.dumps({
      "device_type": "DEVICE_TYPE_SPARSECORE",
  })

  return jax.ffi.ffi_lowering(
      "DynamicSliceCsr",
      result_types=result_types,
      api_version=1,
      backend_config=backend_config,
      skip_ffi_layout_processing=True,
  )(ctx, csr_row_pointers, minibatch_ptr, csr_pointer_size)


################################################################################
# Register the primitive.
################################################################################
dynamic_slice_csr_p.def_abstract_eval(_dynamic_slice_csr_abstract_eval)

dynamic_slice_csr_p.def_impl(
    functools.partial(xla.apply_primitive, dynamic_slice_csr_p)
)

mlir.register_lowering(
    dynamic_slice_csr_p,
    _dynamic_slice_csr_lowering,
)
