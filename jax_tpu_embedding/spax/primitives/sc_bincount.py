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
"""SparseCore bincount operation."""

import jax
import jax.numpy as jnp
from jax_tpu_embedding.spax.primitives.sc_scatter import sc_scatter


def sc_bincount(
    x: jax.Array,
    weights: jax.Array | None = None,
    minlength: int = 0,
    *,
    length: int | None = None,
    indices_are_sorted: bool = False,
) -> jax.Array:
  """Counts occurrences of each value in an integer array on SparseCore.

  This is a SparseCore-compatible implementation of ``jnp.bincount``. Standard
  JAX ``bincount`` lowers through advanced indexing (``array.at[...].add(...)``)
  which expands 1D indices into 2D ``s32[N, 1]`` tensors with an explicit index
  vector dimension, whereas SparseCore scatter lowering only supports 1D
  indices.

  ``sc_bincount`` avoids this by delegating to ``sc_scatter``, maintaining
  rank-1 1D indices for execution on SparseCore.

  Args:
    x: Non-negative integer indices to count.
    weights: Weights for each index, matching the shape of ``x``. When omitted,
      each index has a weight of 1.
    minlength: Minimum length of the output counts array.
    length: Static length of the output counts array. Required for SparseCore
      compilation unless ``minlength > 0``.
    indices_are_sorted: Whether ``x`` is known to be sorted.

  Returns:
    Bincount results of length ``length``.
  """
  if length is None:
    if minlength > 0:
      length = minlength
    else:
      raise ValueError(
          "sc_bincount requires a static `length` parameter for compilation on"
          " SparseCore."
      )
  elif minlength > length:
    length = minlength

  # `jnp.squeeze` without an axis does not support symbolic (polymorphic) dims,
  # so leave 1-D inputs as-is.
  if x.ndim != 1:
    x = jnp.atleast_1d(jnp.squeeze(x))
  if weights is None:
    weights = jnp.ones_like(x, dtype=jnp.int32)
  elif weights.ndim != 1:
    weights = jnp.atleast_1d(jnp.squeeze(weights))

  operand = jnp.zeros((length,), dtype=weights.dtype)
  return sc_scatter(
      operand,
      x,
      weights,
      mode="add",
      indices_are_sorted=indices_are_sorted,
  )
