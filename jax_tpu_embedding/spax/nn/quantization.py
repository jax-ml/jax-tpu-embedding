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
"""Simulated quantization helpers for SparseCore embeddings."""

from collections.abc import Sequence
import functools
import math

import jax
import jax.numpy as jnp
from jax_tpu_embedding.sparsecore.lib.nn import quantization_spec

# Minimum per-row absmax denominator to prevent division by zero on zero rows.
_ABSMAX_EPS = 1e-7


@functools.partial(jax.custom_jvp, nondiff_argnums=(0,))
def simulate(
    config: quantization_spec.QuantizationConfig,
    vectors: jax.Array,
) -> jax.Array:
  """Applies simulated quantization to gathered embedding vectors.

  Uses a straight-through estimator (identity derivative) for both forward- and
  reverse-mode differentiation.

  Args:
    config: Quantization configuration from
      `sparsecore.lib.nn.quantization_spec`.
    vectors: 2D `[num_vectors, embedding_dim]` float32 embedding vectors.

  Returns:
    Simulated-quantized float32 vectors with the same shape as `vectors`.

  Raises:
    ValueError: If `vectors.dtype` is not `float32`, `vectors.ndim` is not 2,
      `config` is unsupported, or the config bounds or table width are invalid.
  """
  if vectors.dtype != jnp.float32:
    raise ValueError(
        "Quantization is only supported for float32 embedding vectors, got"
        f" {vectors.dtype}."
    )
  if vectors.ndim != 2:
    raise ValueError(
        "Quantization requires 2D vectors [rows, embedding_dim], got shape"
        f" {vectors.shape}."
    )
  config.validate_table(vectors.shape[-1])
  if isinstance(config, quantization_spec.FixedQuantizationConfig):
    if not (
        math.isfinite(config.min_value) and math.isfinite(config.max_value)
    ):
      raise ValueError(
          "Fixed quantization requires finite min_value and max_value, got "
          f"{config.min_value} and {config.max_value}."
      )
    min_val = jnp.float32(config.min_value)
    max_val = jnp.float32(config.max_value)
    num_steps = jnp.float32(config.num_buckets - 1)
    q_range = max_val - min_val
    clamped = jax.lax.clamp(min_val, vectors, max_val)
    quantized = jnp.floor(
        (clamped - min_val) * (num_steps / q_range) + jnp.float32(0.5)
    )
    return quantized * (q_range / num_steps) + min_val
  if isinstance(config, quantization_spec.AbsmaxQuantizationConfig):
    bound = jnp.float32(math.floor((config.num_buckets - 1) / 2))
    abs_max = jnp.max(jnp.abs(vectors), axis=-1)
    m_safe = jnp.maximum(abs_max, jnp.float32(_ABSMAX_EPS))
    # Use `broadcast_in_dim` rather than `[:, None]` so no `reshape` op is
    # emitted inside a fused SparseCore region.
    scale = jax.lax.broadcast_in_dim(bound / m_safe, vectors.shape, (0,))
    quantized = jnp.floor(vectors * scale + jnp.float32(0.5))
    inv_scale = jax.lax.broadcast_in_dim(
        m_safe * (jnp.float32(1.0) / bound), vectors.shape, (0,)
    )
    return quantized * inv_scale
  raise ValueError(f"Unsupported quantization config: {config!r}")


@simulate.defjvp
def _simulate_jvp(
    config: quantization_spec.QuantizationConfig,
    primals: Sequence[jax.Array],
    tangents: Sequence[jax.Array],
) -> tuple[jax.Array, jax.Array]:
  (vectors,) = primals
  (tangent,) = tangents
  return simulate(config, vectors), tangent
