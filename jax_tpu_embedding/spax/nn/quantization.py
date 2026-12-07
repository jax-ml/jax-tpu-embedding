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
"""Simulated quantization configurations for SparseCore embeddings."""

import abc
import dataclasses
import functools
import math
from typing import override

import jax
import jax.numpy as jnp

# Minimum per-row absmax denominator to prevent division by zero on zero rows.
_ABSMAX_EPS = 1e-7


def _validate_vectors_dtype(vectors: jax.Array) -> None:
  """Ensures simulated quantization receives float32 vectors."""
  if vectors.dtype == jnp.bfloat16:
    raise ValueError(
        "Quantization is not supported for bfloat16 embedding vectors."
    )
  if vectors.dtype != jnp.float32:
    raise ValueError(
        "Quantization is only supported for float32 embedding vectors, got"
        f" {vectors.dtype}."
    )


@functools.partial(jax.custom_vjp, nondiff_argnums=(1, 2, 3))
def _simulate_fixed(
    vectors: jax.Array,
    min_value: float,
    max_value: float,
    num_buckets: int,
) -> jax.Array:
  """Applies fixed-range simulated quantization with round-half-up."""
  min_val = jnp.float32(min_value)
  max_val = jnp.float32(max_value)
  num_steps = jnp.float32(num_buckets - 1)
  q_range = max_val - min_val
  clamped = jax.lax.clamp(min_val, vectors, max_val)
  quantized = jnp.floor(
      (clamped - min_val) * (num_steps / q_range) + jnp.float32(0.5)
  )
  return quantized * (q_range / num_steps) + min_val


def _simulate_fixed_fwd(
    vectors: jax.Array,
    min_value: float,
    max_value: float,
    num_buckets: int,
) -> tuple[jax.Array, None]:
  return _simulate_fixed(vectors, min_value, max_value, num_buckets), None


def _simulate_fixed_bwd(
    min_value: float,
    max_value: float,
    num_buckets: int,
    unused_res: None,
    grad_output: jax.Array,
) -> tuple[jax.Array]:  # pylint: disable=g-one-element-tuple
  del min_value, max_value, num_buckets, unused_res
  return (grad_output,)


_simulate_fixed.defvjp(_simulate_fixed_fwd, _simulate_fixed_bwd)


@functools.partial(jax.custom_vjp, nondiff_argnums=(1,))
def _simulate_absmax(
    vectors: jax.Array,
    num_buckets: int,
) -> jax.Array:
  """Applies per-row dynamic absmax simulated quantization."""
  bound = jnp.float32(math.floor((num_buckets - 1) / 2))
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


def _simulate_absmax_fwd(
    vectors: jax.Array,
    num_buckets: int,
) -> tuple[jax.Array, None]:
  return _simulate_absmax(vectors, num_buckets), None


def _simulate_absmax_bwd(
    num_buckets: int,
    unused_res: None,
    grad_output: jax.Array,
) -> tuple[jax.Array]:  # pylint: disable=g-one-element-tuple
  del num_buckets, unused_res
  return (grad_output,)


_simulate_absmax.defvjp(_simulate_absmax_fwd, _simulate_absmax_bwd)


class QuantizationConfig(metaclass=abc.ABCMeta):
  """Base class for SparseCore embedding quantization configurations."""

  __slots__ = ()

  @property
  @abc.abstractmethod
  def supports_scalar_embeddings(self) -> bool:
    """Whether this quantization config supports 1D scalar embeddings."""
    raise NotImplementedError

  @abc.abstractmethod
  def validate_table(
      self, embedding_dim: int, table_name: str | None = None
  ) -> None:
    """Validates that this quantization config is compatible with the table.

    Args:
      embedding_dim: Width of the embedding table.
      table_name: Optional table name included in error messages when provided.
    """
    raise NotImplementedError

  @abc.abstractmethod
  def simulate(self, vectors: jax.Array) -> jax.Array:
    """Applies simulated quantization to gathered embedding vectors.

    Uses a straight-through estimator (identity gradient) during reverse-mode
    differentiation.

    Args:
      vectors: 2D `[num_vectors, embedding_dim]` float32 embedding vectors.

    Returns:
      Simulated-quantized float32 vectors with the same shape as `vectors`.

    Raises:
      ValueError: If `vectors.dtype` is not `float32`, or if the input shape is
        incompatible with this quantization config.
    """
    raise NotImplementedError


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class FixedQuantizationConfig(QuantizationConfig):
  """Fixed-range (static) simulated quantization configuration.

  Clamps each element into `[min_value, max_value]`, quantizes uniformly into
  `num_buckets` levels using round-half-up (`floor(x + 0.5)`), and dequantizes
  back to `float32`.

  Attributes:
    min_value: Lower bound of the quantization range.
    max_value: Upper bound of the quantization range (must exceed `min_value`).
    num_buckets: Number of discrete quantization levels (must be >= 2).
  """

  min_value: float
  max_value: float
  num_buckets: int = 256

  def __post_init__(self):
    if self.num_buckets < 2:
      raise ValueError(f"num_buckets must be >= 2, got {self.num_buckets}.")
    if not (math.isfinite(self.min_value) and math.isfinite(self.max_value)):
      raise ValueError(
          "Fixed quantization requires finite min_value and max_value, got "
          f"{self.min_value} and {self.max_value}."
      )
    if self.min_value >= self.max_value:
      raise ValueError(
          "Fixed quantization requires min_value < max_value, got "
          f"{self.min_value} and {self.max_value}."
      )

  @property
  @override
  def supports_scalar_embeddings(self) -> bool:
    return True

  @override
  def validate_table(
      self, embedding_dim: int, table_name: str | None = None
  ) -> None:
    del embedding_dim, table_name

  @override
  def simulate(self, vectors: jax.Array) -> jax.Array:
    _validate_vectors_dtype(vectors)
    return _simulate_fixed(
        vectors, self.min_value, self.max_value, self.num_buckets
    )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class AbsmaxQuantizationConfig(QuantizationConfig):
  """Dynamic-range (per-row absmax) simulated quantization configuration.

  Computes each row's maximum absolute value `m = max(max(|row|), 1e-7)`,
  scales symmetrically to `[-bound, bound]` where
  `bound = floor((num_buckets - 1) / 2)`, rounds with `floor(x + 0.5)`, and
  dequantizes back to `float32`.

  Attributes:
    num_buckets: Number of discrete quantization levels (must be >= 3).
  """

  num_buckets: int = 256

  def __post_init__(self):
    # The symmetric integer bound is floor((num_buckets - 1) / 2), which must
    # be positive for the scale to be well-defined.
    if self.num_buckets < 3:
      raise ValueError(f"num_buckets must be >= 3, got {self.num_buckets}.")

  @property
  @override
  def supports_scalar_embeddings(self) -> bool:
    return False

  @override
  def validate_table(
      self, embedding_dim: int, table_name: str | None = None
  ) -> None:
    if embedding_dim == 1:
      table_suffix = (
          f" (table '{table_name}' has embedding_dim=1)" if table_name else ""
      )
      raise ValueError(
          "Dynamic quantization (absmax) is not supported for 1D scalar"
          f" embeddings{table_suffix}."
      )

  @override
  def simulate(self, vectors: jax.Array) -> jax.Array:
    _validate_vectors_dtype(vectors)
    if vectors.ndim != 2:
      raise ValueError(
          "Dynamic quantization (absmax) requires 2D vectors [rows,"
          f" embedding_dim], got shape {vectors.shape}."
      )
    self.validate_table(vectors.shape[-1])
    return _simulate_absmax(vectors, self.num_buckets)
