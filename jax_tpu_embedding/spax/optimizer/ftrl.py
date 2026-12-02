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
"""SPAX FTRL optimizer implementing FusedOptimizer."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax_tpu_embedding.spax import primitives
from jax_tpu_embedding.spax.optimizer.base import FusedOptimizer


class FTRLState(NamedTuple):
  """State of the FTRL optimizer.

  Attributes:
    accumulator: Squared gradient accumulator.
    linear: Linear weight accumulator.
  """

  accumulator: jax.Array
  linear: jax.Array


class FTRL(FusedOptimizer):
  """FTRL (Follow The Regularized Leader) optimizer with per-row updates.

  Attributes:
    learning_rate: Step size multiplier for updates.
    learning_rate_power: Exponent controlling how the learning rate decreases
      with the accumulator (must be negative, typically -0.5).
    initial_accumulator_value: Initial value for the squared gradient
      accumulator (must be positive).
    initial_linear_value: Initial value for the linear accumulator.
    l1_regularization_strength: L1 regularization strength (must be
      non-negative).
    l2_regularization_strength: L2 regularization strength (must be
      non-negative).
    beta: Beta value added to the denominator for stability.
    multiply_linear_by_learning_rate: Whether the linear state is pre-scaled by
      the learning rate in the update equations.
  """

  def __init__(
      self,
      learning_rate: float = 0.1,
      learning_rate_power: float = -0.5,
      initial_accumulator_value: float = 0.1,
      initial_linear_value: float = 0.0,
      l1_regularization_strength: float = 0.0,
      l2_regularization_strength: float = 0.0,
      beta: float = 0.0,
      multiply_linear_by_learning_rate: bool = False,
  ):
    """Initializes the FTRL optimizer."""
    if initial_accumulator_value <= 0.0:
      raise ValueError(
          "initial_accumulator_value must be positive, got"
          f" {initial_accumulator_value}"
      )
    if learning_rate_power >= 0.0:
      raise ValueError(
          f"learning_rate_power must be negative, got {learning_rate_power}"
      )
    if l1_regularization_strength < 0.0:
      raise ValueError(
          "l1_regularization_strength must be non-negative, got"
          f" {l1_regularization_strength}"
      )
    if l2_regularization_strength < 0.0:
      raise ValueError(
          "l2_regularization_strength must be non-negative, got"
          f" {l2_regularization_strength}"
      )
    self.learning_rate = learning_rate
    self.learning_rate_power = learning_rate_power
    self.initial_accumulator_value = initial_accumulator_value
    self.initial_linear_value = initial_linear_value
    self.l1_regularization_strength = l1_regularization_strength
    self.l2_regularization_strength = l2_regularization_strength
    self.beta = beta
    self.multiply_linear_by_learning_rate = multiply_linear_by_learning_rate

  def init(self, param: jax.Array) -> FTRLState:
    """Initializes accumulator and linear slot arrays."""
    accumulator = jnp.full_like(param, self.initial_accumulator_value)
    if self.initial_linear_value == 0.0:
      linear = jnp.zeros_like(param)
    else:
      linear = jnp.full_like(param, self.initial_linear_value)
    return FTRLState(accumulator=accumulator, linear=linear)

  def _compute_update(
      self,
      param: jax.Array,
      accumulator: jax.Array,
      linear: jax.Array,
      grad: jax.Array,
  ) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Computes updated parameter, accumulator, and linear values."""
    new_accum = accumulator + grad * grad
    if self.learning_rate_power == -0.5:
      p_old = jnp.sqrt(accumulator)
      p_new = jnp.sqrt(new_accum)
    else:
      p_old = jnp.power(accumulator, -self.learning_rate_power)
      p_new = jnp.power(new_accum, -self.learning_rate_power)
    delta_p = p_new - p_old

    if self.multiply_linear_by_learning_rate:
      new_linear = linear + self.learning_rate * grad - delta_p * param
      scale = self.learning_rate
      denominator = (
          p_new
          + 2.0 * self.learning_rate * self.l2_regularization_strength
          + self.beta
      )
    else:
      new_linear = linear + grad - (delta_p / self.learning_rate) * param
      scale = 1.0
      denominator = (
          p_new + self.beta
      ) / self.learning_rate + 2.0 * self.l2_regularization_strength

    if self.l1_regularization_strength == 0.0:
      numerator = -new_linear
    else:
      l1_scaled = self.l1_regularization_strength * scale
      if isinstance(l1_scaled, jax.Array) and l1_scaled.ndim == 0:
        # Broadcast before negation to avoid 0-D negate on SparseCore.
        l1_scaled = jnp.broadcast_to(l1_scaled, new_linear.shape)
      numerator = jnp.clip(new_linear, -l1_scaled, l1_scaled) - new_linear

    new_param = numerator / denominator
    return new_param, new_accum, new_linear

  def apply_row_update(
      self,
      param: jax.Array,
      state: FTRLState,
      grad: jax.Array,
  ) -> tuple[jax.Array, FTRLState]:
    """Single-row FTRL update."""
    return self.apply_update(param, state, grad)

  def apply_sparse_update(
      self,
      param: jax.Array,
      state: FTRLState,
      scatter_indices: jax.Array,
      grad_vectors: jax.Array,
      *,
      pad_value: int | None = None,
  ) -> tuple[jax.Array, FTRLState]:
    """Gathers active parameter and slot rows, updates, and scatters back."""
    param_active = primitives.sc_gather(
        param, scatter_indices, pad_value=pad_value
    )
    accum_active = primitives.sc_gather(
        state.accumulator, scatter_indices, pad_value=pad_value
    )
    linear_active = primitives.sc_gather(
        state.linear, scatter_indices, pad_value=pad_value
    )

    new_param_active, new_accum_active, new_linear_active = (
        self._compute_update(
            param_active, accum_active, linear_active, grad_vectors
        )
    )

    new_accum = primitives.sc_scatter(
        state.accumulator,
        scatter_indices,
        new_accum_active - accum_active,
        indices_are_sorted=True,
        pad_value=pad_value,
    )
    new_linear = primitives.sc_scatter(
        state.linear,
        scatter_indices,
        new_linear_active - linear_active,
        indices_are_sorted=True,
        pad_value=pad_value,
    )
    new_param = primitives.sc_scatter(
        param,
        scatter_indices,
        new_param_active - param_active,
        indices_are_sorted=True,
        pad_value=pad_value,
    )
    return new_param, FTRLState(accumulator=new_accum, linear=new_linear)

  def apply_update(
      self,
      param: jax.Array,
      state: FTRLState,
      grad: jax.Array,
  ) -> tuple[jax.Array, FTRLState]:
    """Dense full-table FTRL update."""
    new_param, new_accum, new_linear = self._compute_update(
        param, state.accumulator, state.linear, grad
    )
    return new_param, FTRLState(accumulator=new_accum, linear=new_linear)


def ftrl(
    learning_rate: float = 0.1,
    learning_rate_power: float = -0.5,
    initial_accumulator_value: float = 0.1,
    initial_linear_value: float = 0.0,
    l1_regularization_strength: float = 0.0,
    l2_regularization_strength: float = 0.0,
    beta: float = 0.0,
    multiply_linear_by_learning_rate: bool = False,
) -> FTRL:
  """Creates an FTRL optimizer instance."""
  return FTRL(
      learning_rate=learning_rate,
      learning_rate_power=learning_rate_power,
      initial_accumulator_value=initial_accumulator_value,
      initial_linear_value=initial_linear_value,
      l1_regularization_strength=l1_regularization_strength,
      l2_regularization_strength=l2_regularization_strength,
      beta=beta,
      multiply_linear_by_learning_rate=multiply_linear_by_learning_rate,
  )
