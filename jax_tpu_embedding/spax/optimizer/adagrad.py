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
"""SPAX AdaGrad optimizer implementing FusedOptimizer."""

import jax
import jax.numpy as jnp
from jax_tpu_embedding.spax import primitives
from jax_tpu_embedding.spax.optimizer.base import FusedOptimizer


class AdaGrad(FusedOptimizer):
  """AdaGrad optimizer with per-row accumulator updates.

  Attributes:
    learning_rate: Step size multiplier for gradient updates.
    initial_accumulator_value: Initial value for squared gradient accumulator.
    eps: Small constant for numerical stability.
  """

  def __init__(
      self,
      learning_rate: float = 0.1,
      initial_accumulator_value: float = 0.0,
      eps: float = 1e-7,
  ):
    self.learning_rate = learning_rate
    self.initial_accumulator_value = initial_accumulator_value
    self.eps = eps

  def init(self, param: jax.Array) -> jax.Array:
    if self.initial_accumulator_value == 0.0:
      return jnp.zeros_like(param)
    return jnp.full_like(param, self.initial_accumulator_value)

  def apply_row_update(
      self,
      param: jax.Array,
      state: jax.Array,
      grad: jax.Array,
  ) -> tuple[jax.Array, jax.Array]:
    """Single-row AdaGrad update."""
    new_v = state + (grad**2)
    delta_param = -(grad * self.learning_rate) / jnp.sqrt(new_v + self.eps)
    return param + delta_param, new_v

  def apply_sparse_update(
      self,
      param: jax.Array,
      state: jax.Array,
      scatter_indices: jax.Array,
      grad_vectors: jax.Array,
      *,
      pad_value: int | None = None,
  ) -> tuple[jax.Array, jax.Array]:
    """Gathers active accumulator rows, updates, and scatters back."""
    v_active = primitives.sc_gather(state, scatter_indices, pad_value=pad_value)
    new_v_active = v_active + (grad_vectors**2)
    delta_v = new_v_active - v_active
    new_state = primitives.sc_scatter(
        state,
        scatter_indices,
        delta_v,
        indices_are_sorted=True,
        pad_value=pad_value,
    )
    delta_param = -(grad_vectors * self.learning_rate) / jnp.sqrt(
        new_v_active + self.eps
    )
    return (
        primitives.sc_scatter(
            param,
            scatter_indices,
            delta_param,
            indices_are_sorted=True,
            pad_value=pad_value,
        ),
        new_state,
    )

  def apply_update(
      self,
      param: jax.Array,
      state: jax.Array,
      grad: jax.Array,
  ) -> tuple[jax.Array, jax.Array]:
    """Dense full-table AdaGrad update."""
    new_v = state + (grad**2)
    step = self.learning_rate * grad / jnp.sqrt(new_v + self.eps)
    return param - step, new_v


def adagrad(
    learning_rate: float = 0.1,
    initial_accumulator_value: float = 0.0,
    eps: float = 1e-7,
) -> AdaGrad:
  """Creates an AdaGrad optimizer instance."""
  return AdaGrad(
      learning_rate=learning_rate,
      initial_accumulator_value=initial_accumulator_value,
      eps=eps,
  )
