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
"""SPAX Adam optimizer implementing FusedOptimizer."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax_tpu_embedding.spax import primitives
from jax_tpu_embedding.spax.optimizer.base import FusedOptimizer


class AdamState(NamedTuple):
  """State of the Adam optimizer.

  Attributes:
    m: First moment accumulator.
    v: Second moment accumulator.
    count: Global step counter.
    step_size: Precomputed effective step size scaled by bias corrections.
    scaled_eps: Precomputed epsilon scaled by sqrt(1 - b2^count).
  """

  m: jax.Array
  v: jax.Array
  count: jax.Array
  step_size: jax.Array
  scaled_eps: jax.Array


class Adam(FusedOptimizer):
  """Adam optimizer with per-row 1st/2nd moment updates.

  Attributes:
    learning_rate: Step size multiplier for gradient updates.
    b1: Exponential decay rate for the 1st moment estimates.
    b2: Exponential decay rate for the 2nd moment estimates.
    eps: Small constant for numerical stability.
  """

  def __init__(
      self,
      learning_rate: float = 0.001,
      b1: float = 0.9,
      b2: float = 0.999,
      eps: float = 1e-8,
  ):
    self.learning_rate = learning_rate
    self.b1 = b1
    self.b2 = b2
    self.eps = eps

  def init(self, param: jax.Array) -> AdamState:
    m = jnp.zeros_like(param)
    v = jnp.zeros_like(param)
    count = jnp.zeros([], dtype=jnp.int32)
    bias_correction1 = 1.0 - self.b1
    bias_correction2 = 1.0 - self.b2
    step_size = (
        self.learning_rate * jnp.sqrt(bias_correction2) / bias_correction1
    )
    scaled_eps = self.eps * jnp.sqrt(bias_correction2)
    return AdamState(
        m=m, v=v, count=count, step_size=step_size, scaled_eps=scaled_eps
    )

  def prepare_step(self, state: AdamState) -> AdamState:
    """Pre-step computation running on TensorCore before SparseCore execution."""
    max_int32 = jnp.iinfo(jnp.int32).max
    count_inc = jnp.where(state.count < max_int32, state.count + 1, max_int32)

    bias_correction1 = 1.0 - self.b1**count_inc
    bias_correction2 = 1.0 - self.b2**count_inc
    step_size = (
        self.learning_rate * jnp.sqrt(bias_correction2) / bias_correction1
    )
    scaled_eps = self.eps * jnp.sqrt(bias_correction2)
    return AdamState(
        m=state.m,
        v=state.v,
        count=count_inc,
        step_size=step_size,
        scaled_eps=scaled_eps,
    )

  def apply_row_update(
      self,
      param: jax.Array,
      state: AdamState,
      grad: jax.Array,
  ) -> tuple[jax.Array, AdamState]:
    """Single-row Adam update."""
    return self.apply_update(param, state, grad)

  def apply_sparse_update(
      self,
      param: jax.Array,
      state: AdamState,
      scatter_indices: jax.Array,
      grad_vectors: jax.Array,
      *,
      pad_value: int | None = None,
  ) -> tuple[jax.Array, AdamState]:
    """Updates 1st/2nd moments on active rows and scatters updates."""
    m, v, count, step_size, scaled_eps = state

    m_active = primitives.sc_gather(m, scatter_indices, pad_value=pad_value)
    v_active = primitives.sc_gather(v, scatter_indices, pad_value=pad_value)

    new_m_active = self.b1 * m_active + (1.0 - self.b1) * grad_vectors
    new_v_active = self.b2 * v_active + (1.0 - self.b2) * (
        grad_vectors * grad_vectors
    )

    delta_p = -(new_m_active * step_size) / (
        jnp.sqrt(new_v_active) + scaled_eps
    )

    new_m = primitives.sc_scatter(
        m,
        scatter_indices,
        new_m_active - m_active,
        indices_are_sorted=True,
        pad_value=pad_value,
    )
    new_v = primitives.sc_scatter(
        v,
        scatter_indices,
        new_v_active - v_active,
        indices_are_sorted=True,
        pad_value=pad_value,
    )
    return primitives.sc_scatter(
        param,
        scatter_indices,
        delta_p,
        indices_are_sorted=True,
        pad_value=pad_value,
    ), AdamState(new_m, new_v, count, step_size, scaled_eps)

  def apply_update(
      self,
      param: jax.Array,
      state: AdamState,
      grad: jax.Array,
  ) -> tuple[jax.Array, AdamState]:
    """Dense full-table Adam update."""
    state = self.prepare_step(state)
    m, v, count, step_size, scaled_eps = state

    new_m = self.b1 * m + (1.0 - self.b1) * grad
    new_v = self.b2 * v + (1.0 - self.b2) * (grad * grad)

    delta_param = -(new_m * step_size) / (jnp.sqrt(new_v) + scaled_eps)
    return param + delta_param, AdamState(
        new_m, new_v, count, step_size, scaled_eps
    )


def adam(
    learning_rate: float = 0.001,
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-8,
) -> Adam:
  """Creates an Adam optimizer instance."""
  return Adam(
      learning_rate=learning_rate,
      b1=b1,
      b2=b2,
      eps=eps,
  )
