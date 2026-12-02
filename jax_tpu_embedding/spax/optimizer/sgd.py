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
"""SPAX SGD optimizer implementing FusedOptimizer."""

from typing import Any

import jax
from jax_tpu_embedding.spax import primitives
from jax_tpu_embedding.spax.optimizer.base import FusedOptimizer


class SGD(FusedOptimizer):
  """SGD optimizer updating active SparseCore rows or full tables.

  Attributes:
    learning_rate: Step size multiplier for gradient updates.
  """

  def __init__(self, learning_rate: float = 0.1):
    self.learning_rate = learning_rate

  def init(self, param: jax.Array) -> None:
    del param
    return None

  def apply_row_update(
      self,
      param: jax.Array,
      state: None,
      grad: jax.Array,
  ) -> tuple[jax.Array, None]:
    """Single-row SGD update."""
    del state
    return param - self.learning_rate * grad, None

  def apply_sparse_update(
      self,
      param: jax.Array,
      state: Any,
      scatter_indices: jax.Array,
      grad_vectors: jax.Array,
      *,
      pad_value: int | None = None,
  ) -> tuple[jax.Array, Any]:
    """Updates active rows via SparseCore scatter."""

    delta_param = -(grad_vectors * self.learning_rate)
    return (
        primitives.sc_scatter(
            param,
            scatter_indices,
            delta_param,
            indices_are_sorted=True,
            pad_value=pad_value,
        ),
        state,
    )

  def apply_update(
      self,
      param: jax.Array,
      state: Any,
      grad: jax.Array,
  ) -> tuple[jax.Array, Any]:
    """Dense full-table SGD update."""
    return param - self.learning_rate * grad, state


def sgd(learning_rate: float = 0.1) -> SGD:
  """Creates an SGD optimizer instance."""
  return SGD(learning_rate=learning_rate)
