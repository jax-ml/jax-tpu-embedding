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
"""Base protocol for SPAX fused optimizers."""

from typing import Any, Protocol, runtime_checkable

import jax


@runtime_checkable
class FusedOptimizer(Protocol):
  """Protocol for SparseCore optimizers fusing gradient computation and state updates."""

  def init(self, param: jax.Array) -> Any:
    """Initializes optimizer state."""
    ...

  def prepare_step(self, state: Any) -> Any:
    """Pre-step computation running on TensorCore before SparseCore execution."""
    return state

  def apply_row_update(
      self,
      param: jax.Array,
      state: Any,
      grad: jax.Array,
  ) -> tuple[jax.Array, Any]:
    """Applies single-row update: (param, state, grad) -> (new_param, new_state)."""
    ...

  def apply_sparse_update(
      self,
      param: jax.Array,
      state: Any,
      scatter_indices: jax.Array,
      grad_vectors: jax.Array,
      *,
      pad_value: int | None = None,
  ) -> tuple[jax.Array, Any]:
    """Applies active-slice SparseCore update without full-table gradient.

    Note:
      ``apply_sparse_update`` can be placed entirely on SparseCore within a
      single computation (e.g. via
      ``@xla_metadata_call(compute_type="tpu_embedding", inlineable="false")``).

    Args:
      param: The parameter tensor to update.
      state: Optimizer state for the parameter.
      scatter_indices: Active row indices to update.
      grad_vectors: Sparse gradients for the active rows.
      pad_value: Optional sentinel marking padded ``scatter_indices``, which
        the SparseCore gathers and scatters skip. ``None`` when there is no
        padding.

    Returns:
      A tuple of (updated_param, updated_state).
    """
    ...

  def post_step(
      self,
      param: jax.Array,
      state: Any,
  ) -> tuple[jax.Array, Any]:
    """Post-step computation running on TensorCore after SparseCore execution."""
    return param, state

  def apply_update(
      self,
      param: jax.Array,
      state: Any,
      grad: jax.Array,
  ) -> tuple[jax.Array, Any]:
    """Applies full-table dense update."""
    ...
