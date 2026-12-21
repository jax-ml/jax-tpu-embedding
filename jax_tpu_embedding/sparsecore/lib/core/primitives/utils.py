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
"""Utils for sparsecore grad primitives."""

from collections.abc import Iterable, Sequence

import jax
from jax import core
from jax.extend.mlir import ir
from jax.extend.mlir.dialects import func as func_dialect
from jax.extend.mlir.dialects import stablehlo as hlo
from jax.interpreters import mlir
import numpy as np

VALID_MINIBATCHING_MODES = frozenset({"disabled", "host", "device"})


def validate_minibatching_mode(minibatching_mode: str) -> None:
  """Validates that `minibatching_mode` is a supported mode string."""
  if minibatching_mode not in VALID_MINIBATCHING_MODES:
    raise ValueError(
        "minibatching_mode must be one of"
        f" {sorted(VALID_MINIBATCHING_MODES)}, got {minibatching_mode!r}."
    )


def annotate_sparse_compute_type(op: ir.OpView) -> ir.OpView:
  """Annotates an MLIR OpView with sparse compute frontend attribute."""
  op.attributes["mhlo.frontend_attributes"] = ir.DictAttr.get(
      {"_xla_compute_type": ir.StringAttr.get("sparse")}
  )
  return op


def hlo_const(x: np.ndarray) -> ir.Value:
  """Creates a StableHLO constant value from a NumPy array."""
  return hlo.constant(
      ir.DenseElementsAttr.get(x, type=mlir.dtype_to_ir_type(x.dtype))
  )


def hlo_f32(x: float, row_shape: Sequence[int]) -> ir.Value:
  """Creates a StableHLO constant float32 tensor of the given shape."""
  return hlo_const(np.full(row_shape, x, dtype=np.float32))


def maybe_clip_params(
    x: ir.Value,
    min_value: float | None = None,
    max_value: float | None = None,
) -> ir.Value:
  """Clips the embedding table to the min and max values."""
  if min_value is None and max_value is None:
    return x

  x_type = ir.RankedTensorType(x.type)
  bcast_dims = ir.DenseI64ArrayAttr.get([])

  min_bound = None
  if min_value is not None:
    min_scalar = hlo.constant(
        ir.DenseElementsAttr.get(np.array(min_value, dtype=np.float32))
    )
    min_bound = hlo.broadcast_in_dim(
        result=x_type, operand=min_scalar, broadcast_dimensions=bcast_dims
    )

  max_bound = None
  if max_value is not None:
    max_scalar = hlo.constant(
        ir.DenseElementsAttr.get(np.array(max_value, dtype=np.float32))
    )
    max_bound = hlo.broadcast_in_dim(
        result=x_type, operand=max_scalar, broadcast_dimensions=bcast_dims
    )

  if min_bound is not None and max_bound is not None:
    return hlo.clamp(min_bound, x, max_bound)
  if min_bound is not None:
    return hlo.maximum(min_bound, x)
  assert max_bound is not None
  return hlo.minimum(max_bound, x)


def ensure_dtype(
    check: core.ShapedArray | np.generic,
    expected_type: jax.typing.DTypeLike | tuple[jax.typing.DTypeLike, ...],
    object_name: str,
):
  expected = (
      expected_type if isinstance(expected_type, tuple) else (expected_type,)
  )
  if check.dtype not in expected:
    raise ValueError(
        f"{object_name} must have type in {expected!r}, got {check.dtype!r}"
    )


def ensure_dim(
    check: core.ShapedArray,
    expected_dim: int | tuple[int, ...],
    object_name: str,
):
  expected = (expected_dim,) if isinstance(expected_dim, int) else expected_dim
  if len(check.shape) not in expected:
    raise ValueError(
        f"{object_name} must have dim in {expected!r}, got {check.shape!r}"
    )


def validate_abstract_eval_params(
    lhs_row_pointers: core.ShapedArray,
    lhs_local_embedding_ids: core.ShapedArray,
    lhs_local_sample_ids: core.ShapedArray,
    lhs_gains: core.ShapedArray,
    num_minibatches_per_physical_sparse_core: core.ShapedArray,
    embedding_table: core.ShapedArray,
    activations_grad: core.ShapedArray,
    max_ids_per_partition: int,
    max_unique_ids_per_partition: int,
    computation_name: str,
    sharding_strategy: int,
    min_value: float | None = None,
    max_value: float | None = None,
    allowed_embedding_table_dtypes: (
        jax.typing.DTypeLike | tuple[jax.typing.DTypeLike, ...]
    ) = np.float32,
):
  """Validate parameters common to all sparsecore grad primitives."""
  ensure_dtype(lhs_row_pointers, np.int32, "lhs_row_pointers")
  ensure_dtype(lhs_local_sample_ids, np.int32, "lhs_local_sample_ids")
  ensure_dtype(lhs_local_embedding_ids, np.int32, "lhs_local_embedding_ids")
  ensure_dtype(lhs_gains, np.float32, "lhs_gains")
  ensure_dtype(
      num_minibatches_per_physical_sparse_core,
      np.int32,
      "num_minibatches_per_physical_sparse_core",
  )
  ensure_dtype(
      embedding_table, allowed_embedding_table_dtypes, "embedding_table"
  )
  ensure_dtype(activations_grad, np.float32, "activations_grad")
  ensure_dim(lhs_row_pointers, 1, "lhs_row_pointers")
  ensure_dim(embedding_table, (1, 2), "embedding_table")
  ensure_dim(
      num_minibatches_per_physical_sparse_core,
      0,
      "num_minibatches_per_physical_sparse_core",
  )
  ensure_dim(activations_grad, (1, 2), "activations_grad")
  if (
      lhs_local_sample_ids.shape != lhs_local_embedding_ids.shape
      or lhs_gains.shape != lhs_local_embedding_ids.shape
      or len(lhs_local_sample_ids.shape) != 1
  ):
    raise ValueError(
        "LHS sample IDs, embedding IDs, and gains must all have "
        f"equal rank 1 shapes, got shapes {lhs_local_sample_ids.shape}, "
        f"{lhs_local_embedding_ids.shape} and {lhs_gains.shape}"
    )

  embedding_dim = get_embedding_dim(embedding_table)
  activations_grad_dim = get_embedding_dim(activations_grad)
  if embedding_dim != activations_grad_dim:
    raise ValueError(
        "embedding_table and activations_grad must have equal feature (minor)"
        f" dimensions, got {embedding_table.shape}, {activations_grad.shape}"
    )

  if sharding_strategy != 1:
    raise ValueError(
        f"sharding_strategy must be MOD (1), got {sharding_strategy}"
    )

  if max_ids_per_partition <= 0:
    raise ValueError(
        f"max_ids_per_partition must be positive, got {max_ids_per_partition}"
    )

  if max_unique_ids_per_partition <= 0:
    raise ValueError(
        "max_unique_ids_per_partition must be positive, got"
        f" {max_unique_ids_per_partition}"
    )
  if not computation_name:
    raise ValueError("computation_name must be non-empty")

  if min_value is not None and max_value is not None and min_value > max_value:
    raise ValueError(
        "min_value must be less than or equal to max_value, got"
        f" {min_value} and {max_value}"
    )


def get_embedding_dim(val: core.ShapedArray) -> int:
  """Returns the feature (embedding) dimension for a 1D or 2D shaped array."""
  return val.shape[1] if len(val.shape) > 1 else 1


def to_value_sequence(
    results: ir.Value | Iterable[object],
) -> Sequence[ir.Value]:
  """Converts FFI lowering results to a Sequence of ir.Values."""
  if isinstance(results, ir.Value):
    return [results]
  typed_results: list[ir.Value] = []
  for r in results:
    assert isinstance(r, ir.Value)
    typed_results.append(r)
  return typed_results


def get_row_type(val: ir.Value) -> ir.RankedTensorType:
  """Returns the type of a single row slice of a 1D or 2D operand.

  The optimizer update computation runs on one table row at a time, so a 1D
  operand of shape [V] contributes rows of shape [1] and a 2D operand of shape
  [V, N] contributes rows of shape [1, N].

  Args:
    val: The 1D or 2D IR value to take a row slice type of.

  Returns:
    The RankedTensorType of a single row of `val`.
  """
  tensor_type = ir.RankedTensorType(val.type)
  shape = [1] if tensor_type.rank == 1 else [1, tensor_type.get_dim_size(1)]
  return ir.RankedTensorType.get(shape, tensor_type.element_type)


def create_optimizer_update_func_op(
    computation_name: str,
    row_type: ir.RankedTensorType,
    num_states: int,
    num_hyperparameters: int,
    ip: ir.InsertionPoint,
) -> tuple[func_dialect.FuncOp, ir.Block]:
  """Creates private FuncOp and entry block for row-wise optimizer update.

  Args:
    computation_name: The name of the optimizer update function.
    row_type: The ranked tensor type representing a single table row.
    num_states: Number of slot/state variables (e.g. 1 for Adagrad, 2 for Adam).
    num_hyperparameters: Number of hyperparameter scalar tensors.
    ip: The insertion point within the module context.

  Returns:
    A tuple of (optimizer_update_func_op, entry_block).
  """
  input_types = [row_type] * (2 + num_states + num_hyperparameters)
  output_types = [ir.TupleType.get_tuple([row_type] * (1 + num_states))]
  optimizer_update = func_dialect.FuncOp(
      computation_name,
      (input_types, output_types),
      ip=ip,
      visibility="private",
  )
  entry_block = optimizer_update.add_entry_block()
  return optimizer_update, entry_block
