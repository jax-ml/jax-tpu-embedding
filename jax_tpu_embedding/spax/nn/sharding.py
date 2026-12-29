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
"""Sharding and mesh utilities for SparseCore embedding execution."""

from collections.abc import Sequence
import enum
from typing import Any, TypeVar

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec
from jax_tpu_embedding.spax import primitives
from jax_tpu_embedding.spax.optimizer import base as optimizer_base
import numpy as np

_RoundableT = TypeVar("_RoundableT", int, np.ndarray, jax.Array)


class ShardingMode(enum.StrEnum):
  """Sharding strategies supported for SparseCore embedding tables."""

  #: Round-robin interleaved (``shard = id % num_shards``).
  MOD = "mod"
  #: Contiguous blocks (``shard = id // shard_size``).
  DIV = "div"


def _partition_indices(
    ids: jax.Array,
    vocab_size: int,
    num_shards: int,
    mode: ShardingMode | str = ShardingMode.MOD,
) -> tuple[jax.Array, jax.Array]:
  """Computes target shard partition and local row ID for global embedding IDs.

  Args:
    ids: Global embedding IDs array of arbitrary shape.
    vocab_size: Total vocabulary size across all shards.
    num_shards: Number of physical shards across the mesh.
    mode: Sharding strategy, either ShardingMode.MOD or ShardingMode.DIV.

  Returns:
    target_shards: Array with the same shape as `ids` containing target shard
    IDs in [0, num_shards).
    local_ids: Array with the same shape as `ids` containing local shard row
    indices.
  """
  if num_shards <= 0:
    raise ValueError(f"num_shards must be positive, got {num_shards}")
  if vocab_size % num_shards != 0:
    raise ValueError(
        f"vocab_size ({vocab_size}) must be divisible by num_shards"
        f" ({num_shards}). Please pad your vocabulary table."
    )

  mode_enum = ShardingMode(mode)
  if mode_enum == ShardingMode.MOD:
    return ids % num_shards, ids // num_shards
  elif mode_enum == ShardingMode.DIV:
    shard_size = vocab_size // num_shards
    return ids // shard_size, ids % shard_size
  else:
    raise ValueError(f"Unsupported sharding mode: {mode}")


def partition_and_sort_ids(
    ids: jax.Array,
    vocab_size: int | None = None,
    num_shards: int | None = None,
    mode: ShardingMode | str = ShardingMode.MOD,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array | None]:
  """Partitions global IDs, sorts local IDs by target shard, and computes send counts/offsets.

  Args:
    ids: Global embedding IDs array of arbitrary shape (flattened internally).
    vocab_size: Total vocabulary size across all shards (required if num_shards
      > 1).
    num_shards: Number of physical shards across the mesh.
    mode: Sharding strategy, either ShardingMode.MOD or ShardingMode.DIV.

  Returns:
    A tuple of (sorted_local_ids, send_counts, send_offsets, sort_idx).
    If num_shards <= 1, sort_idx is None.
  """
  flat_indices = ids if ids.ndim == 1 else ids.ravel()
  if num_shards is None or num_shards <= 1:
    send_counts = jnp.array([flat_indices.shape[0]], dtype=jnp.int32)
    send_offsets = jnp.array([0], dtype=jnp.int32)
    return flat_indices, send_counts, send_offsets, None

  if vocab_size is None:
    raise ValueError("vocab_size must be specified when num_shards > 1")

  target_shards, local_ids = _partition_indices(
      flat_indices, vocab_size, num_shards, mode
  )
  sort_idx = jnp.argsort(target_shards)
  sorted_targets = primitives.sc_gather(target_shards, sort_idx)
  sorted_local_ids = primitives.sc_gather(local_ids, sort_idx)

  send_counts = primitives.sc_bincount(
      sorted_targets, length=num_shards, indices_are_sorted=True
  ).astype(jnp.int32)
  send_offsets = jnp.concatenate(
      [jnp.array([0], dtype=jnp.int32), jnp.cumsum(send_counts)[:-1]]
  )
  return sorted_local_ids, send_counts, send_offsets, sort_idx


def round_up(value: _RoundableT, multiple: int) -> _RoundableT:
  """Rounds `value` up to the next multiple of `multiple`.

  Works for Python ints, numpy arrays and traced JAX arrays, since all three
  use floor division for `//`.

  Args:
    value: Non-negative value(s) to round.
    multiple: Alignment. Values of 1 or less leave `value` untouched.

  Returns:
    The rounded value(s).
  """
  if multiple <= 1:
    return value
  return -(-value // multiple) * multiple


def get_mesh_axis_size(
    mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh | None,
    axis: str | Sequence[str] | None,
) -> int:
  """Returns the total number of devices along the specified axis or axes."""
  if mesh is None or axis is None:
    return 1
  if isinstance(axis, str):
    return int(mesh.shape[axis])
  size = 1
  for ax in axis:
    size *= mesh.shape[ax]
  return size


def get_replicate_axes(
    mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh,
    sharded_axis: str | Sequence[str] | None,
) -> list[str]:
  """Returns mesh axes that are replicated for data parallelism."""
  if sharded_axis is None:
    return [ax for ax in mesh.axis_names if mesh.shape[ax] > 1]
  if isinstance(sharded_axis, str):
    axis_names = {sharded_axis}
  else:
    axis_names = set(sharded_axis)
  return [
      ax
      for ax in mesh.axis_names
      if ax not in axis_names and mesh.shape[ax] > 1
  ]


def get_batch_sharding_axis(
    mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh,
    sharded_axis: str | Sequence[str],
) -> str | tuple[str, ...]:
  """Returns the sharding axis for the batch dimension."""
  replicate_axes = get_replicate_axes(mesh, sharded_axis)
  axis_names = (
      (sharded_axis,) if isinstance(sharded_axis, str) else tuple(sharded_axis)
  )
  if replicate_axes:
    return tuple(replicate_axes) + axis_names
  return axis_names[0] if len(axis_names) == 1 else axis_names


def get_sharded_spec(
    mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh,
    sharded_axis: str | Sequence[str],
    rank: int,
) -> PartitionSpec:
  """Returns the default input sharding spec for a sharded batch array."""
  shard_dim = get_batch_sharding_axis(mesh, sharded_axis)
  return PartitionSpec(*([shard_dim] + [None] * (rank - 1)))


def resolve_mesh_context(
    mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh | None,
    table_spec: PartitionSpec | str | Sequence[str] | None,
    rank: int = 2,
) -> tuple[str | tuple[str, ...] | None, tuple[str, ...], PartitionSpec]:
  """Extracts (vocab_axis, replicate_axes, default_input_spec) from mesh and table_spec.

  Args:
    mesh: JAX device mesh, or None if executing on a single device / local mode.
    table_spec: PartitionSpec for the embedding table, or None if replicated.
    rank: Rank of the input batch array (default 2 for [batch, valency]).

  Returns:
    A 3-tuple ``(vocab_axis, replicate_axes, default_input_spec)`` containing
    the mesh axis name(s) along which the vocabulary is partitioned (or
    ``None``), the tuple of mesh axis names across which gradients must be
    reduced, and the auto-derived input ``PartitionSpec`` partitioning the
    batch dimension across all mesh axes.
  """
  if mesh is None or table_spec is None:
    return None, (), PartitionSpec()

  if isinstance(table_spec, str):
    table_spec = PartitionSpec(table_spec, None)
  elif isinstance(table_spec, (tuple, list)):
    table_spec = PartitionSpec(tuple(table_spec), None)

  vocab_axis = table_spec[0] if len(table_spec) > 0 else None
  if vocab_axis is None:
    replicate_axes = tuple(get_replicate_axes(mesh, None))
    return None, replicate_axes, PartitionSpec()

  if isinstance(vocab_axis, (tuple, list)):
    active_axes = tuple(ax for ax in vocab_axis if mesh.shape[ax] > 1)
    if not active_axes:
      active_vocab_axis = None
    elif len(active_axes) == 1:
      active_vocab_axis = active_axes[0]
    else:
      active_vocab_axis = active_axes
  else:
    active_vocab_axis = vocab_axis if mesh.shape[vocab_axis] > 1 else None

  replicate_axes = tuple(get_replicate_axes(mesh, vocab_axis))
  default_input_spec = get_sharded_spec(mesh, vocab_axis, rank=rank)
  return active_vocab_axis, replicate_axes, default_input_spec


def get_opt_state_spec(
    optimizer: optimizer_base.FusedOptimizer,
    table: jax.Array,
    table_spec: PartitionSpec,
) -> Any:
  """Returns the PartitionSpec PyTree of `optimizer`'s state for `table`.

  Vocabulary-sized state dimensions are read off the optimizer itself:
  `optimizer.init` followed by `optimizer.prepare_step` is traced with
  `jax.eval_shape` on the `[V, D]` table and on a `[V + 1, D]` copy of it, and
  the state dimensions that differ between the two are the vocabulary-sized
  ones. This classifies each leaf by how it is allocated rather than by its
  runtime shape, which is ambiguous when `V == D` (e.g. a `[V, D]` slot vs. a
  `[D, D]` preconditioner).

  Args:
    optimizer: Optimizer whose state is sharded alongside the table.
    table: Global `[V, D]` embedding table (only its shape and dtype are used).
    table_spec: PartitionSpec of `table`.

  Returns:
    A PyTree matching the optimizer state (or `None` if the optimizer has no
    state). Table-shaped `[V, D]` leaves get `table_spec`; other leaves with a
    vocabulary-sized dimension are sharded over the table's vocabulary axis
    along the first such dimension; all remaining leaves (scalars, `[D, D]`
    preconditioners) are replicated.
  """
  vocab_size, embedding_dim = table.shape
  vocab_axis = table_spec[0] if table_spec else None

  def _abstract_state(probe_vocab_size: int) -> Any:
    return jax.eval_shape(
        lambda param: optimizer.prepare_step(optimizer.init(param)),
        jax.ShapeDtypeStruct((probe_vocab_size, embedding_dim), table.dtype),
    )

  def _leaf_spec(
      leaf: jax.ShapeDtypeStruct, grown: jax.ShapeDtypeStruct
  ) -> PartitionSpec:
    vocab_dims = [
        i
        for i, (leaf_dim, grown_dim) in enumerate(
            zip(leaf.shape, grown.shape, strict=True)
        )
        if leaf_dim != grown_dim
    ]
    if vocab_dims == [0] and leaf.shape == table.shape:
      return table_spec
    if not vocab_dims or vocab_axis is None:
      return PartitionSpec()
    return PartitionSpec(*(
        vocab_axis if i == vocab_dims[0] else None
        for i in range(len(leaf.shape))
    ))

  return jax.tree.map(
      _leaf_spec, _abstract_state(vocab_size), _abstract_state(vocab_size + 1)
  )
