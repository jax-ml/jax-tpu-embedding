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
"""SPAX abstract interface and context for embedding lookup strategies."""

import abc
from collections.abc import Callable, Sequence
import dataclasses
from typing import Any, Self, TypeAlias

import jax
from jax_tpu_embedding.spax.nn import combiner as combiner_lib
from jax_tpu_embedding.spax.nn import sharding
from jax_tpu_embedding.spax.optimizer import base as optimizer_base

# Raw query inputs as supplied by the caller: either a dense array of IDs, or a
# strategy-specific tuple. Bracketed elements are optional and are derived by
# the strategy when omitted:
# ---- Ragged `(values, row_splits)`;
# ---- CSR `(row_ptrs, indices, segment_ids, gains)`;
# ---- Serving
#      `(gather_ids[, scatter_ids][, gains][, row_lengths][, row_splits])`.
RawInputs: TypeAlias = jax.Array | tuple[jax.Array, ...]


@jax.tree_util.register_dataclass
@dataclasses.dataclass(eq=False)
class PreparedInputs:
  """Normalized inputs and hoisted buffers for the lookup pipeline.

  Produced by ``prepare_forward`` or ``prepare_backward`` before entering the
  SparseCore region.

  Attributes:
    indices: Normalized lookup IDs, in each strategy's canonical stored form.
      Dense flattens to a ``[N]`` array; ragged normalizes
      ``(values, row_splits)`` to ``(values, row_lengths)``; CSR and serving
      store the caller's tuple unchanged (``PallasServingLookupStrategy``
      normalizes ``row_lengths`` to ``row_splits``).
    segment_ids: ``[N]`` mapping from each lookup to its output row ``[0, B)``,
      or ``None`` when not needed (1D dense, CSR, serving).
    init_buf: Pre-allocated ``[B, D]`` zero buffer for pooling scatter, or
      ``None`` when the path does not pool (backward pass, 1D dense,
      gather-only serving) or the caller did not provide
      ``embedding_dim``/``dtype``.
  """

  indices: RawInputs
  segment_ids: jax.Array | None = None
  init_buf: jax.Array | None = None


@jax.tree_util.register_dataclass
@dataclasses.dataclass(eq=False)
class StrategyContext:
  """JAX pytree container for intermediate state passed from stage 1 to stage 5.

  Every field is traced as a pytree child. Subclasses that add fields must
  register themselves with ``jax.tree_util.register_dataclass``, marking any
  compile-time constant with ``jax.tree.static()`` so it stays concrete inside
  ``@jax.jit``.

  Attributes:
    sort_idx: ``[N]`` permutation mapping sorted IDs back to input order, or
      ``None`` when IDs were not reordered (single shard or serving).
    row_lengths: ``[B]`` ID count per sample (``diff(row_splits)``), used by
      ``MEAN``/``SQRTN`` combiners, or ``None`` when not needed (fixed-valency
      dense or serving without ``row_lengths``).
    gains: ``[N]`` optional per-lookup weights, or ``None`` for unweighted
      lookups.
    rev_idx: ``[N]`` global reverse index mapping each lookup to the row of its
      deduplicated vector in the packed stage 4 output (padding is the
      strategy's ``pad_value``), or ``None`` for non-CSR strategies.
    send_counts: ``[num_shards]`` number of deduplicated IDs sent to each shard,
      or ``None`` for non-CSR strategies.
    scatter_ids: ``[N]`` destination row per lookup for serving pooling scatter,
      or ``None`` for non-serving strategies or gather-only (univalent) serving.
  """

  # Sharding & sorting metadata (Dense / Ragged)
  sort_idx: jax.Array | None = None

  # Combiner & per-lookup weighting (Ragged / CSR / Serving)
  row_lengths: jax.Array | None = None
  gains: jax.Array | None = None

  # Hardware CSR deduplication (CSR)
  rev_idx: jax.Array | None = None
  send_counts: jax.Array | None = None

  # Serving scatter routing (Serving)
  scatter_ids: jax.Array | None = None


@jax.tree_util.register_dataclass
@dataclasses.dataclass(eq=False, frozen=True)
class RaggedA2ARoutingInfo:
  """Routing and communication metadata for SparseCore ragged all-to-all.

  ``jax.lax.ragged_all_to_all`` expects its output offsets to be expressed in
  the *receiving* device's buffer coordinates, so they cannot be computed
  locally. Both offset fields below come from a metadata all-to-all transpose
  and are cached here so the backward pass does not have to recompute them.

  Attributes:
    recv_offsets: Destination device start offsets for received chunks, or
      ``None`` when ``num_shards == 1`` (no cross-shard all-to-all exchange).
    recv_counts: Number of elements received from each device, or ``None`` when
      ``num_shards == 1``.
    to_owner_output_offsets: Offsets into each shard owner's receive buffer,
      used when sending IDs (forward) and gradients (backward) to the owner, or
      ``None`` when ``num_shards == 1``.
    to_origin_output_offsets: Offsets into each requesting device's receive
      buffer, used when returning gathered vectors to the origin, or ``None``
      when ``num_shards == 1``.
    send_counts: Number of elements sent to each device, or ``None`` if unused.
    send_offsets: Source offsets for sent chunks, or ``None`` if unused.
    received_ids: Local shard row indices to look up on this device, or ``None``
      if not cached.
    num_local_elements: Capacity of this device's stage 4 return buffer: the
      number of lookups it issues, or (CSR)
      ``num_shards * max_unique_ids_per_device``, the most distinct ids it can
      get back.
  """

  recv_offsets: jax.Array | None = None
  recv_counts: jax.Array | None = None
  to_owner_output_offsets: jax.Array | None = None
  to_origin_output_offsets: jax.Array | None = None
  send_counts: jax.Array | None = None
  send_offsets: jax.Array | None = None
  received_ids: jax.Array | None = None
  num_local_elements: int = jax.tree.static(default=0)


# Per-table forward residuals returned by `nn.lookup` and consumed by
# `nn.apply_and_update` to skip recomputing input preparation and stages 1-2.
Residuals: TypeAlias = tuple[
    PreparedInputs, RaggedA2ARoutingInfo | None, StrategyContext
]


def require(
    container: PreparedInputs | StrategyContext | RaggedA2ARoutingInfo,
    name: str,
) -> jax.Array:
  """Returns required array field ``name`` from ``container``.

  Raises ``ValueError`` if the field is ``None``. Every optional field these
  containers expose is a ``jax.Array``, so this both enforces presence at
  runtime and narrows away the ``| None`` for the caller.

  Args:
    container: Dataclass container holding optional array fields.
    name: Attribute name of the required ``jax.Array`` field on ``container``.
  """
  value = getattr(container, name)
  if value is None:
    raise ValueError(f"'{name}' must be present in {type(container).__name__}.")
  return value


@dataclasses.dataclass(frozen=True, eq=False)
class StageInput[StrategyT]:
  """One table's arguments at trace time, not an array passed to the device.

  Attributes:
    strategy: This table's configured strategy instance. Tables in the same
      batch share a strategy class but can have different settings.
  """

  strategy: StrategyT


@dataclasses.dataclass(frozen=True, eq=False)
class PartitionInput[StrategyT](StageInput[StrategyT]):
  """Inputs for partitioning one table's IDs.

  Attributes:
    inputs: Prepared lookup or backward inputs.
    vocab_size: Global vocabulary size, optional for pre-partitioned inputs.
    num_shards: Number of destination shards, or None for local execution.
    mode: Rule mapping global IDs to shards.
  """

  inputs: PreparedInputs
  vocab_size: int | None = None
  num_shards: int | None = None
  mode: sharding.ShardingMode | str = sharding.ShardingMode.MOD


@dataclasses.dataclass(frozen=True, eq=False)
class ScatterInput[StrategyT](StageInput[StrategyT]):
  """IDs and metadata to send to shard owners.

  Attributes:
    send_ids: Partitioned IDs from stage 1.
    send_counts: ID counts by destination, if needed.
    send_offsets: Source offsets by destination, if needed.
    embedding_dim: Width of a table row.
    sharded_axis: Mesh axis names, or an empty string for local execution.
  """

  send_ids: jax.Array
  send_counts: jax.Array | None = None
  send_offsets: jax.Array | None = None
  embedding_dim: int = 0
  sharded_axis: str | tuple[str, ...] = ""


@dataclasses.dataclass(frozen=True, eq=False)
class GatherInput[StrategyT](StageInput[StrategyT]):
  """Inputs for the owner-side gather.

  Attributes:
    table: Local embedding table shard.
    received_ids: Row indices on this shard.
    routing_info: Exchange metadata, if needed.
    combiner: Pooling rule for this table.
  """

  table: jax.Array
  received_ids: jax.Array
  routing_info: RaggedA2ARoutingInfo | None = None
  combiner: combiner_lib.Combiner | str = combiner_lib.Combiner.SUM


@dataclasses.dataclass(frozen=True, eq=False)
class ExchangeInput[StrategyT](StageInput[StrategyT]):
  """Inputs for a forward or backward vector exchange.

  Attributes:
    vectors: Gathered embeddings (forward) or local gradients (backward).
    routing_info: Exchange metadata from stage 2, if needed.
    sharded_axis: Mesh axis names, or an empty string for local execution.
  """

  vectors: jax.Array
  routing_info: RaggedA2ARoutingInfo | None = None
  sharded_axis: str | tuple[str, ...] = ""


@dataclasses.dataclass(frozen=True, eq=False)
class ReduceInput[StrategyT](StageInput[StrategyT]):
  """Inputs for forward pooling.

  Attributes:
    returned_vectors: Vectors on the requesting shard after exchange.
    inputs: Prepared forward inputs.
    context: Per-lookup information from stage 1.
    combiner: Pooling rule for this table.
    table_dtype: Original table dtype, if needed by the strategy.
  """

  returned_vectors: jax.Array
  inputs: PreparedInputs
  context: StrategyContext
  combiner: combiner_lib.Combiner | str = combiner_lib.Combiner.SUM
  table_dtype: jax.typing.DTypeLike | None = None


@dataclasses.dataclass(frozen=True, eq=False)
class GradientInput[StrategyT](StageInput[StrategyT]):
  """Inputs for local gradient reduction.

  Attributes:
    grad_output: Upstream activation gradients.
    inputs: Prepared inputs, possibly reused from forward residuals.
    context: Saved or recomputed per-lookup information.
    combiner: Pooling rule used in the forward pass.
  """

  grad_output: jax.Array
  inputs: PreparedInputs
  context: StrategyContext
  combiner: combiner_lib.Combiner | str = combiner_lib.Combiner.SUM


@dataclasses.dataclass(frozen=True, eq=False)
class UpdateInput[StrategyT](StageInput[StrategyT]):
  """Inputs for one table's sparse optimizer update.

  Attributes:
    table: Local embedding table shard.
    opt_state: Prepared optimizer state for this table.
    scatter_indices: Local table rows to update.
    grad_vectors: Reduced gradients for those rows.
    optimizer: This table's optimizer.
  """

  table: jax.Array
  opt_state: object
  scatter_indices: jax.Array
  grad_vectors: jax.Array
  optimizer: optimizer_base.FusedOptimizer


class LookupStrategy(abc.ABC):
  """Abstract interface for 5-stage SparseCore embedding lookup strategies.

  Forward partitions and scatters IDs, gathers and exchanges vectors, then
  reduces them. Backward reuses each table's forward residuals when available,
  otherwise repeating the partition and scatter stages for that table. It then
  reduces local gradients, exchanges them and updates the tables. Local tables
  follow the same stages without communicating across devices.

  ``prepare_forward`` and ``prepare_backward`` normalize raw inputs outside
  the wrapped pipeline. Stages that need those inputs read ``item.inputs``.
  ``StrategyContext`` holds intermediates produced inside the pipeline.
  ``post_forward`` sees the prepared inputs but not the context.

  Each SparseCore stage is a class method. It receives an ordered batch of
  adjacent tables of this class and returns one result per table, in order.
  Read per-table settings from ``item.strategy``. The default implementations
  trace independent per-table operations; an override can fuse a whole batch.
  Preparation, postprocessing and pipeline wrappers remain per-table hooks.
  """

  def wrap_forward[**P, R](self, forward_fn: Callable[P, R]) -> Callable[P, R]:
    """Wraps forward execution pipeline with hardware scheduling metadata."""
    return forward_fn

  def wrap_backward[**P, R](
      self, backward_fn: Callable[P, R]
  ) -> Callable[P, R]:
    """Wraps backward adjoint pipeline with hardware scheduling metadata."""
    return backward_fn

  def prepare_forward(
      self,
      inputs: RawInputs | PreparedInputs,
      *,
      embedding_dim: int | None = None,
      dtype: jax.typing.DTypeLike | None = None,
  ) -> PreparedInputs:
    """Prepares and hoists input metadata and buffers for forward execution.

    Strategies can override this method to perform input flattening, compute
    sample IDs, and pre-allocate destination buffers on TensorCore/host before
    invoking the SparseCore hardware pipeline.

    Args:
      inputs: Raw query inputs, or an already-normalized ``PreparedInputs``
        instance (returned as-is).
      embedding_dim: Embedding dimension for pre-allocating ``init_buf``, or
        ``None`` when no pooling buffer is needed.
      dtype: Tensor dtype for pre-allocating ``init_buf``, or ``None`` when no
        pooling buffer is needed.

    Returns:
      A ``PreparedInputs`` container with normalized inputs and hoisted buffers.
    """
    if isinstance(inputs, PreparedInputs):
      return inputs
    del embedding_dim, dtype
    return PreparedInputs(indices=inputs)

  def prepare_backward(
      self,
      inputs: RawInputs | PreparedInputs,
      *,
      grad_output: jax.Array | None = None,
      opt_state: object = None,
  ) -> PreparedInputs:
    """Prepares input metadata and pre-step hooks for backward execution.

    Strategies can override this method to normalize inputs and perform optional
    TensorCore pre-step work before invoking the SparseCore backward pipeline.

    Args:
      inputs: Raw query inputs (dense tensor, ragged tuple, CSR tuple, etc.), or
        an already-normalized ``PreparedInputs`` instance (returned as-is).
      grad_output: Upstream gradient activations ``[batch_size, embedding_dim]``
        for backward pre-step hooks.
      opt_state: Optimizer state PyTree for backward pre-step hooks.

    Returns:
      A ``PreparedInputs`` container with normalized inputs for backward stages.
    """
    if isinstance(inputs, PreparedInputs):
      return inputs
    del grad_output, opt_state
    return PreparedInputs(indices=inputs)

  def post_forward(
      self,
      activations: jax.Array,
      inputs: PreparedInputs,
      combiner: combiner_lib.Combiner | str = combiner_lib.Combiner.SUM,
  ) -> jax.Array:
    """Post-processes pooled activations on TensorCore after the pipeline.

    Runs outside ``wrap_forward``, symmetric to ``FusedOptimizer.post_step``, so
    strategies can apply work that is expensive or unsupported on SparseCore
    (e.g. combiner normalization) once per lookup. Defaults to identity.

    Args:
      activations: ``[batch_size, embedding_dim]`` output of ``reduce_vectors``.
      inputs: Normalized inputs produced by ``prepare_forward``.
      combiner: Reduction combiner requested for the lookup.

    Returns:
      Final activations with shape ``[batch_size, embedding_dim]``.
    """
    del inputs, combiner
    return activations

  @classmethod
  @abc.abstractmethod
  def partition_and_sort_ids(
      cls, batch: Sequence[PartitionInput[Self]]
  ) -> Sequence[
      tuple[jax.Array, jax.Array | None, jax.Array | None, StrategyContext]
  ]:
    """Returns IDs, optional send counts and offsets, and context per table."""
    ...

  @classmethod
  @abc.abstractmethod
  def scatter_ids(
      cls, batch: Sequence[ScatterInput[Self]]
  ) -> Sequence[tuple[jax.Array, RaggedA2ARoutingInfo | None]]:
    """Returns received IDs and optional routing metadata for each table."""
    ...

  @classmethod
  @abc.abstractmethod
  def gather_vectors(
      cls, batch: Sequence[GatherInput[Self]]
  ) -> Sequence[jax.Array]:
    """Returns the gathered vectors for each local table shard."""
    ...

  @classmethod
  @abc.abstractmethod
  def exchange_vectors(
      cls, batch: Sequence[ExchangeInput[Self]]
  ) -> Sequence[jax.Array]:
    """Returns vectors routed back to each table's requesting shards."""
    ...

  @classmethod
  @abc.abstractmethod
  def reduce_vectors(
      cls, batch: Sequence[ReduceInput[Self]]
  ) -> Sequence[jax.Array]:
    """Returns one pooled activation array per table."""
    ...

  @classmethod
  @abc.abstractmethod
  def local_gradient_reduction(
      cls, batch: Sequence[GradientInput[Self]]
  ) -> Sequence[jax.Array]:
    """Returns each table's local gradients in its exchange layout."""
    ...

  @classmethod
  @abc.abstractmethod
  def exchange_gradient_vectors(
      cls, batch: Sequence[ExchangeInput[Self]]
  ) -> Sequence[tuple[jax.Array, jax.Array]]:
    """Returns (gradients, local row indices) per table on the shard owner."""
    ...

  @classmethod
  def fused_scatter_and_optimizer_update(
      cls, batch: Sequence[UpdateInput[Self]]
  ) -> Sequence[tuple[jax.Array, Any]]:
    """Returns updated table shards and optimizer states in input order."""
    return [
        item.optimizer.apply_sparse_update(
            item.table, item.opt_state, item.scatter_indices, item.grad_vectors
        )
        for item in batch
    ]
