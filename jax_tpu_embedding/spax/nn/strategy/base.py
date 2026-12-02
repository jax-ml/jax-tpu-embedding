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
from collections.abc import Callable
import dataclasses
from typing import Any, TypeAlias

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
  """Normalized inputs and hoisted buffers produced by `prepare_forward`/`prepare_backward`.

  Attributes:
    indices: Normalized lookup IDs, in each strategy's canonical stored form.
      Dense flattens to a `[N]` array; ragged normalizes `(values, row_splits)`
      to `(values, row_lengths)`; CSR and serving store the caller's tuple
      unchanged. See `RawInputs` for the accepted input forms.
    segment_ids: `[N]` mapping from each lookup to its output row `[0, B)`, or
      `None` when not needed (1D dense, CSR, serving).
    init_buf: Pre-allocated `[B, D]` zero buffer for pooling scatter, or `None`
      when the path does not pool (backward pass, 1D dense, gather-only serving)
      or the caller did not provide `embedding_dim`/`dtype`.
  """

  indices: RawInputs
  segment_ids: jax.Array | None = None
  init_buf: jax.Array | None = None


@jax.tree_util.register_dataclass
@dataclasses.dataclass(eq=False)
class StrategyContext:
  """JAX pytree container for intermediate state passed from stage 1 to stage 5.

  Every field is traced as a pytree child. Subclasses that add fields must
  register themselves with `jax.tree_util.register_dataclass`, marking any
  compile-time constant with `jax.tree.static()` so it stays concrete inside
  `@jax.jit`.

  Attributes:
    sort_idx: `[N]` permutation mapping sorted IDs back to input order, or
      `None` when IDs were not reordered (single shard or serving).
    row_lengths: `[B]` ID count per sample (`diff(row_splits)`), used by
      MEAN/SQRTN combiners, or `None` for fixed-valency dense/serving
      strategies.
    gains: `[N]` optional per-lookup weights, or `None` for unweighted lookups.
    row_ptrs: `[num_shards]` per-shard end offsets of the real data in the ID
      buffer (row `i` starts at the previous end rounded up to the
      `sc_sparse_gather` row alignment), or `None` for non-CSR strategies.
    rev_idx: `[N]` global reverse index mapping each lookup to the row of its
      deduplicated vector in the packed stage 4 output (padding is the
      strategy's `pad_value`), or `None` for non-CSR strategies.
    unique_ids: Deduplicated IDs sent to shard owners, or `None` when CSR
      deduplication is not used.
    send_counts: `[num_shards]` number of deduplicated IDs sent to each shard,
      or `None` for non-CSR strategies.
    scatter_ids: `[N]` destination row per lookup for serving pooling scatter,
      or `None` for non-serving strategies or gather-only (univalent) serving.
  """

  # Sharding & sorting metadata (Dense / Ragged)
  sort_idx: jax.Array | None = None

  # Combiner & per-lookup weighting (Ragged / CSR / Serving)
  row_lengths: jax.Array | None = None
  gains: jax.Array | None = None

  # Hardware CSR deduplication (CSR)
  row_ptrs: jax.Array | None = None
  rev_idx: jax.Array | None = None
  unique_ids: jax.Array | None = None
  send_counts: jax.Array | None = None

  # Serving scatter routing (Serving)
  scatter_ids: jax.Array | None = None


@jax.tree_util.register_dataclass
@dataclasses.dataclass(eq=False, frozen=True)
class RaggedA2ARoutingInfo:
  """Routing and communication metadata for SparseCore ragged all-to-all.

  `jax.lax.ragged_all_to_all` expects its output offsets to be expressed in the
  *receiving* device's buffer coordinates, so they cannot be computed locally.
  Both offset fields below come from a metadata all-to-all transpose and are
  cached here so the backward pass does not have to recompute them.

  Attributes:
    recv_offsets: Destination device start offsets for received chunks, or
      `None` when `num_shards == 1` (no cross-shard all-to-all exchange).
    recv_counts: Number of elements received from each device, or `None` when
      `num_shards == 1`.
    to_owner_output_offsets: Offsets into each shard owner's receive buffer,
      used when sending IDs (forward) and gradients (backward) to the owner, or
      `None` when `num_shards == 1`.
    to_origin_output_offsets: Offsets into each requesting device's receive
      buffer, used when returning gathered vectors to the origin, or `None` when
      `num_shards == 1`.
    send_counts: Number of elements sent to each device, or `None` if unused.
    send_offsets: Source offsets for sent chunks, or `None` if unused.
    received_ids: Local shard row indices to look up on this device, or `None`
      if not cached.
    num_local_elements: Capacity of this device's stage 4 return buffer: the
      number of lookups it issues, or (CSR) `num_shards *
      max_unique_ids_per_device`, the most distinct ids it can get back.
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
  """Returns array field `name` of `container`, raising `ValueError` if `None`.

  Every optional field these containers expose is a `jax.Array`, so this both
  enforces presence at runtime and narrows away the `| None` for the caller.

  Args:
    container: Dataclass container holding optional array fields.
    name: Attribute name of the required `jax.Array` field on `container`.
  """
  value = getattr(container, name)
  if value is None:
    raise ValueError(f"'{name}' must be present in {type(container).__name__}.")
  return value


class LookupStrategy(abc.ABC):
  """Abstract interface for 5-stage SparseCore embedding lookup strategies.

  Pipeline stages:
    - Sharded Forward:
      `prepare_forward` -> `partition_and_sort_ids` -> `scatter_ids` ->
      `gather_vectors` -> `exchange_vectors` -> `reduce_vectors` ->
      `post_forward`
    - Sharded Backward:
      `prepare_backward` -> `local_gradient_reduction` ->
      `exchange_gradient_vectors` -> `fused_scatter_and_optimizer_update`
    - Replicated Forward:
      `prepare_forward` -> `gather_vectors` -> `reduce_vectors` ->
      `post_forward`
    - Replicated Backward:
      `prepare_backward` -> `local_gradient_reduction` ->
      `fused_scatter_and_optimizer_update`

  Input contract: `prepare_forward` (or `prepare_backward`) is called by the
  caller before (and outside of) the wrapped pipeline, and every stage consumes
  the resulting `PreparedInputs` as its `inputs` argument. Stages never
  re-derive inputs from raw arrays. `StrategyContext` is reserved for
  intermediates produced inside the pipeline (stage 1 -> stage 5).
  `post_forward` runs after (and outside of) the wrapped pipeline, so it only
  sees `PreparedInputs`, never the context.
  """

  def wrap_forward(self, forward_fn: Callable[..., Any]) -> Callable[..., Any]:
    """Wraps forward execution pipeline with hardware scheduling metadata."""
    return forward_fn

  def wrap_backward(
      self, backward_fn: Callable[..., Any]
  ) -> Callable[..., Any]:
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
      inputs: Raw query inputs (dense tensor, ragged tuple, CSR tuple, etc.), or
        an already-normalized `PreparedInputs` instance (returned as-is).
      embedding_dim: Embedding dimension for pre-allocating `init_buf`. Can be
        `None` when `init_buf` pre-allocation is not needed—such as during
        univalent (1D) dense lookups, gather-only serving (`scatter_ids is
        None`), or standalone `partition_and_sort_ids` unit tests.
      dtype: Tensor dtype for pre-allocating `init_buf`. Can be `None` whenever
        `init_buf` pre-allocation is not needed (same cases as `embedding_dim`).

    Returns:
      A `PreparedInputs` container with normalized inputs and hoisted buffers.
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
      opt_state: Any = None,
  ) -> PreparedInputs:
    """Prepares input metadata and pre-step hooks for backward execution.

    Strategies can override this method to perform input normalization and
    TensorCore backward pre-step hooks (e.g. gradient preconditioning) before
    invoking the SparseCore backward pipeline.

    Args:
      inputs: Raw query inputs (dense tensor, ragged tuple, CSR tuple, etc.), or
        an already-normalized `PreparedInputs` instance (returned as-is).
      grad_output: Upstream gradient activations `[batch_size, embedding_dim]`
        for backward pre-step hooks.
      opt_state: Optimizer state PyTree for backward pre-step hooks.

    Returns:
      A `PreparedInputs` container with normalized inputs for backward stages.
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

    Runs outside `wrap_forward`, symmetric to `FusedOptimizer.post_step`, so
    strategies can apply work that is expensive or unsupported on SparseCore
    (e.g. combiner normalization) once per lookup. Defaults to identity.

    Args:
      activations: `[batch_size, embedding_dim]` output of `reduce_vectors`.
      inputs: Normalized inputs produced by `prepare_forward`.
      combiner: Reduction combiner requested for the lookup.

    Returns:
      Final activations with shape `[batch_size, embedding_dim]`.
    """
    del inputs, combiner
    return activations

  @abc.abstractmethod
  def partition_and_sort_ids(
      self,
      inputs: PreparedInputs,
      vocab_size: int | None = None,
      num_shards: int | None = None,
      mode: sharding.ShardingMode | str = sharding.ShardingMode.MOD,
  ) -> tuple[jax.Array, jax.Array | None, jax.Array | None, StrategyContext]:
    """Stage 1: Computes target shard, local ID, and send offsets.

    Args:
      inputs: Normalized inputs produced by `prepare_forward` or
        `prepare_backward`.
      vocab_size: Total vocabulary size of the embedding table. Can be `None`
        when `num_shards` is `None` or `1` (single-shard execution in
        `DenseLookupStrategy`), or for local-only strategies
        (`ServingLookupStrategy`) that do not partition IDs across shards;
        required whenever `num_shards > 1` (and by `RaggedLookupStrategy` /
        `DedupedCsrLookupStrategy`).
      num_shards: Number of shards the table is partitioned across. Can be
        `None` for single-shard / unsharded execution (defaults to `1`, skipping
        shard partitioning and sorting) or for local-only strategies
        (`ServingLookupStrategy`).
      mode: Partitioning scheme (`MOD` or `DIV`).

    Returns:
      `(unique_ids, send_counts, send_offsets, context)`, where:
        - `unique_ids`: Deduplicated IDs sent to shard owners.
        - `send_counts`: Number of IDs sent to each shard, or `None` for
          local-only strategies that never exchange (serving).
        - `send_offsets`: Start offsets for each shard's data in `unique_ids`,
          or `None` for local-only strategies.
        - `context`: Strategy-specific metadata for later stages.
    """
    ...

  @abc.abstractmethod
  def scatter_ids(
      self,
      send_ids: jax.Array,
      send_counts: jax.Array | None = None,
      send_offsets: jax.Array | None = None,
      embedding_dim: int = 0,
      sharded_axis: str | tuple[str, ...] = "",
  ) -> tuple[jax.Array, RaggedA2ARoutingInfo | None]:
    """Stage 2 (All-to-All): Exchanges IDs and metadata with shard owners.

    Args:
      send_ids: Deduplicated or sorted IDs produced by `partition_and_sort_ids`.
      send_counts: Number of IDs to send to each shard. `None` for local-only
        strategies (e.g., `ServingLookupStrategy`) where tables are local or
        replicated and no cross-shard all-to-all exchange is performed.
      send_offsets: Start offsets for each shard's slice in `send_ids`. `None`
        for local-only strategies that bypass cross-shard exchange.
      embedding_dim: Embedding dimension used to shape SparseCore all-to-all
        buffers.
      sharded_axis: Mesh axis name(s) over which the embedding table is sharded.

    Returns:
      `(received_ids, routing_info)`, where:
        - `received_ids`: Local row indices to look up on this shard.
        - `routing_info`: Communication metadata for `exchange_vectors` and
          `exchange_gradient_vectors`, or `None` when the strategy performs no
          exchange (serving).
    """
    ...

  @abc.abstractmethod
  def gather_vectors(
      self,
      table: jax.Array,
      received_ids: jax.Array,
      routing_info: RaggedA2ARoutingInfo | None = None,
      combiner: combiner_lib.Combiner | str = combiner_lib.Combiner.SUM,
  ) -> jax.Array:
    """Stage 3: Local SparseCore gather on the shard owner.

    Returns:
      Gathered vectors with shape `[num_local_elements, embedding_dim]`.
    """
    ...

  @abc.abstractmethod
  def exchange_vectors(
      self,
      gathered_vectors: jax.Array,
      routing_info: RaggedA2ARoutingInfo | None = None,
      sharded_axis: str | tuple[str, ...] = "",
  ) -> jax.Array:
    """Stage 4 (All-to-All): Routes gathered vectors back to origin devices.

    Returns:
      Routed vectors with shape `[num_local_elements, embedding_dim]`.
    """
    ...

  @abc.abstractmethod
  def reduce_vectors(
      self,
      returned_vectors: jax.Array,
      inputs: PreparedInputs,
      context: StrategyContext,
      combiner: combiner_lib.Combiner | str = combiner_lib.Combiner.SUM,
      table_dtype: jax.typing.DTypeLike | None = None,
  ) -> jax.Array:
    """Stage 5: Reduces/pools returned vectors into activations [batch_size, dim].

    Returns:
      Pooled activations with shape `[batch_size, embedding_dim]`.
    """
    ...

  @abc.abstractmethod
  def local_gradient_reduction(
      self,
      grad_output: jax.Array,
      inputs: PreparedInputs,
      context: StrategyContext,
      combiner: combiner_lib.Combiner | str = combiner_lib.Combiner.SUM,
  ) -> jax.Array:
    """Backward Stage 5: Backprops through combiner to unpool gradient vectors.

    Returns:
      Gradient vectors with shape `[num_local_elements, embedding_dim]`.
    """
    ...

  @abc.abstractmethod
  def exchange_gradient_vectors(
      self,
      grad_vectors: jax.Array,
      routing_info: RaggedA2ARoutingInfo | None = None,
      sharded_axis: str | tuple[str, ...] = "",
  ) -> tuple[jax.Array, jax.Array]:
    """Backward Stage 4 (All-to-All): Routes gradients back to shard owners.

    Returns:
      `(routed_grads, routed_indices)`, where:
        - `routed_grads`: Routed gradient vectors with shape
          `[num_local_elements, embedding_dim]`.
        - `routed_indices`: Corresponding indices in the local table with shape
          `[num_local_elements,]`.
    """
    ...

  def fused_scatter_and_optimizer_update(
      self,
      table: jax.Array,
      opt_state: Any,
      scatter_indices: jax.Array,
      grad_vectors: jax.Array,
      optimizer: optimizer_base.FusedOptimizer,
  ) -> tuple[jax.Array, Any]:
    """Backward Stage 3: In-place SparseCore scatter + FusedOptimizer update."""
    return optimizer.apply_sparse_update(
        table, opt_state, scatter_indices, grad_vectors
    )
