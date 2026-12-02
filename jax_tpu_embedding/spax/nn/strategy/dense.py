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
"""SPAX dense embedding lookup strategy."""

from typing import Any, override

import jax
import jax.numpy as jnp
from jax_tpu_embedding.spax import primitives
from jax_tpu_embedding.spax.nn import collectives
from jax_tpu_embedding.spax.nn import combiner as combiner_lib
from jax_tpu_embedding.spax.nn import sharding
from jax_tpu_embedding.spax.nn.strategy import base


class DenseLookupStrategy(base.LookupStrategy):
  """Dense lookup algorithm using local reduction on dense 2D inputs."""

  def _flatten_inputs(
      self, inputs: base.RawInputs
  ) -> tuple[jax.Array, jax.Array | None, int]:
    """Flattens dense inputs to 1D and computes segment IDs for 2D inputs."""
    if not isinstance(inputs, jax.Array):
      raise TypeError(
          f"{type(self).__name__} expects array indices, got"
          f" {type(inputs).__name__}."
      )
    if inputs.ndim == 1:
      return inputs, None, inputs.shape[0]
    batch_size, valency = inputs.shape[0], inputs.shape[1]
    segment_ids = jnp.repeat(jnp.arange(batch_size, dtype=jnp.int32), valency)
    return inputs.reshape(-1), segment_ids, batch_size

  @override
  def prepare_forward(
      self,
      inputs: base.RawInputs | base.PreparedInputs,
      *,
      embedding_dim: int | None = None,
      dtype: jax.typing.DTypeLike | None = None,
  ) -> base.PreparedInputs:
    """Prepares flattened indices, segment IDs, and init_buf for dense lookups."""
    if isinstance(inputs, base.PreparedInputs):
      return inputs
    flat_indices, segment_ids, batch_size = self._flatten_inputs(inputs)
    init_buf = None
    if (
        segment_ids is not None
        and embedding_dim is not None
        and dtype is not None
    ):
      init_buf = jnp.zeros((batch_size, embedding_dim), dtype=dtype)
    return base.PreparedInputs(
        indices=flat_indices,
        segment_ids=segment_ids,
        init_buf=init_buf,
    )

  @override
  def prepare_backward(
      self,
      inputs: base.RawInputs | base.PreparedInputs,
      *,
      grad_output: jax.Array | None = None,
      opt_state: Any = None,
  ) -> base.PreparedInputs:
    """Prepares flattened indices and segment IDs for dense backward updates."""
    del grad_output, opt_state
    if isinstance(inputs, base.PreparedInputs):
      return inputs
    flat_indices, segment_ids, _ = self._flatten_inputs(inputs)
    return base.PreparedInputs(
        indices=flat_indices,
        segment_ids=segment_ids,
    )

  def partition_and_sort_ids(
      self,
      inputs: base.PreparedInputs,
      vocab_size: int | None = None,
      num_shards: int | None = None,
      mode: sharding.ShardingMode | str = sharding.ShardingMode.MOD,
  ) -> tuple[jax.Array, jax.Array, jax.Array, base.StrategyContext]:
    """Stage 1: Computes target shard, local ID, and send offsets."""
    raw_indices = inputs.indices
    if not isinstance(raw_indices, jax.Array):
      raise TypeError(
          f"{type(self).__name__} expects array indices, got"
          f" {type(raw_indices).__name__}."
      )
    sorted_local_ids, send_counts, send_offsets, sort_idx = (
        sharding.partition_and_sort_ids(
            raw_indices,
            vocab_size=vocab_size,
            num_shards=num_shards,
            mode=mode,
        )
    )
    context = base.StrategyContext(sort_idx=sort_idx)
    return sorted_local_ids, send_counts, send_offsets, context

  def scatter_ids(
      self,
      send_ids: jax.Array,
      send_counts: jax.Array | None = None,
      send_offsets: jax.Array | None = None,
      embedding_dim: int = 0,
      sharded_axis: str | tuple[str, ...] = "",
  ) -> tuple[jax.Array, base.RaggedA2ARoutingInfo]:
    """Stage 2 (All-to-All): Coordinates metadata and exchanges IDs with shard owners."""
    del embedding_dim  # Ids and metadata travel as `T(8)` rows of any width.
    if send_counts is None or send_offsets is None:
      raise ValueError(
          f"{type(self).__name__}.scatter_ids requires `send_counts` and"
          " `send_offsets` from `partition_and_sort_ids`."
      )
    num_shards = send_counts.shape[0]
    if num_shards == 1:
      routing_info = base.RaggedA2ARoutingInfo(
          send_counts=send_counts,
          send_offsets=send_offsets,
          received_ids=send_ids,
          num_local_elements=send_ids.shape[0],
      )
      return send_ids, routing_info

    recv_counts_buffer = jnp.zeros(
        (num_shards, collectives.METADATA_WIDTH), dtype=send_counts.dtype
    )
    recv_counts = collectives.all_to_all_metadata_sc(
        send_counts,
        sharded_axis=sharded_axis,
        output=recv_counts_buffer,
    )
    recv_offsets = jnp.concatenate(
        [jnp.array([0], dtype=jnp.int32), jnp.cumsum(recv_counts)[:-1]]
    )

    # Distinct initial values prevent XLA CSE from merging the output buffers of
    # separate `all_to_all_metadata_sc` calls inside one SparseCore region.
    to_owner_offsets_buffer = jnp.full(
        (num_shards, collectives.METADATA_WIDTH), 2, dtype=send_offsets.dtype
    )
    to_owner_output_offsets = collectives.all_to_all_metadata_sc(
        recv_offsets,
        sharded_axis=sharded_axis,
        output=to_owner_offsets_buffer,
    )

    to_origin_offsets_buffer = jnp.full(
        (num_shards, collectives.METADATA_WIDTH), 3, dtype=send_offsets.dtype
    )
    to_origin_output_offsets = collectives.all_to_all_metadata_sc(
        send_offsets,
        sharded_axis=sharded_axis,
        output=to_origin_offsets_buffer,
    )

    # One `T(8)` row per id: the counts and offsets are not `ROW_ALIGN`-aligned,
    # so ids cannot be packed several to a row.
    operand_indices = jnp.broadcast_to(
        send_ids[:, None], (send_ids.shape[0], collectives.METADATA_WIDTH)
    )
    output_buffer_indices = jnp.zeros(
        (send_ids.shape[0] * num_shards, collectives.METADATA_WIDTH),
        dtype=send_ids.dtype,
    )

    recv_ids_padded = collectives.ragged_a2a_sc(
        operand_indices,
        output_buffer_indices,
        send_offsets,
        send_counts,
        to_owner_output_offsets,
        recv_counts,
        sharded_axis=sharded_axis,
    )
    received_ids = recv_ids_padded[:, 0]
    routing_info = base.RaggedA2ARoutingInfo(
        recv_offsets=recv_offsets,
        recv_counts=recv_counts,
        to_owner_output_offsets=to_owner_output_offsets,
        to_origin_output_offsets=to_origin_output_offsets,
        send_counts=send_counts,
        send_offsets=send_offsets,
        received_ids=received_ids,
        num_local_elements=send_ids.shape[0],
    )
    return received_ids, routing_info

  def gather_vectors(
      self,
      table: jax.Array,
      received_ids: jax.Array,
      routing_info: base.RaggedA2ARoutingInfo | None = None,
      combiner: combiner_lib.Combiner | str = combiner_lib.Combiner.SUM,
  ) -> jax.Array:
    """Stage 3: Local SparseCore gather on the shard owner."""
    del routing_info, combiner
    return primitives.sc_gather(table, received_ids)

  def exchange_vectors(
      self,
      gathered_vectors: jax.Array,
      routing_info: base.RaggedA2ARoutingInfo | None = None,
      sharded_axis: str | tuple[str, ...] = "",
  ) -> jax.Array:
    """Stage 4 (All-to-All): Routes gathered vectors back to origin devices."""
    if routing_info is None or routing_info.recv_offsets is None:
      return gathered_vectors

    embedding_dim = gathered_vectors.shape[-1]
    output_buffer_vectors = jnp.zeros(
        (routing_info.num_local_elements, embedding_dim),
        dtype=gathered_vectors.dtype,
    )

    return collectives.ragged_a2a_sc(
        gathered_vectors,
        output_buffer_vectors,
        base.require(routing_info, "recv_offsets"),
        base.require(routing_info, "recv_counts"),
        base.require(routing_info, "to_origin_output_offsets"),
        base.require(routing_info, "send_counts"),
        sharded_axis=sharded_axis,
    )

  def reduce_vectors(
      self,
      returned_vectors: jax.Array,
      inputs: base.PreparedInputs,
      context: base.StrategyContext,
      combiner: combiner_lib.Combiner | str = combiner_lib.Combiner.SUM,
      table_dtype: jax.typing.DTypeLike | None = None,
  ) -> jax.Array:
    """Stage 5: Reduces/pools returned vectors into activations [batch_size, dim]."""
    del table_dtype

    if context.sort_idx is None:
      restored_vectors = returned_vectors
    else:
      inv_sort_idx = jnp.argsort(context.sort_idx)
      restored_vectors = primitives.sc_gather(returned_vectors, inv_sort_idx)

    if inputs.segment_ids is None:
      return restored_vectors

    init_buf = base.require(inputs, "init_buf")
    valency = inputs.segment_ids.shape[0] // max(init_buf.shape[0], 1)
    activations = primitives.sc_scatter(
        init_buf,
        inputs.segment_ids,
        restored_vectors,
        indices_are_sorted=True,
    )
    return activations / combiner_lib.get_combiner_scale(combiner, valency)

  def local_gradient_reduction(
      self,
      grad_output: jax.Array,
      inputs: base.PreparedInputs,
      context: base.StrategyContext,
      combiner: combiner_lib.Combiner | str = combiner_lib.Combiner.SUM,
  ) -> jax.Array:
    """Backward Stage 5: Backprops through combiner to unpool gradient vectors."""
    sort_idx = context.sort_idx
    if inputs.segment_ids is None:
      return (
          grad_output
          if sort_idx is None
          else primitives.sc_gather(grad_output, sort_idx)
      )

    valency = inputs.segment_ids.shape[0] // max(grad_output.shape[0], 1)
    grad_scaled = grad_output / combiner_lib.get_combiner_scale(
        combiner, valency
    )
    grad_vectors = primitives.sc_gather(grad_scaled, inputs.segment_ids)
    if sort_idx is None:
      return grad_vectors
    return primitives.sc_gather(grad_vectors, sort_idx)

  def exchange_gradient_vectors(
      self,
      grad_vectors: jax.Array,
      routing_info: base.RaggedA2ARoutingInfo | None = None,
      sharded_axis: str | tuple[str, ...] = "",
  ) -> tuple[jax.Array, jax.Array]:
    """Backward Stage 4 (All-to-All): Routes gradients back to shard owners."""
    if routing_info is None:
      return grad_vectors, jnp.arange(grad_vectors.shape[0])

    if routing_info.recv_offsets is None:
      received_ids = routing_info.received_ids
      if received_ids is None:
        return grad_vectors, jnp.arange(grad_vectors.shape[0])
      return grad_vectors, received_ids

    embedding_dim = grad_vectors.shape[-1]
    received_ids = base.require(routing_info, "received_ids")

    output_buffer_grads = jnp.zeros(
        (received_ids.shape[0], embedding_dim),
        dtype=grad_vectors.dtype,
    )

    grad_gathered_vectors = collectives.ragged_a2a_sc(
        grad_vectors,
        output_buffer_grads,
        base.require(routing_info, "send_offsets"),
        base.require(routing_info, "send_counts"),
        base.require(routing_info, "to_owner_output_offsets"),
        base.require(routing_info, "recv_counts"),
        sharded_axis=sharded_axis,
    )

    sort_idx = jnp.argsort(received_ids)
    sorted_indices = jnp.sort(received_ids)
    sorted_grads = primitives.sc_gather(grad_gathered_vectors, sort_idx)
    return sorted_grads, sorted_indices
