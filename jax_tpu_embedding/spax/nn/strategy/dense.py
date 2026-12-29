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

from collections.abc import Sequence
from typing import Self, override

import jax
import jax.numpy as jnp
from jax_tpu_embedding.spax import primitives
from jax_tpu_embedding.spax.nn import collectives
from jax_tpu_embedding.spax.nn import combiner as combiner_lib
from jax_tpu_embedding.spax.nn import sharding
from jax_tpu_embedding.spax.nn.strategy import base


class DenseLookupStrategy(base.LookupStrategy):
  """Dense lookup strategy supporting 1D/2D inputs for local and sharded tables."""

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
      opt_state: object = None,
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

  @classmethod
  @override
  def partition_and_sort_ids(
      cls, batch: Sequence[base.PartitionInput[Self]]
  ) -> Sequence[tuple[jax.Array, jax.Array, jax.Array, base.StrategyContext]]:
    return [cls._partition_one(item) for item in batch]

  @classmethod
  def _partition_one(
      cls, item: base.PartitionInput[Self]
  ) -> tuple[jax.Array, jax.Array, jax.Array, base.StrategyContext]:
    """Stage 1: Computes target shard, local ID, and send offsets."""
    raw_indices = item.inputs.indices
    if not isinstance(raw_indices, jax.Array):
      raise TypeError(
          f"{cls.__name__} expects array indices, got"
          f" {type(raw_indices).__name__}."
      )
    sorted_local_ids, send_counts, send_offsets, sort_idx = (
        sharding.partition_and_sort_ids(
            raw_indices,
            vocab_size=item.vocab_size,
            num_shards=item.num_shards,
            mode=item.mode,
        )
    )
    context = base.StrategyContext(sort_idx=sort_idx)
    return sorted_local_ids, send_counts, send_offsets, context

  @classmethod
  @override
  def scatter_ids(
      cls, batch: Sequence[base.ScatterInput[Self]]
  ) -> Sequence[tuple[jax.Array, base.RaggedA2ARoutingInfo]]:
    return [cls._scatter_one(item) for item in batch]

  @classmethod
  def _scatter_one(
      cls, item: base.ScatterInput[Self]
  ) -> tuple[jax.Array, base.RaggedA2ARoutingInfo]:
    """Exchanges ID counts, offsets, and IDs with shard owners."""
    send_ids = item.send_ids
    send_counts = item.send_counts
    send_offsets = item.send_offsets
    sharded_axis = item.sharded_axis
    if send_counts is None or send_offsets is None:
      raise ValueError(
          f"{cls.__name__}.scatter_ids requires `send_counts` and"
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

    # Pass a distinct output buffer for each metadata all-to-all in this region.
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

    # One `T(8)` row per id: counts and offsets are not
    # `collectives.METADATA_WIDTH`-aligned, so ids cannot be packed several to
    # a row.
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

  @classmethod
  @override
  def gather_vectors(
      cls, batch: Sequence[base.GatherInput[Self]]
  ) -> Sequence[jax.Array]:
    return [
        primitives.sc_gather(item.table, item.received_ids) for item in batch
    ]

  @classmethod
  @override
  def exchange_vectors(
      cls, batch: Sequence[base.ExchangeInput[Self]]
  ) -> Sequence[jax.Array]:
    return [cls._exchange_one(item) for item in batch]

  @classmethod
  def _exchange_one(cls, item: base.ExchangeInput[Self]) -> jax.Array:
    """Stage 4 (All-to-All): Routes gathered vectors back to origin devices."""
    gathered_vectors = item.vectors
    routing_info = item.routing_info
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
        sharded_axis=item.sharded_axis,
    )

  @classmethod
  @override
  def reduce_vectors(
      cls, batch: Sequence[base.ReduceInput[Self]]
  ) -> Sequence[jax.Array]:
    return [cls._reduce_one(item) for item in batch]

  @classmethod
  def _reduce_one(cls, item: base.ReduceInput[Self]) -> jax.Array:
    """Restores ID order and pools vectors into one row per sample."""
    returned_vectors = item.returned_vectors
    inputs = item.inputs
    context = item.context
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
    return activations / combiner_lib.get_combiner_scale(item.combiner, valency)

  @classmethod
  @override
  def local_gradient_reduction(
      cls, batch: Sequence[base.GradientInput[Self]]
  ) -> Sequence[jax.Array]:
    return [cls._local_gradient_one(item) for item in batch]

  @classmethod
  def _local_gradient_one(cls, item: base.GradientInput[Self]) -> jax.Array:
    """Unpools gradients and restores the sort order used during routing."""
    grad_output = item.grad_output
    inputs = item.inputs
    context = item.context
    sort_idx = context.sort_idx
    if inputs.segment_ids is None:
      return (
          grad_output
          if sort_idx is None
          else primitives.sc_gather(grad_output, sort_idx)
      )

    valency = inputs.segment_ids.shape[0] // max(grad_output.shape[0], 1)
    grad_scaled = grad_output / combiner_lib.get_combiner_scale(
        item.combiner, valency
    )
    grad_vectors = primitives.sc_gather(grad_scaled, inputs.segment_ids)
    if sort_idx is None:
      return grad_vectors
    return primitives.sc_gather(grad_vectors, sort_idx)

  @classmethod
  @override
  def exchange_gradient_vectors(
      cls, batch: Sequence[base.ExchangeInput[Self]]
  ) -> Sequence[tuple[jax.Array, jax.Array]]:
    return [cls._exchange_gradients_one(item) for item in batch]

  @classmethod
  def _exchange_gradients_one(
      cls, item: base.ExchangeInput[Self]
  ) -> tuple[jax.Array, jax.Array]:
    """Backward Stage 4 (All-to-All): Routes gradients back to shard owners."""
    grad_vectors = item.vectors
    routing_info = item.routing_info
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
        sharded_axis=item.sharded_axis,
    )

    sort_idx = jnp.argsort(received_ids)
    sorted_indices = jnp.sort(received_ids)
    sorted_grads = primitives.sc_gather(grad_gathered_vectors, sort_idx)
    return sorted_grads, sorted_indices
