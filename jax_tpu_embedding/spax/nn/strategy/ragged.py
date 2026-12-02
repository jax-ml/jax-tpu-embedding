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
"""SPAX ragged embedding lookup strategy."""

from typing import Any, override

import jax
import jax.numpy as jnp
from jax_tpu_embedding.spax import primitives
from jax_tpu_embedding.spax.nn import combiner as combiner_lib
from jax_tpu_embedding.spax.nn import sharding
from jax_tpu_embedding.spax.nn.strategy import base
from jax_tpu_embedding.spax.nn.strategy import dense


class RaggedLookupStrategy(dense.DenseLookupStrategy):
  """Lookup algorithm for variable-length ragged inputs with row_splits."""

  def _unpack_ragged(
      self, inputs: base.RawInputs
  ) -> tuple[tuple[jax.Array, jax.Array], jax.Array, int]:
    """Unpacks `(values, row_splits)` into `(values, row_lengths)`, `segment_ids`, and `batch_size`."""
    if not isinstance(inputs, (tuple, list)) or len(inputs) != 2:
      raise TypeError(
          f"{type(self).__name__} expects (values, row_splits) tuple/list, got"
          f" {type(inputs).__name__}."
      )
    values, row_splits = inputs
    batch_size = int(row_splits.shape[0] - 1)
    positions = jnp.arange(values.shape[0], dtype=jnp.int32)
    segment_ids = jnp.sum(
        (positions >= row_splits[1:, None]).astype(jnp.int32), axis=0
    )
    row_lengths = jnp.diff(row_splits)
    return (values, row_lengths), segment_ids, batch_size

  @override
  def prepare_forward(
      self,
      inputs: base.RawInputs | base.PreparedInputs,
      *,
      embedding_dim: int | None = None,
      dtype: jax.typing.DTypeLike | None = None,
  ) -> base.PreparedInputs:
    """Prepares variable-length ragged inputs and hoists init_buf."""
    if isinstance(inputs, base.PreparedInputs):
      return inputs
    indices, segment_ids, batch_size = self._unpack_ragged(inputs)
    init_buf = None
    if embedding_dim is not None and dtype is not None:
      init_buf = jnp.zeros((batch_size, embedding_dim), dtype=dtype)
    return base.PreparedInputs(
        indices=indices,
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
    """Prepares variable-length ragged inputs for backward updates."""
    del grad_output, opt_state
    if isinstance(inputs, base.PreparedInputs):
      return inputs
    indices, segment_ids, _ = self._unpack_ragged(inputs)
    return base.PreparedInputs(
        indices=indices,
        segment_ids=segment_ids,
    )

  @override
  def partition_and_sort_ids(
      self,
      inputs: base.PreparedInputs,
      vocab_size: int | None = None,
      num_shards: int | None = None,
      mode: sharding.ShardingMode | str = sharding.ShardingMode.MOD,
  ) -> tuple[jax.Array, jax.Array, jax.Array, base.StrategyContext]:
    """Stage 1: Partitions ragged IDs across shards and records row lengths."""
    if num_shards is None:
      num_shards = 1
    if vocab_size is None:
      raise ValueError("vocab_size must be specified")
    if not isinstance(inputs.indices, (tuple, list)):
      raise ValueError(
          "RaggedLookupStrategy expects inputs.indices to be (values,"
          " row_lengths)"
      )
    values, row_lengths = inputs.indices

    sorted_local_ids, send_counts, send_offsets, sort_idx = (
        sharding.partition_and_sort_ids(
            values, vocab_size=vocab_size, num_shards=num_shards, mode=mode
        )
    )
    context = base.StrategyContext(
        row_lengths=row_lengths,
        sort_idx=sort_idx,
    )
    return sorted_local_ids, send_counts, send_offsets, context

  @override
  def reduce_vectors(
      self,
      returned_vectors: jax.Array,
      inputs: base.PreparedInputs,
      context: base.StrategyContext,
      combiner: combiner_lib.Combiner | str = combiner_lib.Combiner.SUM,
      table_dtype: jax.typing.DTypeLike | None = None,
  ) -> jax.Array:
    """Stage 5: Reduces ragged embedding vectors by segment_id with combiner scaling."""
    del table_dtype
    sort_idx = context.sort_idx
    if sort_idx is not None:
      inv_sort_idx = jnp.argsort(sort_idx)
      restored_vectors = primitives.sc_gather(returned_vectors, inv_sort_idx)
    else:
      restored_vectors = returned_vectors

    activations = primitives.sc_scatter(
        base.require(inputs, "init_buf"),
        base.require(inputs, "segment_ids"),
        restored_vectors,
        indices_are_sorted=True,
    )

    combiner_enum = (
        combiner_lib.Combiner(combiner)
        if isinstance(combiner, str)
        else combiner
    )
    match combiner_enum:
      case combiner_lib.Combiner.SUM:
        return activations
      case combiner_lib.Combiner.MEAN:
        scale = jnp.maximum(base.require(context, "row_lengths")[:, None], 1)
        return activations / scale
      case combiner_lib.Combiner.SQRTN:
        scale = jnp.maximum(
            jnp.sqrt(base.require(context, "row_lengths")[:, None]), 1.0
        )
        return activations / scale
      case _:
        raise ValueError(f"Unsupported combiner: {combiner}")

  @override
  def local_gradient_reduction(
      self,
      grad_output: jax.Array,
      inputs: base.PreparedInputs,
      context: base.StrategyContext,
      combiner: combiner_lib.Combiner | str = combiner_lib.Combiner.SUM,
  ) -> jax.Array:
    """Backward Stage 5: Unpools gradient vectors across ragged segment IDs."""

    combiner_enum = (
        combiner_lib.Combiner(combiner)
        if isinstance(combiner, str)
        else combiner
    )
    match combiner_enum:
      case combiner_lib.Combiner.SUM:
        grad_scaled = grad_output
      case combiner_lib.Combiner.MEAN:
        scale = jnp.maximum(base.require(context, "row_lengths")[:, None], 1)
        grad_scaled = grad_output / scale
      case combiner_lib.Combiner.SQRTN:
        scale = jnp.maximum(
            jnp.sqrt(base.require(context, "row_lengths")[:, None]), 1.0
        )
        grad_scaled = grad_output / scale
      case _:
        raise ValueError(f"Unsupported combiner: {combiner}")

    grad_vectors = primitives.sc_gather(
        grad_scaled, base.require(inputs, "segment_ids")
    )
    if context.sort_idx is not None:
      return primitives.sc_gather(grad_vectors, context.sort_idx)
    return grad_vectors
