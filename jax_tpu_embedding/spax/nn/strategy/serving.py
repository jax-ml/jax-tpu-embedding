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
"""SPAX serving embedding lookup strategy."""

from collections.abc import Callable
import enum
from typing import Any, override

import jax
from jax.experimental import xla_metadata
from jax.experimental.scheduling_groups import xla_metadata_call
import jax.numpy as jnp
from jax_tpu_embedding.spax import primitives
from jax_tpu_embedding.spax.nn import combiner as combiner_lib
from jax_tpu_embedding.spax.nn import sc_region
from jax_tpu_embedding.spax.nn import sharding
from jax_tpu_embedding.spax.nn.strategy import base
from jax_tpu_embedding.spax.optimizer import base as optimizer_base

# SparseCore vector lane count; 2-D sublane scatters of this width shard across
# all SparseCores in MegaCore mode.
_SUBLANE_WIDTH = 8


class PadMode(enum.StrEnum):
  """How padded IDs (`gather_ids == pad_value`) are excluded from pooling."""

  # SparseCore rewrites padded IDs to row 0 with zero gain inside the fused
  # SparseCore region; correct on every backend today.
  MASK = "mask"
  # IDs are passed through untouched and `sc_gather`/`sc_scatter` are annotated
  # with `_xla_sc_filter_index` for hardware-side filtering. Padded rows are
  # undefined until the SparseCore compiler honors the annotation.
  HARDWARE = "hardware"


class OobPolicy(enum.StrEnum):
  """How out-of-vocabulary `gather_ids` are handled (requires `vocab_size`)."""

  UNCHECKED = "unchecked"
  # Out-of-range IDs contribute nothing (treated like padding).
  ZERO = "zero"
  # Out-of-range IDs are clipped into `[0, vocab_size)`.
  CLAMP = "clamp"


def _unpack(
    raw: base.RawInputs,
) -> tuple[
    jax.Array,
    jax.Array | None,
    jax.Array | None,
    jax.Array | None,
    jax.Array | None,
]:
  """Splits `gather_ids` or `(gather_ids[, scatter_ids][, gains][, row_lengths][, row_splits])`."""
  if isinstance(raw, (tuple, list)):
    gather_ids, *rest = raw
    rest = tuple(rest) + (None,) * (4 - len(rest))
    return gather_ids, rest[0], rest[1], rest[2], rest[3]
  return raw, None, None, None, None


def _scatter_ids_from_row_lengths(
    row_lengths: jax.Array, num_ids: int
) -> jax.Array:
  """Expands `[batch_size]` row lengths to sorted `[num_ids]` scatter IDs on SparseCore."""
  batch_size = row_lengths.shape[0]
  if batch_size <= 1 or num_ids == 0:
    return jnp.zeros((num_ids,), dtype=jnp.int32)
  # Assumes `row_lengths` is int32 and cumulative row boundaries are within
  # `[0, num_ids)`. If out-of-bounds (OOB) errors occur (e.g. when trailing rows
  # are empty so boundary indices reach `num_ids`), restore `clamp_select` and
  # `and_convert` masking:
  #   row_idx = jax.lax.iota(jnp.int32, batch_size)
  #   in_bounds = (
  #       (row_idx < batch_size - 1) & (row_ends >= 0) & (row_ends < num_ids)
  #   )
  #   safe_ends = jnp.where(
  #       row_idx < batch_size, jnp.clip(row_ends, 0, num_ids - 1), num_ids - 1
  #   )
  row_ends = jnp.cumsum(row_lengths)
  row_boundaries = primitives.sc_scatter(
      jnp.zeros((num_ids,), dtype=jnp.int32),
      row_ends,
      jnp.array([1] * (batch_size - 1) + [0], dtype=jnp.int32),
      mode="add",
      indices_are_sorted=True,
  )
  return jnp.cumsum(row_boundaries)


def _scatter_ids_from_row_splits(
    row_splits: jax.Array, num_ids: int
) -> jax.Array:
  """Expands `[batch_size + 1]` row splits to sorted `[num_ids]` scatter IDs on SparseCore."""
  batch_size = row_splits.shape[0] - 1
  if batch_size <= 1 or num_ids == 0:
    return jnp.zeros((num_ids,), dtype=jnp.int32)
  # Assumes `row_splits` is int32 and internal row start indices are within
  # `[0, num_ids)`. If out-of-bounds (OOB) errors occur (e.g. when trailing rows
  # are empty so start indices reach `num_ids`), restore `clamp_select` and
  # `and_convert` masking:
  #   row_starts = row_splits[:batch_size].astype(jnp.int32)
  #   row_idx = jax.lax.iota(jnp.int32, batch_size)
  #   in_bounds = (
  #       (row_idx > 0)
  #       & (row_idx < batch_size)
  #       & (row_starts >= 0)
  #       & (row_starts < num_ids)
  #   )
  #   safe_starts = jnp.where(
  #       row_idx < batch_size,
  #       jnp.clip(row_starts, 0, num_ids - 1),
  #       num_ids - 1,
  #   )
  row_boundaries = primitives.sc_scatter(
      jnp.zeros((num_ids,), dtype=jnp.int32),
      row_splits,
      jnp.array([0] + [1] * (batch_size - 1) + [0], dtype=jnp.int32),
      mode="add",
      indices_are_sorted=True,
  )
  return jnp.cumsum(row_boundaries)


class ServingLookupStrategy(base.LookupStrategy):
  """SparseCore embedding lookup serving strategy executing fused gather-scatter or gather-only.

  In serving and inference workloads, embedding tables are typically replicated
  or local to each SparseCore. This strategy eliminates all-to-all
  communication.
  For multivalent features, it fuses embedding gather and activation buffer
  scatter into a single SparseCore computation via
  `@xla_metadata_call(compute_type="tpu_embedding", inlineable="false")`.
  For univalent features, it executes a pure gather on SparseCore when no
  scatter_ids are provided or when `is_univalent=True`.

  Input contract: `scatter_ids` must be sample-major (monotonically
  non-decreasing across valid entries), which is the natural row-major layout of
  a per-sample ID list; SparseCore HBM and multi-core sublane scatters rely on
  sorted indices. Pooled activations accumulate in float32 regardless of the
  table dtype; gather-only lookups keep the table dtype.

  Combiners: the SparseCore scatter accumulates unscaled sums, and `MEAN` /
  `SQRTN` normalization is applied on SparseCore inside `reduce_vectors` by
  dividing each sample by `row_lengths` (or its square root). `row_lengths` is
  the fourth optional input element; when omitted it is computed on SparseCore
  via `sc_scatter`. Passing host-computed `row_lengths` avoids that device-side
  count and lets the host choose the divisor (e.g. a sum of weights).
  Gather-only (univalent) lookups have exactly one ID per sample, so every
  combiner is the identity for them.

  CSR inputs: pooled lookups can pass `(gather_ids, None, gains, row_lengths)`
  or `(gather_ids, None, gains, None, row_splits)` with sample-major
  `gather_ids` instead of COO `scatter_ids`, which halves the host-to-device
  bytes. Sorted `scatter_ids` are then expanded from `row_lengths` or
  `row_splits` on SparseCore; entries past `sum(row_lengths)` must be padding.

  Padding: hosts commonly pad ID buffers to a static length with a sentinel
  (`pad_value`, e.g. `2**31 - 1`). Padding is detected on `gather_ids` and must
  be tail-only: every entry at and after the first padded position is padding,
  matching the hardware `filter_index` contract. Padded entries contribute
  nothing to pooled samples and are excluded from `row_lengths`; in gather-only
  lookups a padded row yields a zero vector under `PadMode.MASK`.

  This strategy is forward-only (inference) and does not support backward
  passes.
  Any invocation of backward stage methods raises `NotImplementedError`.

  Attributes:
    batch_size: Fixed or default batch size for activation buffer allocation
      when inputs are tuples of (gather_ids, scatter_ids).
    is_univalent: Whether the lookup is univalent (1 ID per sample, pure gather
      without scatter). Defaults to False.
    pad_value: Sentinel ID marking padded entries, or `None` when inputs are
      never padded.
    pad_mode: `PadMode` used when `pad_value` is set. Defaults to `MASK`.
    oob_policy: `OobPolicy` applied to non-padded `gather_ids`. Defaults to
      `UNCHECKED`.
    vocab_size: Table row count, required when `oob_policy != UNCHECKED`.
  """

  is_univalent: bool = False

  @override
  def wrap_forward(self, forward_fn: Callable[..., Any]) -> Callable[..., Any]:
    """Wraps forward pipeline in a single fused SparseCore computation."""
    if sc_region.in_sc_region():
      return forward_fn
    return xla_metadata_call(
        sc_region.sc_region()(forward_fn),
        compute_type="tpu_embedding",
        inlineable="false",
    )

  def __init__(
      self,
      batch_size: int | None = None,
      is_univalent: bool = False,
      pad_value: int | None = None,
      pad_mode: PadMode | str = PadMode.MASK,
      oob_policy: OobPolicy | str = OobPolicy.UNCHECKED,
      vocab_size: int | None = None,
  ):
    self.batch_size = batch_size
    self.is_univalent = is_univalent
    self.pad_value = pad_value
    self.pad_mode = PadMode(pad_mode)
    self.oob_policy = OobPolicy(oob_policy)
    self.vocab_size = vocab_size
    if self.oob_policy != OobPolicy.UNCHECKED and vocab_size is None:
      raise ValueError(
          f"vocab_size is required for oob_policy={self.oob_policy!r}."
      )

  @property
  def _hardware_pad_value(self) -> int | None:
    """`pad_value` to annotate SparseCore ops with, if filtering in hardware."""
    if self.pad_value is not None and self.pad_mode == PadMode.HARDWARE:
      return self.pad_value
    return None

  def _valid_mask(self, gather_ids: jax.Array) -> jax.Array | None:
    """Returns a boolean mask of valid (non-padded, in-vocabulary) `gather_ids`."""
    mask_pad = self.pad_value is not None and self.pad_mode == PadMode.MASK
    if not mask_pad and self.oob_policy != OobPolicy.ZERO:
      return None
    valid = jnp.ones(gather_ids.shape, dtype=bool)
    if mask_pad:
      valid &= gather_ids != self.pad_value
    if self.oob_policy == OobPolicy.ZERO:
      vocab_size = self.vocab_size or 0
      valid &= (gather_ids >= 0) & (gather_ids < vocab_size)
    return valid

  def _resolve_batch_size(
      self,
      row_lengths: jax.Array | None,
      row_splits: jax.Array | None,
      init_buf: jax.Array | None = None,
  ) -> int:
    """Resolves the static output batch size for pooled lookups."""
    if init_buf is not None:
      return init_buf.shape[0]
    if self.batch_size:
      return self.batch_size
    if row_lengths is not None:
      return row_lengths.shape[0]
    if row_splits is not None:
      return row_splits.shape[0] - 1
    return 0

  @override
  def prepare_forward(
      self,
      inputs: base.RawInputs | base.PreparedInputs,
      *,
      embedding_dim: int | None = None,
      dtype: jax.typing.DTypeLike | None = None,
  ) -> base.PreparedInputs:
    """Prepares inputs for serving (gather-scatter or pure gather)."""
    if isinstance(inputs, base.PreparedInputs):
      return inputs
    _, scatter_ids, _, row_lengths, row_splits = _unpack(inputs)
    if row_lengths is not None and row_splits is not None:
      raise ValueError("row_lengths and row_splits are mutually exclusive.")
    is_pooled = (
        scatter_ids is not None
        or row_lengths is not None
        or row_splits is not None
    )

    init_buf = None
    if is_pooled:
      batch_size = self._resolve_batch_size(row_lengths, row_splits)
      if embedding_dim is not None and dtype is not None and batch_size > 0:
        # SparseCore scatter-add does not support bf16 operands: pool bf16
        # tables in f32.
        acc_dtype = jnp.result_type(dtype, jnp.float32)
        init_buf = jnp.zeros((batch_size, embedding_dim), dtype=acc_dtype)

    return base.PreparedInputs(indices=inputs, init_buf=init_buf)

  def partition_and_sort_ids(
      self,
      inputs: base.PreparedInputs,
      vocab_size: int | None = None,
      num_shards: int | None = None,
      mode: sharding.ShardingMode | str = sharding.ShardingMode.MOD,
  ) -> tuple[jax.Array, None, None, base.StrategyContext]:
    """Stage 1: Demuxes gather_ids for sc_gather and scatter_ids for sc_scatter."""
    del vocab_size, num_shards, mode
    gather_ids, scatter_ids, gains, row_lengths, row_splits = _unpack(
        inputs.indices
    )
    if scatter_ids is None:
      if row_splits is not None:
        scatter_ids = _scatter_ids_from_row_splits(
            row_splits, gather_ids.shape[0]
        )
      elif row_lengths is not None:
        scatter_ids = _scatter_ids_from_row_lengths(
            row_lengths, gather_ids.shape[0]
        )

    mask_pad = self.pad_value is not None and self.pad_mode == PadMode.MASK
    padded = gather_ids == self.pad_value if mask_pad else None
    valid = self._valid_mask(gather_ids)
    if self.oob_policy == OobPolicy.CLAMP:
      vocab_size = self.vocab_size or 0
      gather_ids = jnp.clip(gather_ids, 0, vocab_size - 1)
    if valid is not None:
      gather_ids = jnp.where(valid, gather_ids, 0)
      # Keep the 1D float32 `gains` computation separate from the 2D vector
      # scaling fusion in `reduce_vectors` so mixed-dtype (e.g. bfloat16) 2D
      # fusions do not absorb 1D int32/float32 producers across a broadcast.
      unmasked_gains = (
          jnp.float32(1.0) if gains is None else gains.astype(jnp.float32)
      )
      with xla_metadata.fuse_limit():
        gains = jnp.where(valid, unmasked_gains, jnp.float32(0.0))
      if scatter_ids is not None and padded is not None:
        # Map tail-padded scatter IDs to the last sample so `scatter_ids` stays
        # monotonically non-decreasing for sorted SparseCore scatters.
        batch_size = self._resolve_batch_size(
            row_lengths, row_splits, inputs.init_buf
        )
        scatter_ids = jnp.where(padded, max(batch_size - 1, 0), scatter_ids)
    elif gains is not None and gains.dtype != jnp.float32:
      with xla_metadata.fuse_limit():
        gains = gains.astype(jnp.float32)

    return (
        gather_ids,
        None,
        None,
        base.StrategyContext(
            scatter_ids=scatter_ids, gains=gains, row_lengths=row_lengths
        ),
    )

  def scatter_ids(
      self,
      send_ids: jax.Array,
      send_counts: jax.Array | None = None,
      send_offsets: jax.Array | None = None,
      embedding_dim: int = 0,
      sharded_axis: str | tuple[str, ...] = "",
  ) -> tuple[jax.Array, None]:
    """Stage 2: Local pass-through routing for serving."""
    del send_counts, send_offsets, embedding_dim, sharded_axis
    return send_ids, None

  def gather_vectors(
      self,
      table: jax.Array,
      received_ids: jax.Array,
      routing_info: base.RaggedA2ARoutingInfo | None = None,
      combiner: combiner_lib.Combiner | str = combiner_lib.Combiner.SUM,
  ) -> jax.Array:
    """Stage 3: Gathers vectors on SparseCore."""
    del routing_info, combiner
    return primitives.sc_gather(
        table, received_ids, pad_value=self._hardware_pad_value
    )

  def exchange_vectors(
      self,
      gathered_vectors: jax.Array,
      routing_info: base.RaggedA2ARoutingInfo | None = None,
      sharded_axis: str | tuple[str, ...] = "",
  ) -> jax.Array:
    """Stage 4: Local pass-through for serving."""
    del routing_info, sharded_axis
    return gathered_vectors

  def reduce_vectors(
      self,
      returned_vectors: jax.Array,
      inputs: base.PreparedInputs,
      context: base.StrategyContext,
      combiner: combiner_lib.Combiner | str = combiner_lib.Combiner.SUM,
      table_dtype: jax.typing.DTypeLike | None = None,
  ) -> jax.Array:
    """Stage 5: Scatters gathered vectors into activation buffer and normalizes."""
    combiner_enum = combiner_lib.Combiner(combiner)
    del table_dtype

    scatter_ids = context.scatter_ids
    if scatter_ids is None:
      if context.gains is not None:
        acc_dtype = jnp.result_type(returned_vectors.dtype, jnp.float32)
        gains = context.gains.astype(acc_dtype)
        returned_vectors = (
            returned_vectors.astype(acc_dtype) * gains[:, None]
        ).astype(returned_vectors.dtype)
      return returned_vectors

    if not self.batch_size and inputs.init_buf is None:
      raise ValueError(
          "batch_size must be specified at compile time for multivalent"
          " scatter."
      )

    init_buf = base.require(inputs, "init_buf")
    returned_vectors = returned_vectors.astype(init_buf.dtype)
    if context.gains is not None:
      gains = context.gains.astype(init_buf.dtype)
      returned_vectors = returned_vectors * gains[:, None]
    # `scatter_ids` are sample-major by contract (see class docstring); HBM and
    # multi-core sublane SparseCore scatters require sorted indices.
    activations = primitives.sc_scatter(
        init_buf,
        scatter_ids,
        returned_vectors,
        mode="add",
        indices_are_sorted=True,
        pad_value=self._hardware_pad_value,
    )
    if combiner_enum == combiner_lib.Combiner.SUM:
      return activations

    row_lengths = context.row_lengths
    if row_lengths is None:
      raw_gather_ids, *_ = _unpack(inputs.indices)
      valid = self._valid_mask(raw_gather_ids)
      weights = (
          jnp.ones(scatter_ids.shape, dtype=jnp.float32)
          if valid is None
          else valid.astype(jnp.float32)
      )
      # Use a 2-D sublane-wide scatter instead of a 1-D element scatter so
      # multi-core SparseCore lowering shards the accumulation across all
      # SparseCores rather than executing an unpredicated single-core scatter.
      weights_2d = jnp.broadcast_to(
          weights[:, None], (scatter_ids.shape[0], _SUBLANE_WIDTH)
      )
      counts_2d = primitives.sc_scatter(
          jnp.zeros((init_buf.shape[0], _SUBLANE_WIDTH), dtype=jnp.float32),
          scatter_ids,
          weights_2d,
          mode="add",
          indices_are_sorted=True,
          pad_value=self._hardware_pad_value,
      )
      counts = jnp.sum(counts_2d, axis=1) * (1.0 / _SUBLANE_WIDTH)
    else:
      counts = row_lengths.astype(jnp.float32)
    if combiner_enum == combiner_lib.Combiner.SQRTN:
      counts = jnp.sqrt(counts)
    # Empty samples keep their zero activations instead of producing NaN.
    scale = jnp.where(counts > 0, 1.0 / counts, 0.0)
    return activations * scale[:, None].astype(activations.dtype)

  @override
  def post_forward(
      self,
      activations: jax.Array,
      inputs: base.PreparedInputs,
      combiner: combiner_lib.Combiner | str = combiner_lib.Combiner.SUM,
  ) -> jax.Array:
    """Post-forward hook (no-op; all serving ops run on SparseCore)."""
    combiner_lib.Combiner(combiner)
    del inputs
    return activations

  @override
  def prepare_backward(
      self,
      inputs: base.RawInputs | base.PreparedInputs,
      *,
      grad_output: jax.Array | None = None,
      opt_state: Any = None,
  ) -> base.PreparedInputs:
    """Backward input preparation: Not supported in serving strategy."""
    del inputs, grad_output, opt_state
    raise NotImplementedError(
        "ServingLookupStrategy does not support backward pass."
    )

  def local_gradient_reduction(
      self,
      grad_output: jax.Array,
      inputs: base.PreparedInputs,
      context: base.StrategyContext,
      combiner: combiner_lib.Combiner | str = combiner_lib.Combiner.SUM,
  ) -> jax.Array:
    """Backward Stage 5: Not supported in serving strategy."""
    del grad_output, inputs, context, combiner
    raise NotImplementedError(
        "ServingLookupStrategy does not support backward pass."
    )

  def exchange_gradient_vectors(
      self,
      grad_vectors: jax.Array,
      routing_info: base.RaggedA2ARoutingInfo | None = None,
      sharded_axis: str | tuple[str, ...] = "",
  ) -> tuple[jax.Array, jax.Array]:
    """Backward Stage 4: Not supported in serving strategy."""
    del grad_vectors, routing_info, sharded_axis
    raise NotImplementedError(
        "ServingLookupStrategy does not support backward pass."
    )

  @override
  def fused_scatter_and_optimizer_update(
      self,
      table: jax.Array,
      opt_state: Any,
      scatter_indices: jax.Array,
      grad_vectors: jax.Array,
      optimizer: optimizer_base.FusedOptimizer,
  ) -> tuple[jax.Array, Any]:
    """Backward Stage 3: Not supported in serving strategy."""
    del table, opt_state, scatter_indices, grad_vectors, optimizer
    raise NotImplementedError(
        "ServingLookupStrategy does not support backward pass."
    )
