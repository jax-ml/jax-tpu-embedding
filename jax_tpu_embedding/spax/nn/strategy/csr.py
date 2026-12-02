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
"""SPAX CSR embedding lookup strategy using sparse_map_row."""

from collections.abc import Callable
import functools
from typing import Any, override

import jax
from jax.experimental import xla_metadata
from jax.experimental.scheduling_groups import xla_metadata_call
import jax.numpy as jnp
from jax_tpu_embedding.spax import primitives
from jax_tpu_embedding.spax.nn import collectives
from jax_tpu_embedding.spax.nn import combiner as combiner_lib
from jax_tpu_embedding.spax.nn import sc_region
from jax_tpu_embedding.spax.nn import sharding
from jax_tpu_embedding.spax.nn.strategy import base
from jax_tpu_embedding.spax.optimizer import base as optimizer_base

# `sc_sparse_gather` and `sparse_map_row` read `row_ptrs[i]` as the END of the
# real data in row `i`, and start row `i` at
# `round_up(row_ptrs[i-1], ROW_ALIGN)`.
ROW_ALIGN = primitives.SPARSE_GATHER_PAD_WIDTH

# Default padding id: the largest `int32`, so it sorts after every real id.
_INT32_MAX = int(jnp.iinfo(jnp.int32).max)


def _exclusive_cumsum(x: jax.Array) -> jax.Array:
  """Exclusive cumsum of a 1D array, i.e. `[0, x[0], x[0]+x[1], ...]`."""
  # `lax.pad` instead of `jnp.concatenate`, which does not fuse on SparseCore.
  return jax.lax.pad(jnp.cumsum(x), jnp.array(0, dtype=x.dtype), [(1, -1, 0)])


def _shift_right(x: jax.Array) -> jax.Array:
  """`[0, x[0], ..., x[-2]]` of a 1D array."""
  return jax.lax.pad(x, jnp.array(0, dtype=x.dtype), [(1, -1, 0)])


def _vary_like(x: jax.Array, like: jax.Array) -> jax.Array:
  """Marks `x` as varying over the manual mesh axes `like` varies over.

  `jax.lax.cond` requires both branches to have the same `shard_map` types,
  but SparseCore primitive outputs are not marked as varying.

  Args:
    x: Array to cast.
    like: Array whose varying manual axes `x` gets.

  Returns:
    `x`, varying over at least the manual axes `like` varies over.
  """
  missing = tuple(jax.typeof(like).mat.varying - jax.typeof(x).mat.varying)
  return jax.lax.pcast(x, missing, to="varying") if missing else x


def _any_greater_than(row_sizes: jax.Array, threshold: int) -> jax.Array:
  """Scalar `True` if any row is longer than `threshold` (XLA `AnyGreaterThan`)."""
  # Like XLA's `Sum`, count with a cumsum and read its last element: SparseCore
  # cannot lower a reduction to a scalar.
  num_greater = jnp.cumsum((row_sizes > threshold).astype(jnp.int32))[-1:]
  return jnp.reshape(num_greater, ()) > 0


def _mark_row_boundaries(
    row_ends: jax.Array,
    num_positions: int,
    updates: jax.Array | None = None,
) -> jax.Array:
  """Adds `updates` at the `row_ends` positions of a zero array.

  XLA `MarkRowBoundaries`. Empty rows share a row end, so their updates add up.

  Args:
    row_ends: `[rows]` positions, sorted ascending, at most `num_positions`.
    num_positions: Length of the result.
    updates: `[rows]` values to add, ones by default.

  Returns:
    The `[num_positions]` array.
  """
  if updates is None:
    updates = jnp.ones_like(row_ends)
  # A row can end at `num_positions`, so scatter into a longer buffer and slice
  # it back instead of bounds checking the row ends.
  row_boundaries = primitives.sc_scatter(
      jnp.zeros((num_positions + ROW_ALIGN,), dtype=row_ends.dtype),
      row_ends,
      updates,
      mode="add",
      indices_are_sorted=True,
  )
  return row_boundaries[:num_positions]


def _is_not_pad_and_dense_rank(
    row_ptrs: jax.Array, num_positions: int
) -> tuple[jax.Array, jax.Array]:
  """Finds the alignment gaps of a CSR buffer from its row pointers.

  XLA `ComputeIsNotPadMaskAndDenseRank`. Row `i` ends at `row_ptrs[i]` and the
  next row starts at that end rounded up to `ROW_ALIGN`, so the positions in
  between are padding. For `row_ptrs = [3, 10, ...]`:

    ends          = [0, 0, 0, 1, 0, 0, 0, 0,  0, 0, 1, ...]
    next starts   = [0, 0, 0, 0, 0, 0, 0, 0,  1, 0, 0, ...]
    is_pad        = [0, 0, 0, 1, 1, 1, 1, 1,  0, 0, 1, ...]

  Args:
    row_ptrs: `[rows]` CSR row ends.
    num_positions: Length of the CSR buffer.

  Returns:
    The `[num_positions]` mask of the positions that are not padding, and the
    rank of each position among them (the rank of the last one before it at
    padding).
  """
  row_ends = _mark_row_boundaries(row_ptrs, num_positions)
  next_row_starts = _mark_row_boundaries(
      sharding.round_up(row_ptrs, ROW_ALIGN), num_positions
  )
  is_not_pad = jnp.cumsum(row_ends - next_row_starts) == 0
  dense_rank = jnp.cumsum(is_not_pad.astype(jnp.int32)) - 1
  return is_not_pad, dense_rank


def _sort_key_bitwidth(max_key: int, pad_value: int) -> int:
  """Number of low key bits a SparseCore sort needs to put padding last.

  One bit more than `max_key` needs, so that the padding's low bits can sort
  after every real key. If those low bits of `pad_value` are
  not all ones (unlike `INT32_MAX`), all of `pad_value`'s bits are kept.
  The goal is to reduce the number of passes during the radix sort.

  Args:
    max_key: Largest real key.
    pad_value: Padding key, larger than every real key.

  Returns:
    The `_xla_sc_key_bitwidth` for the sort.
  """
  key_bitwidth = max(1, max_key.bit_length()) + 1
  low_bits = (1 << key_bitwidth) - 1
  if pad_value & low_bits == low_bits:
    return key_bitwidth
  return max(key_bitwidth, pad_value.bit_length())


def _run_sparse_map_row(map_fn, csrs, *args, **kwargs):
  """Helper to wrap jitting and XLA metadata for sparse_map_row."""
  if sc_region.in_sc_region():
    return primitives.sparse_map_row(map_fn, csrs, *args, **kwargs)

  @jax.jit
  @xla_metadata_call(compute_type="tpu_embedding", inlineable="false")
  def run_func(c, *a):
    return primitives.sparse_map_row(map_fn, c, *a, **kwargs)

  return run_func(csrs, *args)


def _uniques_mask_pred(local_ids: jax.Array, pad_value: int) -> jax.Array:
  """`True` at the first occurrence of each id of a sorted row."""
  previous_ids = jax.lax.pad(
      local_ids, jnp.array(pad_value, dtype=local_ids.dtype), ((1, -1, 0),)
  )
  return previous_ids != local_ids


def _reduce_duplicates_fn(
    unused_row_idx: jax.Array,
    unused_nnz: jax.Array,
    local_ids: jax.Array,
    *,
    max_unique_ids: int,
    pad_value: int,
) -> tuple[jax.Array, ...]:
  """Per-row body of the stage 1 duplicate reduction (XLA `%reduce_duplicates`).

  Args:
    unused_row_idx: Index of the row being mapped.
    unused_nnz: Number of real ids in the row.
    local_ids: The row's ids, sorted ascending, `pad_value` at padding.
    max_unique_ids: Width of the output row.
    pad_value: Padding id.

  Returns:
    The row's distinct ids packed at the start of a `[max_unique_ids]` row,
    `pad_value` after them. The row's ELL size is the number of distinct ids.
  """
  del unused_row_idx, unused_nnz
  uniques_mask_pred = _uniques_mask_pred(local_ids, pad_value)
  uniques_mask = uniques_mask_pred.astype(jnp.int32)
  # Slot of each distinct id in the packed row; `pad_value` entries are skipped
  # by the scatter.
  unique_slots = jnp.where(
      uniques_mask_pred, jnp.cumsum(uniques_mask) - 1, pad_value
  )
  unique_ids = primitives.sc_scatter(
      jnp.full((max_unique_ids,), pad_value, dtype=local_ids.dtype),
      unique_slots,
      local_ids,
      mode="overwrite",
  )
  return (unique_ids,)


def _unique_mask_fn(
    unused_row_idx: jax.Array,
    unused_nnz: jax.Array,
    local_ids: jax.Array,
    *,
    pad_value: int,
) -> tuple[jax.Array, ...]:
  """Per-row body of the stage 1 unique mask (XLA `%calculate_unique_mask`)."""
  del unused_row_idx, unused_nnz
  return (_uniques_mask_pred(local_ids, pad_value).astype(jnp.int32),)


class DedupedCsrLookupStrategy(base.LookupStrategy):
  """Hardware duplicate-reduction CSR lookup algorithm using sparse_map_row.

  In SparseCore MegaCore mode, all SparseCores on a TPU device act as a single
  MegaCore, so the embedding table and CSR rows are partitioned across TPU
  devices (`num_shards` rows, one per target TPU device) rather than individual
  SparseCores.

  Sharded lookups and updates must be compiled with
  `xla_tpu_sc_enable_collectives_in_tpu_embedding` and
  `xla_tpu_debug_disable_sparse_core_all_to_all_spmem_bounce_buffer`: the
  ragged all-to-alls are not serialized against each other or against the
  backward sort, and the second flag keeps them from racing on SparseCore
  shared memory.

  Each variable-window step checks at runtime whether any CSR row is longer
  than its per-row limit and, if so, falls back to a fixed-window
  implementation without per-row limits. Stage 1 compares the
  ids of each row with `max_ids_per_device`, the later steps compare the
  distinct ids received with `max_unique_ids_per_device`. The per-device totals
  must still fit `num_shards * max_unique_ids_per_device`. A row within
  `max_ids_per_device` ids that holds more than `max_unique_ids_per_device`
  distinct ids overflows the stage 1 ELL table and gives wrong results.

  Attributes:
    local_batch_size: Fixed batch size per shard.
    max_ids_per_device: Upper bound on the ids a TPU device sends to any one
      target TPU device shard, i.e. on the length of a CSR row (in MegaCore
      mode, each CSR row targets a TPU device rather than an individual
      SparseCore). Sizes the per-row SparseCore buffers of the stage 1
      `sparse_map_row`s. Required.
    max_unique_ids_per_device: Upper bound on the distinct ids a TPU device
      sends to any one target TPU device shard (one CSR row). Width of the stage
      1 ELL table and per-device capacity of every exchange buffer (XLA
      `max_unique_nonzeros_per_row`). Required.
    pad_value: Id that pads the CSR `indices` and `segment_ids`. It must be
      larger than every real id and sample id, because the SparseCore sorts rely
      on padding sorting last; a smaller value (e.g. `-1`) silently gives wrong
      results. The strategy pads its own buffers with it as well, and passes it
      to the optimizer. Defaults to `INT32_MAX`.
  """

  def __init__(
      self,
      local_batch_size: int | None = None,
      max_ids_per_device: int | None = None,
      max_unique_ids_per_device: int | None = None,
      pad_value: int = _INT32_MAX,
  ):
    self.local_batch_size = local_batch_size
    self.max_ids_per_device = max_ids_per_device
    self.max_unique_ids_per_device = max_unique_ids_per_device
    self.pad_value = int(pad_value)

  def _max_unique_ids(self) -> int:
    """`max_unique_ids_per_device` rounded up to `ROW_ALIGN`."""
    if self.max_unique_ids_per_device is None:
      raise ValueError(
          "max_unique_ids_per_device must be specified via"
          " DedupedCsrLookupStrategy(max_unique_ids_per_device=...)."
      )
    return sharding.round_up(self.max_unique_ids_per_device, ROW_ALIGN)

  def _max_ids(self, num_elements: int) -> int:
    """`max_ids_per_device` rounded up to `ROW_ALIGN` and capped at `num_elements`."""
    if self.max_ids_per_device is None:
      raise ValueError(
          "max_ids_per_device must be specified via"
          " DedupedCsrLookupStrategy(max_ids_per_device=...)."
      )
    return min(
        sharding.round_up(self.max_ids_per_device, ROW_ALIGN), num_elements
    )

  def _unpack_csr(
      self, inputs: Any
  ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    if not isinstance(inputs, (tuple, list)) or len(inputs) != 4:
      raise TypeError(
          f"{type(self).__name__} expects 4-element (row_ptrs, indices,"
          f" segment_ids, gains) tuple/list, got {type(inputs).__name__}."
      )
    row_ptrs, indices, segment_ids, gains = inputs
    return row_ptrs, indices, segment_ids, gains

  @override
  def prepare_forward(
      self,
      inputs: base.RawInputs | base.PreparedInputs,
      *,
      embedding_dim: int | None = None,
      dtype: jax.typing.DTypeLike | None = None,
  ) -> base.PreparedInputs:
    """Prepares CSR/duplicate-reduced inputs and hoists init_buf."""
    if isinstance(inputs, base.PreparedInputs):
      return inputs
    csr_tuple = self._unpack_csr(inputs)
    batch_size = self.local_batch_size or 0
    init_buf = None
    if embedding_dim is not None and dtype is not None and batch_size > 0:
      init_buf = jnp.zeros((batch_size, embedding_dim), dtype=dtype)
    return base.PreparedInputs(
        indices=csr_tuple,
        init_buf=init_buf,
    )

  def partition_and_sort_ids(
      self,
      inputs: base.PreparedInputs,
      vocab_size: int | None = None,
      num_shards: int | None = None,
      mode: sharding.ShardingMode | str = sharding.ShardingMode.MOD,
  ) -> tuple[jax.Array, jax.Array, jax.Array, base.StrategyContext]:
    """Stage 1: Deduplicates ids on SparseCore and derives the send metadata.

    XLA `%sc_forward_pass` (Stage 1): `SparseMapRow(reduce_duplicates)` writes
    each row's distinct ids into an ELL table and returns the per-row unique
    counts (`unique_row_sizes`); `SparseMapRow(calculate_unique_mask)` followed
    by a masked flat cumsum (`%calculate_global_reverse_index`) gives the global
    reverse index.

    A row longer than `max_ids_per_device` switches to
    `_fixed_window_reduce_duplicates` instead (XLA
    `FixedOrVariableWindowReduceDuplicates`), which packs the rows back to back
    in the same buffer and returns the packed send offsets.

    Args:
      inputs: Prepared CSR inputs `(row_ptrs, indices, segment_ids, gains)`.
      vocab_size: Unused; kept for interface compatibility.
      num_shards: Number of table shards, i.e. CSR rows to send.
      mode: Unused; the inputs are pre-partitioned on the host.

    Returns:
      The `[rows, max_unique_ids]` ELL table of deduplicated ids, the
      per-shard unique counts and send offsets, and the context for stage 5
      and the backward pass.
    """
    del vocab_size, mode
    if self.local_batch_size is None:
      raise ValueError(
          "local_batch_size must be specified via"
          " DedupedCsrLookupStrategy(local_batch_size=...)."
      )
    if num_shards is None:
      num_shards = 1
    if num_shards < 1:
      raise ValueError(
          "DedupedCsrLookupStrategy requires num_shards >= 1, got"
          f" {num_shards}."
      )
    row_ptrs, indices, _, gains = self._unpack_csr(inputs.indices)
    num_rows = row_ptrs.shape[0]
    if num_rows < num_shards:
      raise ValueError(
          f"row_ptrs must have at least num_shards={num_shards} entries (got"
          f" {num_rows})."
      )
    max_unique_ids = self._max_unique_ids()
    max_ids = self._max_ids(indices.shape[0])

    def variable_window(
        row_ptrs: jax.Array, indices: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
      # `unique_ids_tbl[i, :unique_row_sizes[i]]` are row `i`'s distinct ids.
      unique_row_sizes, unique_ids_tbl = _run_sparse_map_row(
          functools.partial(
              _reduce_duplicates_fn,
              max_unique_ids=max_unique_ids,
              pad_value=self.pad_value,
          ),
          (row_ptrs, indices),
          max_non_zeroes_per_row=max_ids,
          output_format="ell",
          pad_value=self.pad_value,
      )
      _, uniques_mask = _run_sparse_map_row(
          functools.partial(_unique_mask_fn, pad_value=self.pad_value),
          (row_ptrs, indices),
          max_non_zeroes_per_row=max_ids,
          pad_value=self.pad_value,
      )
      # `sparse_map_row` writes `pad_value` into the alignment gap after each
      # row of a 1D integer output and leaves the tail after the last row
      # untouched, so re-mask with the input ids like
      # `%calculate_global_reverse_index` does.
      uniques_mask = jnp.where(indices != self.pad_value, uniques_mask, 0)
      # `jax.lax.cond` requires both branches to vary over the same manual mesh
      # axes, which `sparse_map_row` outputs are not marked with.
      return (
          _vary_like(unique_ids_tbl, indices),
          _vary_like(unique_row_sizes, indices),
          _vary_like(uniques_mask, indices),
      )

    def fixed_window(
        row_ptrs: jax.Array, indices: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
      unique_ids, unique_row_sizes, uniques_mask = (
          self._fixed_window_reduce_duplicates(
              row_ptrs, indices, num_unique_slots=num_rows * max_unique_ids
          )
      )
      # Same shape as the variable-window ELL table, but the rows are packed
      # back to back at the send offsets computed below.
      unique_ids_tbl = jnp.reshape(unique_ids, (num_rows, max_unique_ids))
      return (
          _vary_like(unique_ids_tbl, indices),
          _vary_like(unique_row_sizes, indices),
          _vary_like(uniques_mask, indices),
      )

    # XLA `ComputeAnyGreaterThanForRowPtrs`: like XLA, stage 1 only compares
    # the row lengths with `max_ids`; the distinct ids are not known yet.
    id_row_sizes = row_ptrs - sharding.round_up(
        _shift_right(row_ptrs), ROW_ALIGN
    )
    use_fixed_window = _any_greater_than(id_row_sizes, max_ids)
    unique_ids_tbl, unique_row_sizes, uniques_mask = jax.lax.cond(
        use_fixed_window, fixed_window, variable_window, row_ptrs, indices
    )
    # Row `i` of the ELL table holds the ids for shard `i`, packed at the start
    # of the row (XLA `unique_row_sizes` and `ell_starts`). Keep all rows when
    # `num_shards == 1` because XLA SparseCore treats 1-element `s32[1]` slices
    # as scalars that cannot be vectorized.
    send_counts = (
        unique_row_sizes if num_shards == 1 else unique_row_sizes[:num_shards]
    )
    send_offsets = _exclusive_cumsum(jnp.full_like(send_counts, max_unique_ids))
    # The fixed window packs the rows back to back, each padded to `ROW_ALIGN`
    # (XLA `padded_row_starts_for_unique_ids`).
    send_offsets = jnp.where(
        use_fixed_window,
        _exclusive_cumsum(sharding.round_up(send_counts, ROW_ALIGN)),
        send_offsets,
    )
    # Global reverse index: the rank of each lookup's distinct id among all
    # distinct ids of this device in CSR order, which is the order stage 4
    # returns the vectors in, packed without alignment gaps. Padding is
    # `pad_value` and skipped by hardware `filter_index` in stage 5
    # (`%calculate_global_reverse_index`).
    rev_idx = jnp.where(
        indices != self.pad_value, jnp.cumsum(uniques_mask) - 1, self.pad_value
    )
    # Single-shard execution currently reuses the multi-shard deduplication
    # path and `rev_idx` calculation; a dedicated single-shard pass can use
    # only sort, gather, and scatter ops.
    if num_shards == 1:
      # `sparse_map_row` only writes `round_up(unique_row_sizes[i], ROW_ALIGN)`
      # elements of each ELL row and leaves the rest of the HBM buffer zeroed.
      # Without an all-to-all into a `pad_value`-filled receive buffer, pack
      # the distinct ids directly into a `pad_value`-initialized flat buffer so
      # the unsharded backward update skips the unused tail.
      unique_ids_tbl = primitives.sc_scatter(
          jnp.full(
              (num_rows * max_unique_ids,), self.pad_value, dtype=indices.dtype
          ),
          rev_idx,
          indices,
          mode="overwrite",
          indices_are_sorted=True,
          pad_value=self.pad_value,
      )

    context = base.StrategyContext(
        row_ptrs=row_ptrs,
        gains=gains,
        rev_idx=rev_idx,
        send_counts=send_counts,
    )
    return unique_ids_tbl, send_counts, send_offsets, context

  def _fixed_window_reduce_duplicates(
      self,
      row_ptrs: jax.Array,
      indices: jax.Array,
      *,
      num_unique_slots: int,
  ) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Stage 1 duplicate reduction without per-row limits.

    XLA `FixedWindowReduceDuplicatesWithExtendedOutput`: works on the whole
    flat CSR buffer instead of one row at a time, so rows may be longer than
    `max_ids_per_device` and hold more than `max_unique_ids_per_device`
    distinct ids, as long as all of them fit `num_unique_slots`.

    Args:
      row_ptrs: `[rows]` CSR row ends; row `i` starts at `row_ptrs[i - 1]`
        rounded up to `ROW_ALIGN`.
      indices: `[n]` ids, sorted within each row, `pad_value` elsewhere.
      num_unique_slots: Size of the flat output buffer.

    Returns:
      The `[num_unique_slots]` distinct ids, the rows packed back to back,
      each padded to `ROW_ALIGN` with `pad_value`; the `[rows]` per-row
      distinct id counts; and the `[n]` mask of each id's first occurrence in
      its row.
    """
    num_ids = indices.shape[0]
    pad_value = self.pad_value
    is_not_pad = indices != pad_value
    # XLA `ComputeFixedWindowUniqueMask`: an id is a row's first occurrence if
    # it differs from its left neighbour or starts the row. A row starts at the
    # previous row's end rounded up to `ROW_ALIGN`.
    row_boundaries = _mark_row_boundaries(
        sharding.round_up(row_ptrs, ROW_ALIGN), num_ids
    )
    uniques_mask = (
        (_uniques_mask_pred(indices, pad_value) | (row_boundaries != 0))
        & is_not_pad
    ).astype(jnp.int32)
    # XLA `ComputePerRowPadding`. The cumsum of the row boundaries is the row of
    # each position, and adding up the mask per row gives the row's distinct
    # ids. Unlike XLA, the ids buffer is not dynamically sized, so skip the
    # padding: after the last row, its "row" is out of range.
    partition_ids = jnp.cumsum(row_boundaries)
    unique_row_sizes = primitives.sc_scatter(
        jnp.zeros_like(row_ptrs),
        jnp.where(is_not_pad, partition_ids, pad_value),
        uniques_mask,
        mode="add",
        indices_are_sorted=True,
        pad_value=pad_value,
    )
    # The rows are packed back to back, each padded to `ROW_ALIGN`. Adding a
    # row's padding at its end shifts the ids of all the rows after it.
    num_pad = sharding.round_up(unique_row_sizes, ROW_ALIGN) - unique_row_sizes
    num_pad_at_row_boundaries = _mark_row_boundaries(row_ptrs, num_ids, num_pad)
    # Slot of each id: its rank among the distinct ids plus the padding of the
    # rows before it. Duplicates get the slot of their first occurrence.
    slots = jnp.cumsum(uniques_mask + num_pad_at_row_boundaries) - 1
    # XLA asserts that the padded distinct ids fit the buffer; without an
    # assert, the ids that do not fit are dropped.
    slots = jnp.where(is_not_pad & (slots < num_unique_slots), slots, pad_value)
    send_ids = primitives.sc_scatter(
        jnp.full((num_unique_slots,), pad_value, dtype=indices.dtype),
        slots,
        indices,
        mode="overwrite",
        indices_are_sorted=True,
        pad_value=pad_value,
    )
    return send_ids, unique_row_sizes, uniques_mask

  def _check_combiner(self, combiner: combiner_lib.Combiner | str) -> None:
    if combiner_lib.Combiner(combiner) != combiner_lib.Combiner.SUM:
      raise NotImplementedError(
          f"{type(self).__name__} only supports Combiner.SUM; fold combiner"
          f" weights into `gains` during CSR preprocessing (got {combiner!r})."
      )

  def scatter_ids(
      self,
      send_ids: jax.Array,
      send_counts: jax.Array | None = None,
      send_offsets: jax.Array | None = None,
      embedding_dim: int = 0,
      sharded_axis: str | tuple[str, ...] = "",
  ) -> tuple[jax.Array, base.RaggedA2ARoutingInfo]:
    """Stage 2 (All-to-All): Exchanges unique counts and ids with shard owners.

    XLA `%sc_forward_pass` up to `SparseGather`: an all-to-all of the unique
    counts, an all-to-all of the `ROW_ALIGN`-aligned receive offsets they imply,
    and a ragged all-to-all of the unique ids. Each source's ids land at a
    `ROW_ALIGN`-aligned offset, as `sc_sparse_gather` expects, in whole chunks
    of `round_up(count, ROW_ALIGN)` ids, so the alignment gap after each
    received chunk holds the sender's `pad_value` padding. Written so that it
    compiles inside the single fused SparseCore region opened by
    `wrap_forward`.

    Args:
      send_ids: `[rows, max_unique_ids]` ELL table of deduplicated ids, shard
        `i`'s packed at the start of row `i` (from the fixed-window stage 1, the
        rows are packed back to back instead).
      send_counts: Number of ids sent to each shard.
      send_offsets: Offset of each shard's ids in the flattened `send_ids`.
      embedding_dim: Length of the innermost SparseCore routing dimension.
      sharded_axis: Sharding mesh axis name(s).

    Returns:
      The ids received from all shards and the routing metadata for stages 3-4.
    """
    if send_counts is None or send_offsets is None:
      raise ValueError(
          f"{type(self).__name__}.scatter_ids requires `send_counts` and"
          " `send_offsets` from `partition_and_sort_ids`."
      )
    if not sharded_axis or jax.lax.axis_size(sharded_axis) == 1:
      flat_unique_ids = jnp.reshape(send_ids, (-1,))
      recv_offsets = _exclusive_cumsum(
          sharding.round_up(send_counts, ROW_ALIGN)
      )
      routing_info = base.RaggedA2ARoutingInfo(
          recv_offsets=recv_offsets,
          recv_counts=send_counts,
          send_counts=send_counts,
          send_offsets=send_offsets,
          received_ids=flat_unique_ids,
          num_local_elements=flat_unique_ids.shape[0],
      )
      return flat_unique_ids, routing_info

    num_shards = send_counts.shape[0]
    # NOTE: Unlike the XLA reference, which exchanges each scalar per-peer
    # metadata vector via a dense `all-to-all(s32[num_shards, 8, 128])` followed
    # by `bitcast` and `gather(flat_a2a, iota * 1024)`, we use
    # `all_to_all_metadata_sc` (`ragged-all-to-all` of shape
    # `s32[num_shards, METADATA_WIDTH]` + `slice` + `reshape`):
    #   1. The SparseCore fusion pass fuses a single-use `iota * 1024` index
    #      producer into a static `gather`, which the fusion emitter cannot
    #      lower when the operand and output shapes differ.
    #   2. When `num_shards % 8 != 0`, a static `gather` reads all 8 physical
    #      lanes using unmasked `iota(4) * 1024` indices (`4096..7168`), reading
    #      out-of-bounds memory into padding lanes `4..7` of `recv_counts` and
    #      causing Stage 3's `SparseGather` to hang on corrupted row pointers.
    #      `all_to_all_metadata_sc` into a zero output buffer leaves padding
    #      lanes `4..7` as `0` (`row_size == 0`) and sends one 8-element row
    #      per peer instead of 1024 elements.
    # The output buffer has whole `ROW_ALIGN` granules of rows:
    # `sc_sparse_gather` and `sparse_iota` read the row pointers derived from
    # `recv_counts` in granules. The all-to-all writes rows `0..num_shards-1`;
    # the padding rows stay empty (`row_size == 0`).
    output_buffer1 = jnp.zeros(
        (sharding.round_up(num_shards, ROW_ALIGN), collectives.METADATA_WIDTH),
        dtype=send_counts.dtype,
    )
    recv_counts = collectives.all_to_all_metadata_sc(
        send_counts,
        sharded_axis=sharded_axis,
        output=output_buffer1,
    )
    # Each source's ids start at a `ROW_ALIGN`-aligned offset, as
    # `sc_sparse_gather` expects in stage 3 (`padded_received_unique_row_sizes`
    # and `received_unique_ids_starts`); `recv_counts` stay the raw unique
    # counts.
    recv_offsets = _exclusive_cumsum(sharding.round_up(recv_counts, ROW_ALIGN))

    # Distinct output buffer so XLA does not CSE metadata all-to-alls.
    output_buffer2 = jnp.full(
        (num_shards, collectives.METADATA_WIDTH), 2, dtype=send_offsets.dtype
    )
    to_owner_output_offsets = collectives.all_to_all_metadata_sc(
        recv_offsets[:num_shards],
        sharded_axis=sharded_axis,
        output=output_buffer2,
    )

    # Where each shard writes the vectors it returns in stage 4: the vectors
    # land packed in row order, so row `i` starts at the sum of the previous
    # rows' unique counts (XLA `unique_vectors_starts`, exchanged into
    # `received_offsets2`).
    # Distinct output buffer so XLA does not CSE metadata all-to-alls.
    output_buffer3 = jnp.full(
        (num_shards, collectives.METADATA_WIDTH), 3, dtype=send_offsets.dtype
    )
    to_origin_output_offsets = collectives.all_to_all_metadata_sc(
        _exclusive_cumsum(send_counts),
        sharded_axis=sharded_axis,
        output=output_buffer3,
    )

    # `send_ids` is stage 1's `[rows, max_unique_ids]` ELL table, so shard `i`'s
    # `send_ids` is stage 1's `[rows, max_unique_ids]` ELL table, so shard `i`'s
    # ids start at `send_offsets[i]` once flattened to 1D (`i * max_unique_ids`,
    # or the packed fixed-window row start), followed by `pad_value` up to the
    # row end. Sending whole `ROW_ALIGN` chunks keeps every offset and count a
    # multiple of `ROW_ALIGN`, as `ragged_a2a_ids_sc` requires.
    _, max_unique_ids = send_ids.shape
    # Room for `max_unique_ids` ids from each shard
    # (XLA `kMaxUniqueTokenCount`). Slots not written by the all-to-all stay
    # `pad_value`.
    num_local_elements = num_shards * max_unique_ids
    received_ids = collectives.ragged_a2a_ids_sc(
        jnp.reshape(send_ids, (-1,)),
        jnp.full((num_local_elements,), self.pad_value, dtype=send_ids.dtype),
        send_offsets,
        sharding.round_up(send_counts, ROW_ALIGN),
        to_owner_output_offsets,
        sharding.round_up(recv_counts[:num_shards], ROW_ALIGN),
        sharded_axis=sharded_axis,
    )
    routing_info = base.RaggedA2ARoutingInfo(
        recv_offsets=recv_offsets,
        recv_counts=recv_counts,
        to_owner_output_offsets=to_owner_output_offsets,
        to_origin_output_offsets=to_origin_output_offsets,
        send_counts=send_counts,
        send_offsets=send_offsets,
        received_ids=received_ids,
        num_local_elements=num_local_elements,
    )
    return received_ids, routing_info

  def gather_vectors(
      self,
      table: jax.Array,
      received_ids: jax.Array,
      routing_info: base.RaggedA2ARoutingInfo | None = None,
      combiner: combiner_lib.Combiner | str = combiner_lib.Combiner.SUM,
  ) -> jax.Array:
    """Stage 3: Local SparseCore sparse gather on the shard owner.

    Stage 2 hands back a genuine CSR layout, so the gather is a single
    `SparseGather` over the row pointers (XLA `gathered_vectors`). Its output
    is packed row by row.

    Args:
      table: Local embedding table shard of shape `[rows, dim]`.
      received_ids: Ids received from all sources, laid out in CSR order.
      routing_info: Routing metadata from `scatter_ids`; its receive offsets and
        counts define the CSR row pointers.
      combiner: Unused; kept for interface compatibility.

    Returns:
      The gathered vectors of shape `[received_ids.shape[0], dim]`.
    """
    del combiner
    if routing_info is None:
      raise ValueError(
          f"{type(self).__name__}.gather_vectors requires `routing_info` from"
          " `scatter_ids`."
      )
    recv_offsets = base.require(routing_info, "recv_offsets")
    recv_counts = base.require(routing_info, "recv_counts")
    # Each chunk starts at an aligned offset, so its row pointer (the END of its
    # real data) is that start plus its count (XLA
    # `received_unique_row_pointers`).
    row_ptrs = recv_offsets + recv_counts
    if row_ptrs.shape[0] % ROW_ALIGN:
      # `sc_sparse_gather` reads row pointers in whole `ROW_ALIGN`-word
      # granules. `scatter_ids` pads them when sharded; unsharded, they are
      # the host `row_ptrs`, which must be padded on the host (like V1's
      # `GetRowPointersSizePerBucket`).
      raise ValueError(
          f"row_ptrs must have a multiple of {ROW_ALIGN} entries, got"
          f" {row_ptrs.shape[0]}; pad them on the host with empty rows ending"
          f" at the last row end rounded up to {ROW_ALIGN}."
      )

    def variable_window(received_ids: jax.Array) -> jax.Array:
      # Each row ends at its raw count, so the gather never reads the
      # `pad_value` ids in the `ROW_ALIGN` alignment gaps.
      return primitives.sc_sparse_gather(
          table,
          row_ptrs,
          received_ids,
          max_non_zeroes_per_row=self._max_unique_ids(),
      )

    def fixed_window(received_ids: jax.Array) -> jax.Array:
      # XLA `FixedWindowGatherEmbeddingVectors`: `sc_sparse_gather` packs its
      # output without the alignment gaps, so pack the received ids the same
      # way (XLA `RemovePadValues`) and gather them. Unlike XLA, which
      # scatter-adds into zeros and cuts the result at its dynamic size, the
      # ids overwrite a `pad_value` buffer, whose unused slots the gather skips.
      is_not_pad, dense_rank = _is_not_pad_and_dense_rank(
          row_ptrs, received_ids.shape[0]
      )
      packed_ids = primitives.sc_scatter(
          jnp.full_like(received_ids, self.pad_value),
          jnp.where(is_not_pad, dense_rank, self.pad_value),
          received_ids,
          mode="overwrite",
          indices_are_sorted=True,
          pad_value=self.pad_value,
      )
      return primitives.sc_gather(table, packed_ids, pad_value=self.pad_value)

    num_shards = base.require(routing_info, "send_counts").shape[0]
    return jax.lax.cond(
        _any_greater_than(recv_counts[:num_shards], self._max_unique_ids()),
        fixed_window,
        variable_window,
        received_ids,
    )

  def exchange_vectors(
      self,
      gathered_vectors: jax.Array,
      routing_info: base.RaggedA2ARoutingInfo | None = None,
      sharded_axis: str | tuple[str, ...] = "",
  ) -> jax.Array:
    """Stage 4 (All-to-All): Routes gathered vectors back to origin devices.

    XLA `%sc_forward_pass` after `SparseGather`: `sc_sparse_gather` packs its
    output, so each shard's vectors are sent from their packed start
    (`gathered_vectors_starts`) and land packed in row order on the origin
    device (`unique_vectors`).

    Args:
      gathered_vectors: Stage 3 output, packed row-by-row.
      routing_info: Routing metadata from `scatter_ids`.
      sharded_axis: Sharding mesh axis name(s).

    Returns:
      The returned vectors, packed row-by-row on the origin device.
    """
    if routing_info is None:
      raise ValueError(
          f"{type(self).__name__}.exchange_vectors requires `routing_info`"
          " from `scatter_ids`."
      )
    if routing_info.to_origin_output_offsets is None:
      return gathered_vectors
    send_counts = base.require(routing_info, "send_counts")
    # `sc_sparse_gather` packs the vectors without alignment gaps, so each
    # shard's raw count is sent from its packed start. `recv_counts` spans whole
    # granules (see `scatter_ids`); the all-to-all takes one entry per shard.
    recv_counts = base.require(routing_info, "recv_counts")[
        : send_counts.shape[0]
    ]
    return collectives.ragged_a2a_sc(
        gathered_vectors,
        jnp.zeros(
            (routing_info.num_local_elements, gathered_vectors.shape[-1]),
            dtype=gathered_vectors.dtype,
        ),
        _exclusive_cumsum(recv_counts),
        recv_counts,
        base.require(routing_info, "to_origin_output_offsets"),
        send_counts,
        sharded_axis=sharded_axis,
    )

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

  @override
  def wrap_backward(
      self, backward_fn: Callable[..., Any]
  ) -> Callable[..., Any]:
    """Wraps backward pipeline in a single fused SparseCore computation."""
    return self.wrap_forward(backward_fn)

  def reduce_vectors(
      self,
      returned_vectors: jax.Array,
      inputs: base.PreparedInputs,
      context: base.StrategyContext,
      combiner: combiner_lib.Combiner | str = combiner_lib.Combiner.SUM,
      table_dtype: jax.typing.DTypeLike | None = None,
  ) -> jax.Array:
    """Stage 5: Sorts by sample id, gathers by `rev_idx`, scales and pools."""
    # XLA `%sc_forward_pass` (Stage 5): `sort(sample_ids, global_reverse_index,
    # gains)` -> `gather(unique_vectors)` -> `multiply(gains)` -> sorted
    # `scatter(add)` into the activations. Padding (`pad_value`) sorts last
    # and is skipped in hardware via `gather_config.filter_index` and
    # `scatter_config.filter_index`.
    del table_dtype
    self._check_combiner(combiner)
    assert self.local_batch_size is not None
    _, _, segment_ids, _ = self._unpack_csr(inputs.indices)
    # Sort by sample id so the pooling scatter can use sorted indices: an
    # unsorted scatter is not supported when `init_buf` lives in HBM.
    key_bitwidth = _sort_key_bitwidth(self.local_batch_size - 1, self.pad_value)
    sorted_segment_ids, sorted_rev_idx, sorted_gains = (
        xla_metadata.set_xla_metadata(
            jax.lax.sort(
                (
                    segment_ids,
                    base.require(context, "rev_idx"),
                    base.require(context, "gains"),
                ),
                dimension=0,
                num_keys=1,
            ),
            _xla_sc_key_bitwidth=str(key_bitwidth),
        )
    )
    vectors = primitives.sc_gather(
        returned_vectors, sorted_rev_idx, pad_value=self.pad_value
    )
    return primitives.sc_scatter(
        base.require(inputs, "init_buf"),
        sorted_segment_ids,
        vectors * jax.lax.broadcast_in_dim(sorted_gains, vectors.shape, (0,)),
        indices_are_sorted=True,
        pad_value=self.pad_value,
    )

  def local_gradient_reduction(
      self,
      grad_output: jax.Array,
      inputs: base.PreparedInputs,
      context: base.StrategyContext,
      combiner: combiner_lib.Combiner | str = combiner_lib.Combiner.SUM,
  ) -> jax.Array:
    """Backward Stage 5: Reduces the scaled gradients per distinct id."""
    # The transpose of `reduce_vectors`, following `%sc_local_reduction_comp`
    # in the XLA MegaCore local reduction reference:
    # `sort(global_reverse_index, sample_ids, gains)` -> `gather(gradients,
    # sorted_sample_ids)` -> `multiply(gains)` -> sorted `scatter(add)` by the
    # global reverse index into the compact unique layout the forward pass
    # returns vectors in (`unique_vectors_starts`), i.e. row `i` starts at the
    # sum of the previous rows' unique counts. Padding (`pad_value`) sorts
    # last and is skipped in hardware via `gather_config.filter_index` and
    # `scatter_config.filter_index`.
    self._check_combiner(combiner)
    _, _, segment_ids, gains = self._unpack_csr(inputs.indices)
    num_shards = base.require(context, "send_counts").shape[0]
    # Same capacity as the stage 4 return buffer (`num_local_elements`).
    num_unique_slots = num_shards * self._max_unique_ids()
    # `rev_idx` points into the `num_unique_slots` compact unique layout, or is
    # `pad_value` at padding.
    key_bitwidth = _sort_key_bitwidth(num_unique_slots - 1, self.pad_value)
    sorted_rev_idx, sorted_segment_ids, sorted_gains = (
        xla_metadata.set_xla_metadata(
            jax.lax.sort(
                (base.require(context, "rev_idx"), segment_ids, gains),
                dimension=0,
                num_keys=1,
            ),
            _xla_sc_key_bitwidth=str(key_bitwidth),
        )
    )
    grad_rows = primitives.sc_gather(
        grad_output, sorted_segment_ids, pad_value=self.pad_value
    )
    return primitives.sc_scatter(
        jnp.zeros(
            (num_unique_slots, grad_output.shape[-1]), dtype=grad_output.dtype
        ),
        sorted_rev_idx,
        grad_rows
        * jax.lax.broadcast_in_dim(sorted_gains, grad_rows.shape, (0,)),
        mode="add",
        indices_are_sorted=True,
        pad_value=self.pad_value,
    )

  def _send_and_sort_gradients(
      self,
      grad_vectors: jax.Array,
      routing_info: base.RaggedA2ARoutingInfo,
      sharded_axis: str | tuple[str, ...],
  ) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Sends the locally reduced gradients to the owners and sorts the ids.

    A ragged all-to-all writes each device's gradients at the same
    `ROW_ALIGN`-aligned offset as its ids in `received_ids`, so slot `k` of
    `received_ids` owns gradient row `k`. The owner then sorts its received ids
    together with their slot indices.

    Args:
      grad_vectors: `local_gradient_reduction` output, compact unique layout.
      routing_info: Routing metadata from `scatter_ids`.
      sharded_axis: Sharding mesh axis name(s).

    Returns:
      The `[n, dim]` gradients received from all devices (zero where nothing
      was received), the `[n]` received ids sorted ascending (padding last),
      and their `[n]` sorted gradient row (slot) indices.
    """
    received_ids = base.require(routing_info, "received_ids")
    num_received = received_ids.shape[0]
    send_counts = base.require(routing_info, "send_counts")
    num_shards = send_counts.shape[0]
    recv_offsets = base.require(routing_info, "recv_offsets")
    recv_counts = base.require(routing_info, "recv_counts")
    embedding_dim = grad_vectors.shape[-1]
    received_gradients = collectives.ragged_a2a_sc(
        grad_vectors,
        jnp.zeros((num_received, embedding_dim), dtype=grad_vectors.dtype),
        _exclusive_cumsum(send_counts),
        send_counts,
        base.require(routing_info, "to_owner_output_offsets"),
        recv_counts[:num_shards],
        sharded_axis=sharded_axis,
    )

    def variable_window(row_ptrs: jax.Array) -> jax.Array:
      (sparse_iota,) = primitives.sparse_iota(
          row_ptrs,
          max_non_zeroes=num_received,
          max_non_zeroes_per_row=self._max_unique_ids(),
          pad_value=self.pad_value,
          max_pad_per_row=ROW_ALIGN,
      )
      # `jax.lax.cond` requires both branches to vary over the same manual mesh
      # axes, which `sparse_iota` outputs are not marked with.
      return _vary_like(sparse_iota, row_ptrs)

    def fixed_window(row_ptrs: jax.Array) -> jax.Array:
      # XLA `FixedWindowSparseIota`: the rank of each slot among the slots that
      # are not alignment padding, `pad_value` at the padding.
      is_not_pad, dense_rank = _is_not_pad_and_dense_rank(
          row_ptrs, num_received
      )
      return _vary_like(
          jnp.where(is_not_pad, dense_rank, self.pad_value), row_ptrs
      )

    # Row pointers at the `ROW_ALIGN`-aligned row ends leave no alignment gaps,
    # so each slot's `sparse_iota` index is the slot itself, i.e. its gradient
    # row. Alignment gaps and unused slots hold `pad_value` ids and zero
    # gradients, and are masked out.
    row_ptrs = recv_offsets + sharding.round_up(recv_counts, ROW_ALIGN)
    sparse_iota = jax.lax.cond(
        _any_greater_than(recv_counts[:num_shards], self._max_unique_ids()),
        fixed_window,
        variable_window,
        row_ptrs,
    )
    iota = jnp.where(
        received_ids != self.pad_value, sparse_iota, self.pad_value
    )
    sorted_ids, sorted_iota = xla_metadata.set_xla_metadata(
        jax.lax.sort((received_ids, iota), dimension=0, num_keys=1),
        _xla_sc_key_bitwidth="32",
    )
    return received_gradients, sorted_ids, sorted_iota

  def exchange_gradient_vectors(
      self,
      grad_vectors: jax.Array,
      routing_info: base.RaggedA2ARoutingInfo | None = None,
      sharded_axis: str | tuple[str, ...] = "",
  ) -> tuple[jax.Array, jax.Array]:
    """Backward Stage 4: Routes gradients to shard owners and reduces them.

    The transpose of stage 4: `local_gradient_reduction` packs the reduced
    gradients in the compact unique layout, so row `i` is sent from the sum of
    the previous rows' unique counts and lands on the shard owner at the same
    `ROW_ALIGN`-aligned offset as its ids. The owner then reduces the gradients
    of ids received from several devices: sort the ids with their slot indices,
    deduplicate them and scatter-add their gradients, so each id reaches the
    optimizer once.

    Args:
      grad_vectors: `local_gradient_reduction` output, compact unique layout.
      routing_info: Routing metadata from `scatter_ids`.
      sharded_axis: Sharding mesh axis name(s).

    Returns:
      The reduced gradients, one row per distinct id received, and the
      distinct ids (local table rows) sorted ascending, `pad_value` after them.
    """
    if routing_info is None:
      return grad_vectors, jnp.arange(grad_vectors.shape[0])

    if routing_info.to_owner_output_offsets is None:
      # Single shard: no exchange happened, so the gradients already sit on
      # their owner and are indexed by the deduplicated IDs.
      received_ids = routing_info.received_ids
      if received_ids is None:
        return grad_vectors, jnp.arange(grad_vectors.shape[0])
      return grad_vectors, received_ids

    received_gradients, sorted_ids, sorted_iota = self._send_and_sort_gradients(
        grad_vectors, routing_info, sharded_axis
    )
    return self._dedup_and_accumulate(
        received_gradients, sorted_ids, sorted_iota
    )

  def _dedup_and_accumulate(
      self,
      received_gradients: jax.Array,
      sorted_ids: jax.Array,
      sorted_iota: jax.Array,
  ) -> tuple[jax.Array, jax.Array]:
    """Reduces the owner's received gradients to one row per distinct id.

    Args:
      received_gradients: `[n, dim]` gradients received by the owner, one row
        per `received_ids` slot.
      sorted_ids: `[n]` received ids sorted ascending, `pad_value` padding.
      sorted_iota: `[n]` gradient row index for each entry in `sorted_ids`,
        `pad_value` at padding.

    Returns:
      The accumulated gradients, one row per distinct id, and the distinct ids
      sorted ascending, `pad_value` after them.
    """
    num_received = sorted_ids.shape[0]
    # Exclusive cumsum of the unique-id mask: the position of each id in the
    # deduplicated output.
    uniques_mask_pred = _uniques_mask_pred(sorted_ids, self.pad_value)
    cumsum_exclusive = jnp.cumsum(uniques_mask_pred.astype(jnp.int32)) - 1
    is_sorted_id = sorted_ids != self.pad_value
    # Deduplicate ids. Only the first occurrence of each id writes; duplicates
    # and padding are filtered out.
    unique_ids = primitives.sc_scatter(
        jnp.full((num_received,), self.pad_value, dtype=sorted_ids.dtype),
        jnp.where(
            uniques_mask_pred & is_sorted_id, cumsum_exclusive, self.pad_value
        ),
        sorted_ids,
        mode="overwrite",
        indices_are_sorted=True,
        pad_value=self.pad_value,
    )
    # Scatter indices for the gradient reduction. Padding is filtered out.
    cumsum_ids = jnp.where(is_sorted_id, cumsum_exclusive, self.pad_value)
    # Gather each gradient by its compact index, then accumulate the gradients
    # of duplicate ids into their id's slot.
    sorted_gradients = primitives.sc_gather(
        received_gradients, sorted_iota, pad_value=self.pad_value
    )
    accumulated_gradients = primitives.sc_scatter(
        jnp.zeros_like(sorted_gradients),
        cumsum_ids,
        sorted_gradients,
        mode="add",
        indices_are_sorted=True,
        pad_value=self.pad_value,
    )
    return accumulated_gradients, unique_ids

  @override
  def fused_scatter_and_optimizer_update(
      self,
      table: jax.Array,
      opt_state: Any,
      scatter_indices: jax.Array,
      grad_vectors: jax.Array,
      optimizer: optimizer_base.FusedOptimizer,
  ) -> tuple[jax.Array, Any]:
    """Backward Stage 3: Optimizer update of the rows in `scatter_indices`.

    `scatter_indices` are the deduplicated ids from `exchange_gradient_vectors`,
    padded with `pad_value`, which the optimizer's SparseCore gathers and
    scatters skip.

    Args:
      table: This device's table shard.
      opt_state: Optimizer state for `table`.
      scatter_indices: Local table rows to update, `pad_value` at padding.
      grad_vectors: Their accumulated gradients.
      optimizer: The optimizer applying the update.

    Returns:
      The updated table and optimizer state.
    """
    return optimizer.apply_sparse_update(
        table,
        opt_state,
        scatter_indices,
        grad_vectors,
        pad_value=self.pad_value,
    )
