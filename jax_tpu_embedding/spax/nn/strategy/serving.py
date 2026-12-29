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

from collections.abc import Callable, Sequence
import enum
from typing import Any, Self, override

import jax
from jax.experimental import xla_metadata
import jax.numpy as jnp
from jax_tpu_embedding.spax import primitives
from jax_tpu_embedding.spax.nn import combiner as combiner_lib
from jax_tpu_embedding.spax.nn import sc_region
from jax_tpu_embedding.spax.nn.strategy import base

# SparseCore vector lane count for 2-D sublane-wide accumulation scatters.
_SUBLANE_WIDTH = 8


class PadMode(enum.StrEnum):
  """How padded IDs (``gather_ids == pad_value``) are excluded from pooling."""

  #: Rewrites padded IDs to row 0 with zero gain inside the fused SparseCore
  #: region; portable across every backend.
  MASK = "mask"
  #: Passes IDs through untouched and attaches ``pad_value`` to ``sc_gather``
  #: and ``sc_scatter`` for backend-dependent hardware filtering.
  HARDWARE = "hardware"


class OobPolicy(enum.StrEnum):
  """How out-of-vocabulary gather IDs are handled (requires ``vocab_size``)."""

  #: Assumes all non-padded ``gather_ids`` are in bounds.
  UNCHECKED = "unchecked"
  #: Treats out-of-range IDs as zero-weight padding.
  ZERO = "zero"
  #: Clamps out-of-range IDs into ``[0, vocab_size)``.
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
  # `[0, num_ids)`.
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
  # `[0, num_ids)`.
  row_boundaries = primitives.sc_scatter(
      jnp.zeros((num_ids,), dtype=jnp.int32),
      row_splits,
      jnp.array([0] + [1] * (batch_size - 1) + [0], dtype=jnp.int32),
      mode="add",
      indices_are_sorted=True,
  )
  return jnp.cumsum(row_boundaries)


class ServingLookupStrategy(base.LookupStrategy):
  """Forward-only serving strategy using fused SparseCore gather-scatter.

  Targets local or replicated inference tables (no all-to-all communication;
  backward methods raise ``NotImplementedError``). Supports univalent 1-D
  gathers and pooled multivalent lookups using sample-major COO ``scatter_ids``
  or CSR ``row_lengths``/``row_splits``. Pooled outputs accumulate in
  ``float32``; tail-only ``pad_value`` entries are excluded from pooling and
  ``MEAN``/``SQRTN`` divisors.

  Attributes:
    batch_size: Output row count for COO ``(gather_ids, scatter_ids)`` inputs.
    is_univalent: Whether to run a pure 1-D gather without pooling.
    pad_value: Optional sentinel ID for tail-only padding in ``gather_ids``.
    pad_mode: ``PadMode`` used when ``pad_value`` is set (default ``MASK``).
    oob_policy: ``OobPolicy`` for non-padded ``gather_ids`` (default
      ``UNCHECKED``).
    vocab_size: Table row count; required when ``oob_policy != UNCHECKED``.
  """

  is_univalent: bool = False

  @override
  def wrap_forward[**P, R](self, forward_fn: Callable[P, R]) -> Callable[P, R]:
    """Wraps forward pipeline in a single fused SparseCore computation."""
    if sc_region.in_sc_region():
      return forward_fn
    return xla_metadata.xla_metadata_call(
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

  @classmethod
  @override
  def partition_and_sort_ids(
      cls, batch: Sequence[base.PartitionInput[Self]]
  ) -> Sequence[tuple[jax.Array, None, None, base.StrategyContext]]:
    """Stage 1: Prepares local gather IDs and pooling metadata per table."""
    return [cls._partition_one(item.strategy, item) for item in batch]

  def _partition_one(
      self, item: base.PartitionInput[Self]
  ) -> tuple[jax.Array, None, None, base.StrategyContext]:
    inputs = item.inputs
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

  @classmethod
  @override
  def scatter_ids(
      cls, batch: Sequence[base.ScatterInput[Self]]
  ) -> Sequence[tuple[jax.Array, None]]:
    """Stage 2: Local pass-through routing for serving."""
    return [(item.send_ids, None) for item in batch]

  @classmethod
  @override
  def gather_vectors(
      cls, batch: Sequence[base.GatherInput[Self]]
  ) -> Sequence[jax.Array]:
    """Stage 3: Gathers vectors on SparseCore."""
    return [
        primitives.sc_gather(
            item.table,
            item.received_ids,
            pad_value=cls._hardware_pad_value(item.strategy),
        )
        for item in batch
    ]

  @classmethod
  @override
  def exchange_vectors(
      cls, batch: Sequence[base.ExchangeInput[Self]]
  ) -> Sequence[jax.Array]:
    """Stage 4: Local pass-through for serving."""
    return [item.vectors for item in batch]

  @classmethod
  @override
  def reduce_vectors(
      cls, batch: Sequence[base.ReduceInput[Self]]
  ) -> Sequence[jax.Array]:
    """Stage 5: Computes each table's activations using its own combiner."""
    return [cls._reduce_one(item.strategy, item) for item in batch]

  def _reduce_one(self, item: base.ReduceInput[Self]) -> jax.Array:
    returned_vectors = item.returned_vectors
    inputs = item.inputs
    context = item.context
    combiner_enum = combiner_lib.Combiner(item.combiner)

    scatter_ids = context.scatter_ids
    if scatter_ids is None:
      if context.gains is not None:
        acc_dtype = jnp.result_type(returned_vectors.dtype, jnp.float32)
        gains = context.gains.astype(acc_dtype)
        # Integer (e.g. quantized) tables keep the floating-point product when
        # the caller passes gains, so gains can dequantize the gathered rows.
        # Masks synthesized from `pad_value`/`oob_policy` keep the table dtype.
        _, _, caller_gains, _, _ = _unpack(inputs.indices)
        out_dtype = returned_vectors.dtype
        if caller_gains is not None and not jnp.issubdtype(
            out_dtype, jnp.floating
        ):
          out_dtype = acc_dtype
        returned_vectors = (
            returned_vectors.astype(acc_dtype) * gains[:, None]
        ).astype(out_dtype)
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
        pad_value=self._hardware_pad_value(),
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
      # Accumulate row counts with a 2-D sublane-wide scatter so the reduction
      # distributes across all SparseCores in MegaCore mode.
      weights_2d = jnp.broadcast_to(
          weights[:, None], (scatter_ids.shape[0], _SUBLANE_WIDTH)
      )
      counts_2d = primitives.sc_scatter(
          jnp.zeros((init_buf.shape[0], _SUBLANE_WIDTH), dtype=jnp.float32),
          scatter_ids,
          weights_2d,
          mode="add",
          indices_are_sorted=True,
          pad_value=self._hardware_pad_value(),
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
      opt_state: object = None,
  ) -> base.PreparedInputs:
    """Backward input preparation: Not supported in serving strategy."""
    del inputs, grad_output, opt_state
    raise NotImplementedError(
        "ServingLookupStrategy does not support backward pass."
    )

  @classmethod
  @override
  def local_gradient_reduction(
      cls, batch: Sequence[base.GradientInput[Self]]
  ) -> Sequence[jax.Array]:
    """Backward Stage 5: Not supported in serving strategy."""
    del batch
    raise NotImplementedError(
        "ServingLookupStrategy does not support backward pass."
    )

  @classmethod
  @override
  def exchange_gradient_vectors(
      cls, batch: Sequence[base.ExchangeInput[Self]]
  ) -> Sequence[tuple[jax.Array, jax.Array]]:
    """Backward Stage 4: Not supported in serving strategy."""
    del batch
    raise NotImplementedError(
        "ServingLookupStrategy does not support backward pass."
    )

  @classmethod
  @override
  def fused_scatter_and_optimizer_update(
      cls, batch: Sequence[base.UpdateInput[Self]]
  ) -> Sequence[tuple[jax.Array, Any]]:
    """Backward Stage 3: Not supported in serving strategy."""
    del batch
    raise NotImplementedError(
        "ServingLookupStrategy does not support backward pass."
    )
