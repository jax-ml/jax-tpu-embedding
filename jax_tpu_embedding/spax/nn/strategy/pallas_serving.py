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
"""SPAX serving embedding lookup strategy backed by the fused Pallas kernel."""

from typing import cast, override

import jax
import jax.numpy as jnp
from jax_tpu_embedding.spax import kernels
from jax_tpu_embedding.spax.nn import combiner as combiner_lib
from jax_tpu_embedding.spax.nn import sharding
from jax_tpu_embedding.spax.nn.strategy import base
from jax_tpu_embedding.spax.nn.strategy import serving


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


def _pack_prepared(
    gather_ids: jax.Array,
    gains: jax.Array | None,
    row_splits: jax.Array | None,
) -> base.RawInputs:
  """Packs normalized serving inputs while trimming trailing `None` slots."""
  if row_splits is not None:
    return cast(base.RawInputs, (gather_ids, None, gains, None, row_splits))
  if gains is not None:
    return cast(base.RawInputs, (gather_ids, None, gains))
  return gather_ids


class PallasServingLookupStrategy(serving.ServingLookupStrategy):
  """Forward-only serving strategy using the fused SparseCore Pallas kernel.

  Executes univalent and CSR (``row_splits`` or ``row_lengths``) lookups via
  ``kernels.sc_pallas_lookup`` inside the shared ``tpu_embedding`` SparseCore
  region managed by ``nn.lookup`` / ``nn.lookup_serving``, avoiding HBM
  materialization of CSR-to-COO index maps, unpooled gathers, and combiner
  count scatters.

  Because it inherits from ``ServingLookupStrategy`` and implements the
  standard 5-stage pipeline, it can be passed directly as ``strategy=`` to
  ``nn.lookup()`` or ``nn.lookup_serving()`` and mixed per table with
  ``ServingLookupStrategy`` inside a single multi-table PyTree lookup. Tables
  use 1-D SparseCore HBM tiling (``use_tc_tiling_on_sc=False``), matching
  ``tpu_embedding`` layout rules and enabling hardware sentinel filtering for
  padded and out-of-range IDs.

  When passed via ``nn.lookup_serving(..., strategy=...)``, configure per-table
  options (``batch_size``, ``is_univalent``, ``pad_value``, ``oob_policy``,
  ``vocab_size``) on the ``PallasServingLookupStrategy`` instance. Arbitrary
  COO ``scatter_ids``, sharded tables (``num_shards > 1``), and backward passes
  are not supported.

  Attributes:
    batch_size: Expected output row count validated against the inferred
      univalent or CSR batch size, or ``None`` to infer without validation.
    is_univalent: Whether the lookup is univalent (1-D gather without pooling).
    pad_value: Sentinel ID marking padded entries in ``gather_ids``, or
      ``None`` when inputs contain no padding sentinel.
    pad_mode: Padding mode, always ``PadMode.HARDWARE`` so 1-D SparseCore
      DMA skips padded entries in hardware.
    oob_policy: Out-of-vocabulary bounds policy (``"unchecked"``, ``"zero"``, or
      ``"clamp"``).
    vocab_size: Expected table vocabulary size checked against
      ``table.shape[0]``, or ``None`` to infer from the table without
      validation.
  """

  def __init__(
      self,
      batch_size: int | None = None,
      is_univalent: bool = False,
      pad_value: int | None = None,
      oob_policy: serving.OobPolicy | str = serving.OobPolicy.UNCHECKED,
      vocab_size: int | None = None,
  ):
    """Initializes the instance.

    Args:
      batch_size: Expected output row count validated against the inferred
        univalent or CSR batch size. If ``None``, the batch size is inferred
        from the lookup inputs without validation.
      is_univalent: Whether the lookup is univalent (1-D gather without
        pooling).
      pad_value: Sentinel ID marking padded entries in ``gather_ids``. If
        ``None``, no entries are treated as padding.
      oob_policy: Out-of-vocabulary bounds policy (``"unchecked"``, ``"zero"``,
        or ``"clamp"``).
      vocab_size: Expected table vocabulary size checked against
        ``table.shape[0]``. If ``None``, the vocabulary size is taken from the
        table without validation.

    Raises:
      ValueError: If ``batch_size``, ``pad_value``, ``oob_policy``, or
        ``vocab_size`` has an invalid value.
      TypeError: If ``is_univalent`` is not a ``bool``.
    """
    if batch_size is not None and (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or batch_size < 0
    ):
      raise ValueError(
          f"batch_size must be a non-negative int, got {batch_size!r}."
      )
    if not isinstance(is_univalent, bool):
      raise TypeError(
          f"is_univalent must be a bool, got {type(is_univalent).__name__}."
      )
    if pad_value is not None and (
        isinstance(pad_value, bool) or not isinstance(pad_value, int)
    ):
      raise ValueError(f"pad_value must be an int or None, got {pad_value!r}.")
    if vocab_size is not None and (
        isinstance(vocab_size, bool)
        or not isinstance(vocab_size, int)
        or vocab_size <= 0
    ):
      raise ValueError(
          f"vocab_size must be a positive int, got {vocab_size!r}."
      )
    self.batch_size = batch_size
    self.is_univalent = is_univalent
    self.pad_value = pad_value
    self.pad_mode = serving.PadMode.HARDWARE
    self.oob_policy = serving.OobPolicy(oob_policy)
    self.vocab_size = vocab_size

  @override
  def prepare_forward(
      self,
      inputs: base.RawInputs | base.PreparedInputs,
      *,
      embedding_dim: int | None = None,
      dtype: jax.typing.DTypeLike | None = None,
  ) -> base.PreparedInputs:
    """Validates serving inputs and normalizes `row_lengths` to `row_splits`."""
    del embedding_dim, dtype
    if isinstance(inputs, base.PreparedInputs):
      return inputs
    gather_ids, scatter_ids, gains, row_lengths, row_splits = _unpack(inputs)
    if scatter_ids is not None:
      raise ValueError(
          "PallasServingLookupStrategy does not support scatter_ids; pass"
          " row_splits or row_lengths instead."
      )
    if row_lengths is not None and row_splits is not None:
      raise ValueError("row_lengths and row_splits are mutually exclusive.")
    if self.is_univalent and (
        row_lengths is not None or row_splits is not None
    ):
      raise ValueError(
          "is_univalent=True cannot be combined with row_splits or row_lengths."
      )
    if row_lengths is not None:
      if row_lengths.ndim != 1:
        raise ValueError("row_lengths must be 1-D.")
      row_splits = jnp.pad(jnp.cumsum(row_lengths, dtype=jnp.int32), (1, 0))
    if self.batch_size is not None:
      inferred_rows = (
          gather_ids.shape[0] if row_splits is None else row_splits.shape[0] - 1
      )
      if self.batch_size != inferred_rows:
        raise ValueError(
            f"batch_size ({self.batch_size}) must match inferred output rows"
            f" ({inferred_rows}) for PallasServingLookupStrategy."
        )
    # The fused Pallas kernel allocates its tile accumulator in on-chip
    # scratchpad memory, so no HBM `init_buf` is needed.
    return base.PreparedInputs(
        indices=_pack_prepared(gather_ids, gains, row_splits),
        init_buf=None,
    )

  @override
  def partition_and_sort_ids(
      self,
      inputs: base.PreparedInputs,
      vocab_size: int | None = None,
      num_shards: int | None = None,
      mode: sharding.ShardingMode | str = sharding.ShardingMode.MOD,
  ) -> tuple[jax.Array, None, None, base.StrategyContext]:
    """Stage 1: Validates local execution and forwards normalized inputs."""
    del mode
    if num_shards is not None and num_shards > 1:
      raise ValueError(
          "PallasServingLookupStrategy does not support sharded tables (got"
          f" num_shards={num_shards})."
      )
    if (
        self.vocab_size is not None
        and vocab_size is not None
        and self.vocab_size != vocab_size
    ):
      raise ValueError(
          f"PallasServingLookupStrategy vocab_size ({self.vocab_size}) must"
          f" match table.shape[0] ({vocab_size})."
      )
    gather_ids, _, gains, _, _ = _unpack(inputs.indices)
    return gather_ids, None, None, base.StrategyContext(gains=gains)

  @override
  def gather_vectors(
      self,
      table: jax.Array,
      received_ids: jax.Array,
      routing_info: base.RaggedA2ARoutingInfo | None = None,
      combiner: combiner_lib.Combiner | str = combiner_lib.Combiner.SUM,
  ) -> jax.Array:
    """Stage 3: Defers table gather to the fused kernel in `reduce_vectors`."""
    # Pass the table through unchanged so `reduce_vectors` runs the fused
    # gather-pool-normalize kernel without materializing an unpooled HBM buffer.
    del received_ids, routing_info, combiner
    return table

  @override
  def reduce_vectors(
      self,
      returned_vectors: jax.Array,
      inputs: base.PreparedInputs,
      context: base.StrategyContext,
      combiner: combiner_lib.Combiner | str = combiner_lib.Combiner.SUM,
      table_dtype: jax.typing.DTypeLike | None = None,
  ) -> jax.Array:
    """Stage 5: Executes fused SparseCore Pallas gather, pooling, and norm."""
    del context, table_dtype
    combiner_enum = combiner_lib.Combiner(combiner)
    gather_ids, scatter_ids, gains, row_lengths, row_splits = _unpack(
        inputs.indices
    )
    if scatter_ids is not None:
      raise ValueError(
          "PallasServingLookupStrategy does not support scatter_ids; pass"
          " row_splits or row_lengths instead."
      )
    if row_lengths is not None:
      if row_splits is not None:
        raise ValueError("row_lengths and row_splits are mutually exclusive.")
      row_splits = jnp.pad(jnp.cumsum(row_lengths, dtype=jnp.int32), (1, 0))
    if (
        self.vocab_size is not None
        and self.vocab_size != returned_vectors.shape[0]
    ):
      raise ValueError(
          f"PallasServingLookupStrategy vocab_size ({self.vocab_size}) must"
          f" match table.shape[0] ({returned_vectors.shape[0]})."
      )
    (activations,) = kernels.sc_pallas_lookup(
        (returned_vectors,),
        (gather_ids,),
        (row_splits,),
        gains=(gains,),
        combiners=(combiner_enum.value,),
        pad_values=(self.pad_value,),
        oob_policies=(self.oob_policy.value,),
        use_tc_tiling_on_sc=False,
    )
    return activations
