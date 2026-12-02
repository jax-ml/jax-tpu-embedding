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
"""Fused SparseCore Pallas lookup primitive for univalent and CSR inputs.

Architecture Overview
---------------------
`sc_pallas_lookup` fuses one or more univalent (1-D gather) and multivalent CSR
(`row_splits`) embedding lookups across `float32` and `bfloat16` tables into a
single SparseCore Pallas kernel (`OFFLOAD_KERNEL` on `DEVICE_TYPE_SPARSECORE`):

1. **Memory Hierarchy (`pltpu.VMEM` == per-tile `TileSPMEM`)**:
   Under `plsc.VectorSubcoreMesh` (`CoreType.SC_VECTOR_SUBCORE`), Pallas maps
   `pltpu.VMEM` scratch allocations to `TPUMemorySpace.SC_VECTOR_VMEM`, which
   lowers in Mosaic to SparseCore per-tile scratchpad memory (`TileSPMEM`,
   memory color 15) rather than TensorCore VMEM or core-shared `SPMEM`. Placing
   per-subcore scratch buffers (`out_vmem_ref`, `gather_vmem_ref`, `gains_vmem`,
   `counts_vmem`, and index vectors) in private `TileSPMEM` avoids cross-subcore
   `SPMEM` bank contention and satisfies `plsc.addupdate_scatter`'s destination
   memory-space requirement.

2. **Output-Stationary Tiling & HBM DMA Elimination**:
   Work is partitioned across all SparseCore vector subcores in blocks of
   `num_lanes` (8 on TPU v5p/v6e) output rows (`_row_block`). For each table and
   8-row block, the owning subcore zeroes its private `out_vmem_ref` tile in
   `TileSPMEM`, streams 8-ID chunks across `[starts[0], ends[7])`, accumulates
   weighted `float32` embeddings in-register / in-`TileSPMEM` via
   `plsc.addupdate_scatter`, normalizes `"mean"` / `"sqrtn"` combiners in-place
   inside `TileSPMEM`, and issues a single contiguous HBM writeback DMA to
   `out_hbm_ref`. Unlike HLO `tpu_embedding` lowering, no intermediate HBM
   buffers are materialized for CSR-to-COO expansion (`sc_scatter` + `cumsum`),
   unpooled `[num_ids, dim]` gathers, `gains` scaling, or combiner row counts.

3. **Hardware Lane Filtering & Async DMA Overlap**:
   Indirect index gathers (`index_ref`), `gains` gathers (`gain_ref`), and
   SparseCore-tiled table gathers (`table_ref` when `use_tc_tiling_on_sc=False`)
   use `plsc.Indices(..., ignored_value=-1)`, allowing the SparseCore DMA engine
   to skip padded (`pad_value`), out-of-range (`oob_policy="zero"`), and tail
   lane reads in hardware without dummy HBM traffic. When `gains` are present, a
   dedicated semaphore (`gain_dma_sem`) overlaps the 1-D `gains` HBM gather
   concurrently with the 2-D `table` HBM gather (`dma_sem`).

4. **`bfloat16` Packing Modes**:
   * `use_tc_tiling_on_sc=False` (SparseCore `T(16)` layout, `dim % 16 == 0`):
     Each 32-bit vector lane transfers two packed `bfloat16` values (16 columns
     per 8-lane step). Univalent lookups keep `bfloat16` in `TileSPMEM`; CSR
     lookups upcast gathered chunks to `float32` in `TileSPMEM` and scatter in
     two 8-lane halves (`cols_lo`, `cols_hi`).
   * `use_tc_tiling_on_sc=True` (TensorCore `T(8,128)(2,1)` layout,
     `dim % 128 == 0`, `vocab_size % 2 == 0`): Because 2-D TC-tiled `bfloat16`
     packs even/odd row pairs `(2*k, 2*k+1)` into 32-bit words, the kernel
     bitcasts `table_ref` to `uint32[vocab // 2, dim]`, gathers row pairs at
     `safe_gids >> 1` (clamping invalid lanes to row 0 because 2-D TC indirect
     DMA lacks hardware `offset_filter`), and selects the even or odd 16-bit
     half via `row_parity = safe_gids & 1`.
"""

from collections.abc import Iterator, Sequence
import contextlib
import functools
from typing import Any

import jax
from jax import core
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc
import jax.extend as jex
from jax.interpreters import mlir
from jax.interpreters import xla
import jax.numpy as jnp

_SUPPORTED_COMBINERS = ("sum", "mean", "sqrtn")
_SUPPORTED_OOB_POLICIES = ("unchecked", "zero", "clamp")
_SUPPORTED_TABLE_DTYPES = (jnp.float32, jnp.bfloat16)
_DEFAULT_TPU_DEVICE_KIND = "TPU v6 lite"
_MIN_SC_NUM_LANES = 8
_TC_MINOR_TILE = 128

sc_pallas_lookup_p = jex.core.Primitive("sc_pallas_lookup")
sc_pallas_lookup_p.multiple_results = True


def _output_dtype(table_dtype: Any, is_univalent: bool) -> Any:
  """Returns the output activation dtype matching `nn.lookup_serving`."""
  return (
      table_dtype if is_univalent else jnp.result_type(table_dtype, jnp.float32)
  )


@contextlib.contextmanager
def _maybe_tpu_mesh_context() -> Iterator[None]:
  """Enters an abstract TPU mesh when lowering without an active TPU device."""
  abstract_device = jax.sharding.get_abstract_mesh().abstract_device
  has_tpu_device = (
      abstract_device is not None and abstract_device.platform == "tpu"
  ) or any(dev.platform == "tpu" for dev in jax.devices())
  if has_tpu_device:
    yield
    return
  fallback_device = jax.sharding.AbstractDevice(
      _DEFAULT_TPU_DEVICE_KIND, 1, "tpu"
  )
  with jax.sharding.use_abstract_mesh(
      jax.sharding.AbstractMesh((), (), abstract_device=fallback_device)
  ):
    yield


def _unflatten_args(
    flat_args: Sequence[jax.Array],
    num_tables: int,
    has_splits: tuple[bool, ...],
    has_gains: tuple[bool, ...],
) -> tuple[
    tuple[jax.Array, ...],
    tuple[jax.Array, ...],
    tuple[jax.Array | None, ...],
    tuple[jax.Array | None, ...],
]:
  """Unpacks flattened primitive operands into tables, indices, splits, gains."""
  tail_iter = iter(flat_args[2 * num_tables :])
  splits = tuple(
      next(tail_iter) if has_split else None for has_split in has_splits
  )
  gains = tuple(next(tail_iter) if has_gain else None for has_gain in has_gains)
  return (
      tuple(flat_args[:num_tables]),
      tuple(flat_args[num_tables : 2 * num_tables]),
      splits,
      gains,
  )


def _combiner_scales_from_counts(counts: jax.Array, combiner: str) -> jax.Array:
  """Computes per-row normalization factors from valid element counts."""
  has_elements = counts > 0.0
  safe_counts = jnp.where(has_elements, counts, 1.0)
  denom = jnp.sqrt(safe_counts) if combiner == "sqrtn" else safe_counts
  return jnp.where(has_elements, 1.0 / denom, 0.0)


def _combiner_scales(
    starts: jax.Array, ends: jax.Array, combiner: str
) -> jax.Array:
  """Computes per-row normalization factors for `mean` and `sqrtn` combiners."""
  counts = jnp.maximum(0, ends - starts).astype(jnp.float32)
  return _combiner_scales_from_counts(counts, combiner)


def sc_pallas_lookup(
    tables: Sequence[jax.Array],
    indices: Sequence[jax.Array],
    row_splits: Sequence[jax.Array | None] = (),
    *,
    gains: Sequence[jax.Array | None] = (),
    combiners: Sequence[str] = (),
    pad_values: Sequence[int | None] = (),
    oob_policies: Sequence[str] = (),
    use_tc_tiling_on_sc: bool = False,
) -> tuple[jax.Array, ...]:
  """Executes fused univalent and CSR ragged table lookups on SparseCore.

  Args:
    tables: Non-empty sequence of 2-D `float32` or `bfloat16` tables `[vocab,
      dim]`.
    indices: Sequence of 1-D integer gather index arrays matching `tables`.
    row_splits: Optional sequence matching `tables` of `None` (univalent) or 1-D
      CSR row boundary arrays `[batch_size + 1]`.
    gains: Optional sequence matching `tables` of `None` or 1-D per-index weight
      arrays matching `indices[i].shape`.
    combiners: Optional sequence of `"sum"`, `"mean"`, or `"sqrtn"` per table.
    pad_values: Optional sequence matching `tables` of `None` or integer
      sentinel values masked out of output sums and combiner counts.
    oob_policies: Optional sequence matching `tables` of `"unchecked"`,
      `"zero"`, or `"clamp"` handling out-of-range `indices`.
    use_tc_tiling_on_sc: Whether `tables` use TensorCore HBM tiling.

  Returns:
    Tuple of activation arrays `[out_rows, dim]`, one per table (`table.dtype`
    for univalent lookups, `float32` for pooled CSR lookups).
  """
  num_tables = len(tables)
  if num_tables == 0 or len(indices) != num_tables:
    raise ValueError("tables must be non-empty and match len(indices).")
  splits_tuple = (None,) * num_tables if not row_splits else tuple(row_splits)
  gains_tuple = (None,) * num_tables if not gains else tuple(gains)
  combiners_tuple = ("sum",) * num_tables if not combiners else tuple(combiners)
  pad_tuple = (None,) * num_tables if not pad_values else tuple(pad_values)
  oob_tuple = (
      ("unchecked",) * num_tables if not oob_policies else tuple(oob_policies)
  )
  if (
      len(splits_tuple) != num_tables
      or len(gains_tuple) != num_tables
      or len(combiners_tuple) != num_tables
      or len(pad_tuple) != num_tables
      or len(oob_tuple) != num_tables
  ):
    raise ValueError(
        "row_splits, gains, combiners, pad_values, and oob_policies must match"
        " len(tables)."
    )

  indices_i32: list[jax.Array] = []
  splits_i32: list[jax.Array | None] = []
  gains_f32: list[jax.Array | None] = []
  normalized_pads: list[int | None] = []
  out_rows: list[int] = []
  for table_idx, (
      table_arr,
      index_arr,
      split_arr,
      gain_arr,
      comb,
      pad_val,
      oob_pol,
  ) in enumerate(
      zip(
          tables,
          indices,
          splits_tuple,
          gains_tuple,
          combiners_tuple,
          pad_tuple,
          oob_tuple,
          strict=True,
      )
  ):
    if (
        table_arr.ndim != 2
        or table_arr.dtype not in _SUPPORTED_TABLE_DTYPES
        or table_arr.shape[0] <= 0
    ):
      raise ValueError(
          f"tables[{table_idx}] must be 2-D float32 or bfloat16 with vocab > 0."
      )
    packing = 2 if table_arr.dtype == jnp.bfloat16 else 1
    min_align = (
        _TC_MINOR_TILE if use_tc_tiling_on_sc else _MIN_SC_NUM_LANES * packing
    )
    if table_arr.shape[1] % min_align != 0:
      raise ValueError(
          f"tables[{table_idx}] dim must be divisible by {min_align}."
      )
    if (
        use_tc_tiling_on_sc
        and table_arr.dtype == jnp.bfloat16
        and table_arr.shape[0] % 2 != 0
    ):
      raise ValueError(
          f"tables[{table_idx}] vocab_size must be divisible by 2 for bfloat16"
          f" with use_tc_tiling_on_sc=True, got {table_arr.shape[0]}."
      )
    if index_arr.ndim != 1 or comb not in _SUPPORTED_COMBINERS:
      raise ValueError(
          f"Invalid indices[{table_idx}] rank or combiner {comb!r}."
      )
    if oob_pol not in _SUPPORTED_OOB_POLICIES:
      raise ValueError(
          f"Invalid oob_policies[{table_idx}] {oob_pol!r}; expected one of"
          f" {_SUPPORTED_OOB_POLICIES}."
      )
    if pad_val is not None and (
        isinstance(pad_val, bool) or not isinstance(pad_val, int)
    ):
      raise ValueError(
          f"pad_values[{table_idx}] must be int or None, got {pad_val!r}."
      )
    normalized_pads.append(None if pad_val is None else int(pad_val))
    indices_i32.append(
        index_arr
        if index_arr.dtype == jnp.int32
        else index_arr.astype(jnp.int32)
    )
    if gain_arr is None:
      gains_f32.append(None)
    else:
      if gain_arr.ndim != 1 or gain_arr.shape != index_arr.shape:
        raise ValueError(
            f"gains[{table_idx}] must be 1-D matching indices[{table_idx}]"
            f" shape {index_arr.shape}, got {gain_arr.shape}."
        )
      gains_f32.append(
          gain_arr
          if gain_arr.dtype == jnp.float32
          else gain_arr.astype(jnp.float32)
      )
    if split_arr is None:
      splits_i32.append(None)
      out_rows.append(index_arr.shape[0])
    else:
      if split_arr.ndim != 1 or split_arr.shape[0] < 1:
        raise ValueError(
            f"row_splits[{table_idx}] must be 1-D with length >= 1."
        )
      splits_i32.append(
          split_arr
          if split_arr.dtype == jnp.int32
          else split_arr.astype(jnp.int32)
      )
      out_rows.append(split_arr.shape[0] - 1)

  has_splits = tuple(split_arr is not None for split_arr in splits_i32)
  has_gains = tuple(gain_arr is not None for gain_arr in gains_f32)
  non_null_splits = [
      split_arr for split_arr in splits_i32 if split_arr is not None
  ]
  non_null_gains = [gain_arr for gain_arr in gains_f32 if gain_arr is not None]
  flat_operands = [*tables, *indices_i32, *non_null_splits, *non_null_gains]
  return tuple(
      sc_pallas_lookup_p.bind(
          *flat_operands,
          num_tables=num_tables,
          has_splits=has_splits,
          has_gains=has_gains,
          out_rows=tuple(out_rows),
          combiners=combiners_tuple,
          pad_values=tuple(normalized_pads),
          oob_policies=oob_tuple,
          use_tc_tiling_on_sc=use_tc_tiling_on_sc,
      )
  )


def _sc_pallas_lookup_abstract_eval(
    *flat_avals: core.ShapedArray,
    num_tables: int,
    has_splits: tuple[bool, ...],
    has_gains: tuple[bool, ...],
    out_rows: tuple[int, ...],
    combiners: tuple[str, ...],
    pad_values: tuple[int | None, ...],
    oob_policies: tuple[str, ...],
    use_tc_tiling_on_sc: bool,
) -> tuple[core.ShapedArray, ...]:
  """Computes abstract output shapes and dtypes for `sc_pallas_lookup`."""
  del has_gains, combiners
  del pad_values, oob_policies, use_tc_tiling_on_sc
  return tuple(
      core.ShapedArray(
          (row_count, table_aval.shape[1]),
          _output_dtype(table_aval.dtype, not has_split),
      )
      for table_aval, has_split, row_count in zip(
          flat_avals[:num_tables], has_splits, out_rows, strict=True
      )
  )


def _sc_pallas_lookup_default(
    *flat_args: jax.Array,
    num_tables: int,
    has_splits: tuple[bool, ...],
    has_gains: tuple[bool, ...],
    out_rows: tuple[int, ...],
    combiners: tuple[str, ...],
    pad_values: tuple[int | None, ...],
    oob_policies: tuple[str, ...],
    use_tc_tiling_on_sc: bool,
) -> tuple[jax.Array, ...]:
  """Pure-JAX default lowering for non-TPU platforms."""
  del use_tc_tiling_on_sc
  tables, indices, splits, gains = _unflatten_args(
      flat_args, num_tables, has_splits, has_gains
  )
  outputs: list[jax.Array] = []
  for (
      table_arr,
      index_arr,
      split_arr,
      gain_arr,
      row_count,
      comb,
      pad_val,
      oob_pol,
  ) in zip(
      tables,
      indices,
      splits,
      gains,
      out_rows,
      combiners,
      pad_values,
      oob_policies,
      strict=True,
  ):
    if row_count == 0 or index_arr.shape[0] == 0:
      outputs.append(
          jnp.zeros(
              (row_count, table_arr.shape[1]),
              dtype=_output_dtype(table_arr.dtype, split_arr is None),
          )
      )
      continue
    vocab_size = table_arr.shape[0]
    id_valid = jnp.ones(index_arr.shape, dtype=bool)
    if pad_val is not None:
      id_valid = id_valid & (index_arr != pad_val)
    if oob_pol == "zero":
      id_valid = id_valid & (index_arr >= 0) & (index_arr < vocab_size)
    if split_arr is None:
      if oob_pol == "clamp":
        safe_indices = jnp.clip(index_arr, 0, vocab_size - 1)
      elif pad_val is not None or oob_pol == "zero":
        safe_indices = jnp.where(id_valid, index_arr, 0)
      else:
        safe_indices = index_arr
      vectors = table_arr[safe_indices]
      if gain_arr is not None:
        acc_dtype = jnp.result_type(table_arr.dtype, jnp.float32)
        vectors = (
            vectors.astype(acc_dtype) * gain_arr.astype(acc_dtype)[:, None]
        ).astype(table_arr.dtype)
      if pad_val is not None or oob_pol == "zero":
        vectors = jnp.where(
            id_valid[:, None], vectors, jnp.zeros((), dtype=table_arr.dtype)
        )
      outputs.append(vectors)
      continue

    positions = jnp.arange(index_arr.shape[0], dtype=jnp.int32)
    starts = split_arr[:row_count]
    ends = split_arr[1 : row_count + 1]
    in_csr = (positions >= split_arr[0]) & (positions < split_arr[row_count])
    valid = in_csr & id_valid
    row_ids = jnp.clip(
        jnp.sum(positions[:, None] >= ends[None, :], axis=1, dtype=jnp.int32),
        0,
        row_count - 1,
    )
    safe_indices = jnp.where(valid, jnp.clip(index_arr, 0, vocab_size - 1), 0)
    vectors = table_arr[safe_indices].astype(jnp.float32)
    if gain_arr is not None:
      vectors = vectors * gain_arr.astype(jnp.float32)[:, None]
    vectors = jnp.where(valid[:, None], vectors, jnp.float32(0.0))
    pooled = (
        jnp.zeros((row_count, table_arr.shape[1]), jnp.float32)
        .at[row_ids]
        .add(vectors)
    )
    if comb in ("mean", "sqrtn"):
      if pad_val is not None or oob_pol == "zero":
        counts = (
            jnp.zeros((row_count,), jnp.float32)
            .at[row_ids]
            .add(valid.astype(jnp.float32))
        )
        scales = _combiner_scales_from_counts(counts, comb)
      else:
        scales = _combiner_scales(starts, ends, comb)
      pooled = pooled * scales[:, None]
    outputs.append(pooled)
  return tuple(outputs)


def _pad_1d_to_lanes(
    arr: jax.Array, num_lanes: int, mode: str = "constant"
) -> jax.Array:
  """Pads a short 1-D array up to `num_lanes` elements for SparseCore DMA."""
  if arr.shape[0] < num_lanes:
    return jnp.pad(arr, (0, num_lanes - arr.shape[0]), mode=mode)
  return arr


def _unpack_bf16_u32_to_f32(words: jax.Array, is_odd: jax.Array) -> jax.Array:
  """Unpacks one row of float32 values from bitcast uint32 bfloat16 pairs."""
  even = words << jnp.uint32(16)
  odd = words & jnp.uint32(0xFFFF0000)
  return jax.lax.bitcast_convert_type(
      jnp.where(jnp.broadcast_to(is_odd, words.shape), odd, even), jnp.float32
  )


def _extract_bf16_u16_tc(
    words: jax.Array,
    is_odd: jax.Array,
    gain: jax.Array | None,
    lane_valid: jax.Array | None,
) -> jax.Array:
  """Extracts low-16-bit bfloat16 patterns in uint32 after optional gain/mask."""
  if gain is None:
    even_bits = words & jnp.uint32(0xFFFF)
    odd_bits = words >> jnp.uint32(16)
    bits = jnp.where(jnp.broadcast_to(is_odd, words.shape), odd_bits, even_bits)
    if lane_valid is not None:
      bits = jnp.where(
          jnp.broadcast_to(lane_valid, words.shape), bits, jnp.uint32(0)
      )
    return bits
  val_f32 = _unpack_bf16_u32_to_f32(words, is_odd) * gain
  if lane_valid is not None:
    val_f32 = jnp.where(
        jnp.broadcast_to(lane_valid, words.shape), val_f32, jnp.float32(0.0)
    )
  return jax.lax.bitcast_convert_type(
      val_f32.astype(jnp.bfloat16).astype(jnp.float32), jnp.uint32
  ) >> jnp.uint32(16)


def _sc_pallas_lookup_tpu(
    *flat_args: jax.Array,
    num_tables: int,
    has_splits: tuple[bool, ...],
    has_gains: tuple[bool, ...],
    out_rows: tuple[int, ...],
    combiners: tuple[str, ...],
    pad_values: tuple[int | None, ...],
    oob_policies: tuple[str, ...],
    use_tc_tiling_on_sc: bool,
) -> tuple[jax.Array, ...]:
  """TPU lowering fusing all tables into one SparseCore Pallas kernel."""
  tables, indices, splits, gains = _unflatten_args(
      flat_args, num_tables, has_splits, has_gains
  )
  table_is_bf16 = tuple(table_arr.dtype == jnp.bfloat16 for table_arr in tables)
  if all(
      row_count == 0 or index_arr.shape[0] == 0
      for row_count, index_arr in zip(out_rows, indices, strict=True)
  ):
    return tuple(
        jnp.zeros(
            (row_count, table_arr.shape[1]),
            _output_dtype(table_arr.dtype, split_arr is None),
        )
        for table_arr, row_count, split_arr in zip(
            tables, out_rows, splits, strict=True
        )
    )

  with _maybe_tpu_mesh_context():
    sc_info = plsc.get_sparse_core_info()
    num_lanes = sc_info.num_lanes
    padded_rows = [
        max(num_lanes, pl.cdiv(row_count, num_lanes) * num_lanes)
        for row_count in out_rows
    ]
    row_blocks = [padded_count // num_lanes for padded_count in padded_rows]
    max_blocks = max(row_blocks)
    num_cores = min(sc_info.num_cores, max_blocks)
    num_subcores = min(sc_info.num_subcores, pl.cdiv(max_blocks, num_cores))
    mesh = plsc.VectorSubcoreMesh(
        core_axis_name="core",
        subcore_axis_name="subcore",
        num_cores=num_cores,
        num_subcores=num_subcores,
    )

    kernel_inputs = [
        *tables,
        *(_pad_1d_to_lanes(index_arr, num_lanes) for index_arr in indices),
    ]
    split_positions: list[int | None] = []
    for split_arr in splits:
      if split_arr is None:
        split_positions.append(None)
      else:
        kernel_inputs.append(_pad_1d_to_lanes(split_arr, num_lanes, "edge"))
        split_positions.append(len(kernel_inputs) - 1)
    gain_positions: list[int | None] = []
    for gain_arr in gains:
      if gain_arr is None:
        gain_positions.append(None)
      else:
        kernel_inputs.append(_pad_1d_to_lanes(gain_arr, num_lanes))
        gain_positions.append(len(kernel_inputs) - 1)

    def _out_vmem_spec(
        table_arr: jax.Array, split_arr: jax.Array | None, is_bf16: bool
    ) -> Any:
      dim = table_arr.shape[1]
      if is_bf16 and split_arr is None:
        if use_tc_tiling_on_sc:
          return pltpu.VMEM((num_lanes // 2, dim), jnp.uint32)
        return pltpu.VMEM((num_lanes, dim), jnp.bfloat16)
      return pltpu.VMEM((num_lanes, dim), jnp.float32)

    scratch_specs: list[Any] = [
        *(pltpu.VMEM((num_lanes,), jnp.int32) for _ in range(4)),
        pltpu.SemaphoreType.DMA,
        *(
            _out_vmem_spec(table_arr, split_arr, is_bf16)
            for table_arr, split_arr, is_bf16 in zip(
                tables, splits, table_is_bf16, strict=True
            )
        ),
    ]
    gains_vmem_idx: int | None = None
    gain_dma_sem_idx: int | None = None
    if any(has_gains):
      scratch_specs.append(pltpu.VMEM((num_lanes,), jnp.float32))
      gains_vmem_idx = len(scratch_specs) - 1
      scratch_specs.append(pltpu.SemaphoreType.DMA)
      gain_dma_sem_idx = len(scratch_specs) - 1

    needs_valid_mask_per_table = [
        pad_val is not None or oob_pol == "zero"
        for pad_val, oob_pol in zip(pad_values, oob_policies, strict=True)
    ]
    needs_masked_counts_per_table = [
        (split_arr is not None)
        and (comb in ("mean", "sqrtn"))
        and needs_valid_mask
        for split_arr, comb, needs_valid_mask in zip(
            splits, combiners, needs_valid_mask_per_table, strict=True
        )
    ]
    counts_vmem_idx: int | None = None
    if any(needs_masked_counts_per_table):
      scratch_specs.append(pltpu.VMEM((num_lanes,), jnp.float32))
      counts_vmem_idx = len(scratch_specs) - 1

    gather_scratch_positions: list[int | None] = []
    for table_arr, split_arr, is_bf16 in zip(
        tables, splits, table_is_bf16, strict=True
    ):
      if split_arr is None and not (is_bf16 and use_tc_tiling_on_sc):
        gather_scratch_positions.append(None)
      else:
        gather_dtype = (
            jnp.uint32 if (is_bf16 and use_tc_tiling_on_sc) else table_arr.dtype
        )
        scratch_specs.append(
            pltpu.VMEM((num_lanes, table_arr.shape[1]), gather_dtype)
        )
        gather_scratch_positions.append(len(scratch_specs) - 1)

    num_kernel_inputs = len(kernel_inputs)
    out_types = tuple(
        jax.ShapeDtypeStruct(
            (padded_count, table_arr.shape[1]),
            _output_dtype(table_arr.dtype, split_arr is None),
        )
        for padded_count, table_arr, split_arr in zip(
            padded_rows, tables, splits, strict=True
        )
    )

    @pl.kernel(
        out_type=out_types,
        mesh=mesh,
        scratch_types=tuple(scratch_specs),
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=use_tc_tiling_on_sc
        ),
    )
    def _kernel(*refs: Any) -> None:
      in_refs = refs[:num_kernel_inputs]
      out_refs = refs[num_kernel_inputs : num_kernel_inputs + num_tables]
      scratch_refs = refs[num_kernel_inputs + num_tables :]
      idx_vmem, starts_vmem, ends_vmem, gids_vmem, dma_sem = scratch_refs[:5]
      gains_vmem = (
          None if gains_vmem_idx is None else scratch_refs[gains_vmem_idx]
      )
      gain_dma_sem = (
          None if gain_dma_sem_idx is None else scratch_refs[gain_dma_sem_idx]
      )
      counts_vmem = (
          None if counts_vmem_idx is None else scratch_refs[counts_vmem_idx]
      )
      lanes = jnp.arange(num_lanes, dtype=jnp.int32)
      subcore_id = jax.lax.axis_index(
          "core"
      ) * num_subcores + jax.lax.axis_index("subcore")

      def _gather_rows(
          table_ref: Any,
          index_ref: Any,
          gain_ref: Any,
          positions: jax.Array,
          pos_mask: jax.Array,
          dst_ref: Any,
          vocab_size: int,
          pad_val: int | None,
          oob_policy: str,
          is_bf16: bool,
      ) -> tuple[jax.Array, jax.Array | None]:
        idx_vmem[...] = jnp.where(pos_mask, positions, -1)
        gids_copy = pltpu.async_copy(
            index_ref.at[plsc.Indices(idx_vmem, ignored_value=-1)],
            gids_vmem,
            sem=dma_sem,
        )
        if gain_ref is not None:
          assert gains_vmem is not None and gain_dma_sem is not None
          gains_copy = pltpu.async_copy(
              gain_ref.at[plsc.Indices(idx_vmem, ignored_value=-1)],
              gains_vmem,
              sem=gain_dma_sem,
          )
        else:
          gains_copy = None
        gids_copy.wait()

        gids = gids_vmem[...]
        valid = pos_mask
        if pad_val is not None:
          valid = valid & (gids != pad_val)
        if oob_policy == "zero":
          valid = valid & (gids >= 0) & (gids < vocab_size)
        if oob_policy == "clamp":
          gids = jnp.clip(gids, 0, vocab_size - 1)
        row_parity = None
        if use_tc_tiling_on_sc:
          # 2-D TC-tiled indirect DMA lacks `offset_filter`; clamp to 0.
          safe_gids = jnp.where(valid, gids, 0)
          if is_bf16:
            gids_vmem[...] = safe_gids >> 1
            row_parity = (safe_gids & 1).astype(jnp.int32)
            src_ref = table_ref.bitcast(jnp.uint32)
          else:
            gids_vmem[...] = safe_gids
            src_ref = table_ref
          table_indices = plsc.Indices(gids_vmem)
        else:
          gids_vmem[...] = jnp.where(valid, gids, -1)
          table_indices = plsc.Indices(gids_vmem, ignored_value=-1)
          src_ref = table_ref
        pltpu.async_copy(src_ref.at[table_indices], dst_ref, sem=dma_sem).wait()
        if gains_copy is not None:
          gains_copy.wait()
        return valid, row_parity

      def _emit_table(
          table_idx: int, block_idx: jax.Array, row_offset: jax.Array
      ) -> None:
        vocab_size, embedding_dim = tables[table_idx].shape
        is_bf16 = table_is_bf16[table_idx]
        table_rows = out_rows[table_idx]
        pad_val = pad_values[table_idx]
        oob_policy = oob_policies[table_idx]
        comb = combiners[table_idx]
        needs_valid_mask = needs_valid_mask_per_table[table_idx]
        needs_masked_counts = needs_masked_counts_per_table[table_idx]

        row_ids = row_offset + lanes
        valid_rows = row_ids < table_rows
        table_ref = in_refs[table_idx]
        index_ref = in_refs[num_tables + table_idx]
        out_hbm_ref = out_refs[table_idx]
        out_vmem_ref = scratch_refs[5 + table_idx]
        split_ref_idx = split_positions[table_idx]
        gain_ref_idx = gain_positions[table_idx]
        gain_ref = None if gain_ref_idx is None else in_refs[gain_ref_idx]
        gather_ref_idx = gather_scratch_positions[table_idx]
        if split_ref_idx is None:
          gather_dst = (
              out_vmem_ref
              if gather_ref_idx is None
              else scratch_refs[gather_ref_idx]
          )
          valid_mask, row_parity = _gather_rows(
              table_ref,
              index_ref,
              gain_ref,
              row_ids,
              valid_rows,
              gather_dst,
              vocab_size,
              pad_val,
              oob_policy,
              is_bf16,
          )
          gains_vec = (
              None
              if (gain_ref is None or gains_vmem is None)
              else gains_vmem[...]
          )
          valid_i32 = valid_mask.astype(jnp.int32) if needs_valid_mask else None
          if is_bf16 and use_tc_tiling_on_sc:
            assert gather_ref_idx is not None and row_parity is not None

            def _pack_univalent_bf16_tc(col_offset: jax.Array) -> None:
              col_slice = pl.ds(col_offset, num_lanes)
              for pair_idx in range(num_lanes // 2):
                even_lane = 2 * pair_idx
                odd_lane = even_lane + 1
                even_bits = _extract_bf16_u16_tc(
                    gather_dst[even_lane, col_slice],
                    row_parity[even_lane] != 0,
                    None if gains_vec is None else gains_vec[even_lane],
                    None if valid_i32 is None else (valid_i32[even_lane] != 0),
                )
                odd_bits = _extract_bf16_u16_tc(
                    gather_dst[odd_lane, col_slice],
                    row_parity[odd_lane] != 0,
                    None if gains_vec is None else gains_vec[odd_lane],
                    None if valid_i32 is None else (valid_i32[odd_lane] != 0),
                )
                out_vmem_ref[pair_idx, col_slice] = even_bits | (
                    odd_bits << jnp.uint32(16)
                )

            plsc.parallel_loop(0, embedding_dim, step=num_lanes)(
                _pack_univalent_bf16_tc
            )
            pair_offset = pl.multiple_of(
                block_idx * (num_lanes // 2), num_lanes // 2
            )
            pltpu.async_copy(
                out_vmem_ref,
                out_hbm_ref.bitcast(jnp.uint32).at[
                    pl.ds(pair_offset, num_lanes // 2), :
                ],
                sem=None,
            ).wait()
            return

          if gain_ref is not None or needs_valid_mask:
            col_step = 2 * num_lanes if is_bf16 else num_lanes
            zero_vec = jnp.zeros((col_step,), tables[table_idx].dtype)

            def _apply_univalent(col_offset: jax.Array) -> None:
              col_slice = pl.ds(col_offset, col_step)
              for row_slot in range(num_lanes):
                val = out_vmem_ref[row_slot, col_slice]
                if gains_vec is not None:
                  val_f32 = val.astype(jnp.float32) * gains_vec[row_slot]
                  val = val_f32.astype(jnp.bfloat16) if is_bf16 else val_f32
                if valid_i32 is not None:
                  lane_valid = jnp.broadcast_to(
                      valid_i32[row_slot] != 0, (col_step,)
                  )
                  val = jnp.where(lane_valid, val, zero_vec)
                out_vmem_ref[row_slot, col_slice] = val

            plsc.parallel_loop(0, embedding_dim, step=col_step)(
                _apply_univalent
            )
          pltpu.async_copy(
              out_vmem_ref,
              out_hbm_ref.at[pl.ds(row_offset, num_lanes), :],
              sem=None,
          ).wait()
          return

        assert gather_ref_idx is not None
        split_ref = in_refs[split_ref_idx]
        gather_vmem_ref = scratch_refs[gather_ref_idx]

        def _zero_col(col_offset: jax.Array) -> None:
          zero_vec = jnp.zeros((num_lanes,), jnp.float32)
          for row_slot in range(num_lanes):
            out_vmem_ref[row_slot, pl.ds(col_offset, num_lanes)] = zero_vec

        plsc.parallel_loop(0, embedding_dim, step=num_lanes)(_zero_col)
        if needs_masked_counts:
          assert counts_vmem is not None
          counts_vmem[...] = jnp.zeros((num_lanes,), jnp.float32)
        idx_vmem[...] = jnp.where(valid_rows, row_ids, table_rows)
        pltpu.async_copy(
            split_ref.at[idx_vmem], starts_vmem, sem=dma_sem
        ).wait()
        idx_vmem[...] = jnp.where(valid_rows, row_ids + 1, table_rows)
        pltpu.async_copy(split_ref.at[idx_vmem], ends_vmem, sem=dma_sem).wait()
        starts = starts_vmem[...]
        ends = ends_vmem[...]
        block_start = starts[0]
        block_end = ends[num_lanes - 1]

        @pl.loop(0, pl.cdiv(jnp.maximum(0, block_end - block_start), num_lanes))
        def _chunk(chunk_idx: jax.Array) -> None:
          chunk_base = block_start + chunk_idx * num_lanes
          positions = chunk_base + lanes
          valid, row_parity = _gather_rows(
              table_ref,
              index_ref,
              gain_ref,
              positions,
              positions < block_end,
              gather_vmem_ref,
              vocab_size,
              pad_val,
              oob_policy,
              is_bf16,
          )
          dst_rows = sum(
              (
                  (positions >= ends[row_slot]).astype(jnp.int32)
                  for row_slot in range(num_lanes - 1)
              ),
              jnp.zeros((num_lanes,), jnp.int32),
          )
          gains_vec = (
              None
              if (gain_ref is None or gains_vmem is None)
              else gains_vmem[...]
          )
          valid_i32 = valid.astype(jnp.int32) if needs_valid_mask else None
          if needs_masked_counts:
            assert counts_vmem is not None
            plsc.addupdate_scatter(
                counts_vmem,
                (dst_rows,),
                jnp.ones((num_lanes,), jnp.float32),
                mask=valid,
            )

          is_bf16_sc = is_bf16 and not use_tc_tiling_on_sc
          scatter_step = 2 * num_lanes if is_bf16_sc else num_lanes

          def _scatter_col(col_offset: jax.Array) -> None:
            cols_lo = col_offset + jnp.arange(num_lanes, dtype=jnp.int32)
            cols_hi = cols_lo + num_lanes
            for lane_idx in range(num_lanes):
              lane_mask = (
                  chunk_base + lane_idx < block_end
                  if valid_i32 is None
                  else valid_i32[lane_idx] != 0
              )
              scatter_mask = jnp.broadcast_to(lane_mask, (num_lanes,))
              scatter_row = jnp.full(
                  (num_lanes,), dst_rows[lane_idx], dtype=jnp.int32
              )
              if is_bf16_sc:
                val = gather_vmem_ref[
                    lane_idx, pl.ds(col_offset, scatter_step)
                ].astype(jnp.float32)
                if gains_vec is not None:
                  val = val * gains_vec[lane_idx]
                plsc.addupdate_scatter(
                    out_vmem_ref,
                    (scatter_row, cols_lo),
                    val[:num_lanes],
                    mask=scatter_mask,
                )
                plsc.addupdate_scatter(
                    out_vmem_ref,
                    (scatter_row, cols_hi),
                    val[num_lanes:],
                    mask=scatter_mask,
                )
              else:
                raw = gather_vmem_ref[lane_idx, pl.ds(col_offset, num_lanes)]
                if is_bf16:
                  assert row_parity is not None
                  val = _unpack_bf16_u32_to_f32(raw, row_parity[lane_idx] != 0)
                else:
                  val = raw
                if gains_vec is not None:
                  val = val * gains_vec[lane_idx]
                plsc.addupdate_scatter(
                    out_vmem_ref,
                    (scatter_row, cols_lo),
                    val,
                    mask=scatter_mask,
                )

          plsc.parallel_loop(0, embedding_dim, step=scatter_step)(_scatter_col)

        if comb in ("mean", "sqrtn"):
          if needs_masked_counts:
            assert counts_vmem is not None
            scales = _combiner_scales_from_counts(counts_vmem[...], comb)
          else:
            scales = _combiner_scales(starts, ends, comb)

          def _scale_col(col_offset: jax.Array) -> None:
            for row_slot in range(num_lanes):
              col_slice = pl.ds(col_offset, num_lanes)
              out_vmem_ref[row_slot, col_slice] = (
                  out_vmem_ref[row_slot, col_slice] * scales[row_slot]
              )

          plsc.parallel_loop(0, embedding_dim, step=num_lanes)(_scale_col)

        pltpu.async_copy(
            out_vmem_ref,
            out_hbm_ref.at[pl.ds(row_offset, num_lanes), :],
            sem=None,
        ).wait()

      @pl.loop(subcore_id, max_blocks, step=num_cores * num_subcores)
      def _row_block(block_idx: jax.Array) -> None:
        row_offset = pl.multiple_of(block_idx * num_lanes, num_lanes)
        for table_idx in range(num_tables):
          if row_blocks[table_idx] < max_blocks:
            pl.when(block_idx < row_blocks[table_idx])(
                functools.partial(_emit_table, table_idx, block_idx, row_offset)
            )
          else:
            _emit_table(table_idx, block_idx, row_offset)

    padded_outputs = _kernel(*kernel_inputs)
    trimmed_outputs: list[jax.Array] = []
    for out_arr, padded_count, row_count in zip(
        padded_outputs, padded_rows, out_rows, strict=True
    ):
      trimmed_outputs.append(
          out_arr[:row_count] if padded_count != row_count else out_arr
      )
    return tuple(trimmed_outputs)


sc_pallas_lookup_p.def_abstract_eval(_sc_pallas_lookup_abstract_eval)
sc_pallas_lookup_p.def_impl(
    functools.partial(xla.apply_primitive, sc_pallas_lookup_p)
)
mlir.register_lowering(
    sc_pallas_lookup_p,
    mlir.lower_fun(_sc_pallas_lookup_default, multiple_results=True),
)
mlir.register_lowering(
    sc_pallas_lookup_p,
    mlir.lower_fun(_sc_pallas_lookup_tpu, multiple_results=True),
    platform="tpu",
)
