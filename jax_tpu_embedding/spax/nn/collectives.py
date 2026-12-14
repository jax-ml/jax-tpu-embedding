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
"""Collective communication primitives for SparseCore."""

from collections.abc import Sequence
import functools

import jax
from jax.experimental import xla_metadata
from jax.experimental.scheduling_groups import xla_metadata_call
from jax.lax import ragged_all_to_all
import jax.numpy as jnp
from jax_tpu_embedding.spax.nn import sc_region

# Width of the per-device row used to exchange scalar metadata, and of the rows
# that carry ids: one 32-byte `T(8)` tile of `int32`, the smallest SparseCore
# `ragged-all-to-all` unit.
METADATA_WIDTH = 8


def ragged_a2a_sc(
    operand: jax.Array,
    output: jax.Array,
    send_offsets: jax.Array,
    send_counts: jax.Array,
    recv_offsets: jax.Array,
    recv_counts: jax.Array,
    *,
    sharded_axis: str | Sequence[str] = "i",
    disable_spmem_bounce_buffer: bool = False,
) -> jax.Array:
  """Wrapper for ragged all to all collective on SparseCore."""
  call = functools.partial(ragged_all_to_all, axis_name=sharded_axis)
  if disable_spmem_bounce_buffer:
    call = xla_metadata.set_xla_metadata(
        _xla_sc_disable_spmem_bounce_buffer=True
    )(call)
  if not sc_region.in_sc_region():
    call = xla_metadata_call(
        call, compute_type="tpu_embedding", inlineable="false"
    )
  return call(
      operand,
      output,
      send_offsets,
      send_counts,
      recv_offsets,
      recv_counts,
  )


def ragged_a2a_ids_sc(
    ids: jax.Array,
    output: jax.Array,
    send_offsets: jax.Array,
    send_counts: jax.Array,
    recv_offsets: jax.Array,
    recv_counts: jax.Array,
    *,
    sharded_axis: str | Sequence[str] = "i",
    disable_spmem_bounce_buffer: bool = False,
) -> jax.Array:
  """Ragged all-to-all of a 1D id array on SparseCore.

  `ragged-all-to-all` splits its operand along the major dimension, which must
  not be tiled. A 1D `int32` array is tiled along its only dimension, so the ids
  travel as `[n / METADATA_WIDTH, METADATA_WIDTH]` rows, one `T(8)` tile of ids
  per row, and the offsets and counts are converted to those rows. All offsets
  and counts are in ids and must be multiples of `METADATA_WIDTH`.

  Args:
    ids: 1D ids to send. Its length must be a multiple of `METADATA_WIDTH`.
    output: 1D receive buffer, returned with the received ids written into it.
      Its length must be a multiple of `METADATA_WIDTH`.
    send_offsets: Offset in `ids` of the ids sent to each device.
    send_counts: Number of ids sent to each device.
    recv_offsets: Offset in each receiver's `output` of the ids sent to it.
    recv_counts: Number of ids received from each device.
    sharded_axis: Sharding mesh axis name(s).
    disable_spmem_bounce_buffer: Whether to disable the SPMEM bounce buffer.

  Returns:
    `output` with the received ids written into it.

  Raises:
    ValueError: If `ids` or `output` is not 1D with a length that is a
      multiple of `METADATA_WIDTH`.
  """
  for name, x in (("ids", ids), ("output", output)):
    if x.ndim != 1 or x.shape[0] % METADATA_WIDTH:
      raise ValueError(
          f"{name} must be 1D with a length that is a multiple of"
          f" {METADATA_WIDTH}, got shape {x.shape}."
      )
  received = ragged_a2a_sc(
      jnp.reshape(ids, (-1, METADATA_WIDTH)),
      jnp.reshape(output, (-1, METADATA_WIDTH)),
      *(
          jax.lax.div(x, jnp.int32(METADATA_WIDTH))
          for x in (send_offsets, send_counts, recv_offsets, recv_counts)
      ),
      sharded_axis=sharded_axis,
      disable_spmem_bounce_buffer=disable_spmem_bounce_buffer,
  )
  return jnp.reshape(received, output.shape)


def all_to_all_metadata_sc(
    metadata: jax.Array,
    *,
    sharded_axis: str | Sequence[str] = "i",
    output: jax.Array | None = None,
    disable_spmem_bounce_buffer: bool = False,
) -> jax.Array:
  """Coordinates metadata across devices using ragged all-to-all.

  Exchanges one `METADATA_WIDTH`-element row per peer device via
  `ragged-all-to-all` into an 8-aligned output buffer so padding rows remain
  zero-initialized when `num_devices` is not a multiple of `METADATA_WIDTH`.

  Args:
    metadata: 1D metadata array of shape `[num_devices]`.
    sharded_axis: Sharding mesh axis name(s).
    output: Optional `[num_rows, METADATA_WIDTH]` output buffer, with `num_rows
      >= num_devices`. Rows `num_devices..num_rows-1` keep their initial values.
      Defaults to zeros with `num_rows == num_devices`. Callers issuing several
      metadata all-to-alls in one fused SparseCore region should pass a distinct
      output buffer for each call.
    disable_spmem_bounce_buffer: Whether to disable the SPMEM bounce buffer.

  Returns:
    The coordinated 1D metadata array of shape `[num_rows]`.
  """
  device_id = jax.lax.axis_index(sharded_axis)
  num_devices = metadata.shape[0]
  operand = jnp.broadcast_to(metadata[:, None], (num_devices, METADATA_WIDTH))
  if output is None:
    output = jnp.zeros((num_devices, METADATA_WIDTH), dtype=metadata.dtype)
  offsets = jnp.arange(num_devices, dtype=jnp.int32)
  counts = jnp.ones((num_devices,), dtype=jnp.int32)
  output_offsets = jnp.full((num_devices,), device_id, dtype=jnp.int32)

  outputs_padded = ragged_a2a_sc(
      operand,
      output,
      offsets,
      counts,
      output_offsets,
      counts,
      sharded_axis=sharded_axis,
      disable_spmem_bounce_buffer=disable_spmem_bounce_buffer,
  )
  return outputs_padded[:, 0]
