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
"""Synthetic serving fixtures for multi-table embedding workloads.

The default configuration generates a 64-table synthetic serving workload
(32 univalent and 32 multivalent) with embedding dimensions from 8 to 64,
per-table batch sizes from 64 to 512, and multivalent valencies from 1 to 256,
with most multivalent tables using a MEAN combiner. Vocabulary sizes are capped
by `vocab_cap` so the same fixture serves both small unit tests and larger
benchmarks.

ID buffers follow the host contract used by `ServingLookupStrategy`: valid
multivalent `scatter_ids` are sample-major (monotonically non-decreasing) and
every padded table uses a trailing `PAD_VALUE` sentinel on both `gather_ids` and
`scatter_ids`.
"""

from collections.abc import Sequence
import dataclasses

import jax
from jax.experimental import layout
import jax.numpy as jnp
import numpy as np

PAD_VALUE = 2**31 - 1

# (dim, weight) pairs for the synthetic embedding dimension distribution.
_DIM_WEIGHTS = ((8, 0.25), (16, 0.25), (32, 0.25), (64, 0.25))
_BATCH_SIZES = (64, 128, 256, 512)
_VALENCIES = (1, 2, 4, 8, 16, 32, 64, 128, 256)


def table_format(
    dtype: jax.typing.DTypeLike,
    sharding: jax.sharding.Sharding,
) -> layout.Format:
  """Returns the SparseCore device layout format for a table of `dtype`.

  Args:
    dtype: Element dtype of the embedding table.
    sharding: Target JAX sharding for the table array.

  Returns:
    A `layout.Format` pairing the SparseCore tiling layout with `sharding`.
  """
  itemsize = jnp.dtype(dtype).itemsize
  if itemsize == 4:
    # 32-bit SparseCore tables use T(8) sublane tiling.
    table_layout = layout.Layout(major_to_minor=(0, 1), tiling=((8,),))
  elif itemsize == 2:
    # 16-bit SparseCore tables use T(16) tiling (8-float granule * packing 2).
    table_layout = layout.Layout(major_to_minor=(0, 1), tiling=((16,),))
  else:
    table_layout = layout.Layout(major_to_minor=(0, 1))
  return layout.Format(table_layout, sharding)


@dataclasses.dataclass(frozen=True)
class ServingTableConfig:
  """Static shape and combiner configuration of one serving embedding table.

  Attributes:
    name: Unique identifier for the table.
    vocab_size: Number of rows in the embedding table.
    dim: Embedding vector width.
    batch_size: Static output batch size per step.
    max_valency: Maximum number of IDs per sample (`1` for univalent tables).
    is_univalent: Whether each sample gathers exactly one row without pooling.
    combiner: Pooling combiner (`"sum"`, `"mean"`, or `"sqrtn"`).
    dtype: Element dtype of the embedding table.
  """

  name: str
  vocab_size: int
  dim: int
  batch_size: int
  max_valency: int
  is_univalent: bool
  combiner: str = "sum"
  dtype: jax.typing.DTypeLike = jnp.float32

  @property
  def num_ids(self) -> int:
    """Static padded ID buffer length per step."""
    if self.is_univalent:
      return self.batch_size
    return self.batch_size * self.max_valency


@dataclasses.dataclass(frozen=True)
class ServingQuery:
  """One step of host-side serving inputs for a single table.

  Attributes:
    gather_ids: 1-D int32 table row indices, tail-padded with `pad_value`.
    scatter_ids: Optional 1-D int32 sample-major destination sample indices,
      tail-padded with `pad_value`; `None` for univalent gather-only lookups.
    gains: Optional 1-D float32 per-ID weights (zeroed on padded positions);
      `None` when unweighted.
    row_lengths: Optional 1-D int32 valid ID counts per sample; `None` for
      univalent gather-only lookups.
    row_splits: Optional 1-D int32 CSR row offsets of length `batch_size + 1`;
      `None` for univalent gather-only lookups.
  """

  gather_ids: np.ndarray
  scatter_ids: np.ndarray | None
  gains: np.ndarray | None
  row_lengths: np.ndarray | None
  row_splits: np.ndarray | None = None


def synthetic_serving_tables(
    *,
    num_tables: int = 64,
    num_univalent: int = 32,
    vocab_cap: int = 1 << 20,
    mean_fraction: float = 0.8,
    dtype: jax.typing.DTypeLike = jnp.float32,
    seed: int = 0,
) -> Sequence[ServingTableConfig]:
  """Returns a deterministic synthetic multi-table serving workload.

  Args:
    num_tables: Total number of tables to generate.
    num_univalent: Number of tables configured as univalent (gather-only).
    vocab_cap: Upper bound on vocabulary size (log-uniform in `[1024, cap]`).
    mean_fraction: Probability that a multivalent table uses the `"mean"`
      combiner instead of `"sum"`.
    dtype: Element dtype shared by all generated tables.
    seed: Random seed for reproducible configurations.

  Returns:
    Immutable sequence of `ServingTableConfig` entries.

  Raises:
    ValueError: If `num_univalent` is outside `[0, num_tables]`.
  """
  if not 0 <= num_univalent <= num_tables:
    raise ValueError(
        f"num_univalent must be in [0, {num_tables}], got {num_univalent}."
    )
  rng = np.random.default_rng(seed)
  dims, weights = zip(*_DIM_WEIGHTS, strict=True)
  configs = []
  for i in range(num_tables):
    is_univalent = i < num_univalent
    vocab_size = int(
        np.exp(rng.uniform(np.log(1024), np.log(max(1024, vocab_cap))))
    )
    vocab_size = min(max(vocab_size, 8), vocab_cap)
    combiner = (
        "sum" if is_univalent or rng.uniform() >= mean_fraction else "mean"
    )
    configs.append(
        ServingTableConfig(
            name=f"{'uni' if is_univalent else 'multi'}_{i:03d}",
            vocab_size=vocab_size,
            dim=int(rng.choice(dims, p=weights)),
            batch_size=int(rng.choice(_BATCH_SIZES)),
            max_valency=1 if is_univalent else int(rng.choice(_VALENCIES)),
            is_univalent=is_univalent,
            combiner=combiner,
            dtype=dtype,
        )
    )
  return tuple(configs)


def make_table(config: ServingTableConfig, seed: int = 0) -> np.ndarray:
  """Generates a deterministic table with distinct rows (ramp plus noise).

  Args:
    config: Table configuration specifying shape and dtype.
    seed: Random seed for row-and-column perturbation noise.

  Returns:
    NumPy array of shape `(config.vocab_size, config.dim)` and dtype
    `config.dtype`.
  """
  rng = np.random.default_rng(seed)
  base = np.arange(config.vocab_size, dtype=np.float32)[:, None] / max(
      config.vocab_size, 1
  )
  noise = rng.normal(0.0, 0.01, size=(config.vocab_size, config.dim))
  return (base + noise).astype(jnp.dtype(config.dtype))


def make_query(
    config: ServingTableConfig,
    *,
    seed: int = 0,
    pad_value: int = PAD_VALUE,
    with_gains: bool = False,
    valency_fill: float = 0.5,
) -> ServingQuery:
  """Generates one tail-padded step of serving IDs for `config`.

  Multivalent samples draw a valency in `[0, max_valency]` with mean roughly
  `valency_fill * max_valency`. IDs are laid out sample-major and the tail is
  padded with `pad_value` on both `gather_ids` and `scatter_ids`.

  Args:
    config: Table configuration.
    seed: Random seed for ID and valency generation.
    pad_value: Sentinel ID placed in padded tail positions.
    with_gains: Whether to emit random per-ID gains (padded with zeros).
    valency_fill: Mean fill ratio of `max_valency` for multivalent samples.

  Returns:
    A `ServingQuery` whose ID buffers have static length `config.num_ids`.
  """
  rng = np.random.default_rng(seed)
  if config.is_univalent:
    gather_ids = rng.integers(
        0, config.vocab_size, size=config.batch_size, dtype=np.int32
    )
    gains = None
    if with_gains:
      gains = rng.uniform(0.5, 1.5, size=config.batch_size).astype(np.float32)
    return ServingQuery(
        gather_ids=gather_ids,
        scatter_ids=None,
        gains=gains,
        row_lengths=None,
        row_splits=None,
    )

  valencies = rng.binomial(
      config.max_valency, valency_fill, size=config.batch_size
  ).astype(np.int32)
  total = int(valencies.sum())
  gather_ids = np.full(config.num_ids, pad_value, dtype=np.int32)
  scatter_ids = np.full(config.num_ids, pad_value, dtype=np.int32)
  gather_ids[:total] = rng.integers(0, config.vocab_size, size=total)
  scatter_ids[:total] = np.repeat(np.arange(config.batch_size), valencies)
  row_splits = np.concatenate(
      (np.zeros((1,), dtype=np.int32), np.cumsum(valencies, dtype=np.int32))
  )
  gains = None
  if with_gains:
    gains = np.zeros(config.num_ids, dtype=np.float32)
    gains[:total] = rng.uniform(0.5, 1.5, size=total)
  return ServingQuery(
      gather_ids=gather_ids,
      scatter_ids=scatter_ids,
      gains=gains,
      row_lengths=valencies,
      row_splits=row_splits,
  )


def reference_lookup(
    table: np.ndarray,
    query: ServingQuery,
    *,
    batch_size: int,
    combiner: str = "sum",
    pad_value: int = PAD_VALUE,
) -> np.ndarray:
  """Computes a float32 NumPy reference for `nn.lookup_serving`.

  Args:
    table: Embedding weight array of shape `(vocab_size, dim)`.
    query: Padded host serving query.
    batch_size: Static output batch size for pooled lookups.
    combiner: Pooling combiner (`"sum"`, `"mean"`, or `"sqrtn"`).
    pad_value: Sentinel ID marking padded entries in `query.gather_ids`.

  Returns:
    Float32 activation array matching the expected output of
    `nn.lookup_serving`.

  Raises:
    ValueError: If `combiner` is not one of `"sum"`, `"mean"`, or `"sqrtn"`.
  """
  table_f32 = np.asarray(table, dtype=np.float32)
  gather_ids = np.asarray(query.gather_ids)
  valid = gather_ids != pad_value
  rows = np.where(
      valid[:, None], table_f32[np.where(valid, gather_ids, 0)], 0.0
  )
  if query.gains is not None:
    rows = rows * np.asarray(query.gains, dtype=np.float32)[:, None]
  if query.scatter_ids is None:
    return rows

  scatter_ids = np.where(valid, np.asarray(query.scatter_ids), 0)
  activations = np.zeros((batch_size, table_f32.shape[1]), dtype=np.float32)
  np.add.at(activations, scatter_ids, rows)
  counts = np.bincount(scatter_ids, weights=valid, minlength=batch_size)
  counts = counts[:batch_size].astype(np.float32)
  if combiner == "mean":
    scale = np.where(counts > 0, 1.0 / np.maximum(counts, 1), 0.0)
  elif combiner == "sqrtn":
    scale = np.where(counts > 0, 1.0 / np.sqrt(np.maximum(counts, 1)), 0.0)
  elif combiner == "sum":
    scale = np.ones_like(counts)
  else:
    raise ValueError(f"Unknown combiner: {combiner!r}")
  return activations * scale[:, None]


def total_lookup_bytes(configs: Sequence[ServingTableConfig]) -> int:
  """Returns total bytes of embedding rows gathered per step at full valency."""
  return sum(
      config.num_ids * config.dim * jnp.dtype(config.dtype).itemsize
      for config in configs
  )
