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
"""Microbenchmark harness for `nn.lookup_serving` on synthetic serving tables.

Measures wall-clock latency per step (with `jax.block_until_ready`) for each
table in a synthetic multi-table serving workload, or for all tables fused into
a single multi-table PyTree `nn.lookup_serving` call, and formats a Markdown
table with an optional NumPy reference accuracy check.
"""

from collections.abc import Sequence
import dataclasses
import sys
import time
from typing import Any

from absl import app
from absl import flags
from absl import logging
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from jax_tpu_embedding.spax import nn
from jax_tpu_embedding.spax.testing import serving_fixtures
import numpy as np

_NUM_TABLES = flags.DEFINE_integer(
    "num_tables", 86, "Number of synthetic serving tables.", lower_bound=1
)
_NUM_UNIVALENT = flags.DEFINE_integer(
    "num_univalent",
    61,
    "Number of tables configured as univalent.",
    lower_bound=0,
)
_VOCAB_CAP = flags.DEFINE_integer(
    "vocab_cap",
    1 << 20,
    "Upper bound on per-table vocabulary size.",
    lower_bound=8,
)
_BATCH_SIZE = flags.DEFINE_integer(
    "batch_size",
    0,
    "Override per-table batch size (0 keeps each fixture table's batch size).",
    lower_bound=0,
)
_DTYPE = flags.DEFINE_enum(
    "dtype", "float32", ["float32", "bfloat16"], "Embedding table dtype."
)
_STEPS = flags.DEFINE_integer(
    "steps", 20, "Timed steps per benchmarked lookup.", lower_bound=1
)
_WARMUP = flags.DEFINE_integer(
    "warmup", 3, "Untimed warmup steps before timing.", lower_bound=0
)
_FUSED = flags.DEFINE_boolean(
    "fused",
    False,
    "Fuse all tables into a single multi-table PyTree lookup_serving call.",
)
_PAD = flags.DEFINE_boolean(
    "pad",
    True,
    "Enable tail-padded ID masking via pad_value.",
)
_CHECK = flags.DEFINE_boolean(
    "check",
    True,
    "Verify device outputs against the float32 NumPy reference.",
)

_PAD_VALUE = serving_fixtures.PAD_VALUE


@dataclasses.dataclass(frozen=True)
class BenchmarkRow:
  """Measured timing and accuracy metrics for one benchmarked lookup.

  Attributes:
    name: Table name or fused group label.
    vocab: Vocabulary row count (summed across tables when fused).
    dim: Embedding dimension (maximum across tables when fused).
    batch: Output batch size (summed across tables when fused).
    valency: Maximum valency per sample (maximum across tables when fused).
    univalent: Whether all tables in this row are univalent.
    combiner: Combiner name (`"mixed"` when fused across multiple combiners).
    num_ids: Total static ID entries gathered per step.
    us_per_step: Mean wall-clock step latency in microseconds.
    max_err: Maximum absolute error vs. the float32 NumPy reference, or NaN when
      checking is disabled.
  """

  name: str
  vocab: int
  dim: int
  batch: int
  valency: int
  univalent: bool
  combiner: str
  num_ids: int
  us_per_step: float
  max_err: float


def _time_step(fn, *args: Any, steps: int, warmup: int) -> float:
  """Returns mean wall-clock seconds per call of `fn(*args)`."""
  out = None
  for _ in range(warmup):
    jax.block_until_ready(fn(*args))
  start = time.perf_counter()
  for _ in range(steps):
    out = fn(*args)
  jax.block_until_ready(out)
  return (time.perf_counter() - start) / steps


class _Runner:
  """Places arrays with SparseCore layouts and runs replicated lookups."""

  def __init__(self):
    """Initializes a single-device replicated mesh."""
    self.mesh = Mesh(np.array(jax.devices()[:1]), axis_names=("i",))
    self.replicated = NamedSharding(self.mesh, P())

  def put_table(self, table: np.ndarray) -> jax.Array:
    """Places an embedding table using its SparseCore device layout on TPU."""
    if self.mesh.devices.flat[0].platform == "tpu":
      target = serving_fixtures.table_format(table.dtype, self.replicated)
    else:
      target = self.replicated
    return jax.device_put(table, target)

  def put_array(self, array: np.ndarray | None) -> jax.Array | None:
    """Places an optional 1-D ID or gain array on the replicated mesh."""
    if array is None:
      return None
    return jax.device_put(array, self.replicated)

  def jit_replicated(self, fn, in_specs: Any, out_specs: Any = P()):
    """Compiles `fn` under a replicated `shard_map`."""
    return jax.jit(
        jax.shard_map(
            fn,
            mesh=self.mesh,
            in_specs=in_specs,
            out_specs=out_specs,
            check_vma=False,
        )
    )


def _bench_single_table(
    runner: _Runner,
    config: serving_fixtures.ServingTableConfig,
    seed: int,
    *,
    steps: int,
    warmup: int,
    pad: bool,
    check: bool,
) -> BenchmarkRow:
  """Benchmarks a single table's `nn.lookup_serving` call."""
  table = serving_fixtures.make_table(config, seed=seed)
  query = serving_fixtures.make_query(config, seed=seed)
  pad_value = _PAD_VALUE if pad else None

  def lookup_fn(tbl, gather_ids, scatter_ids=None):
    return nn.lookup_serving(
        tbl,
        gather_ids,
        scatter_ids,
        batch_size=None if config.is_univalent else config.batch_size,
        is_univalent=config.is_univalent,
        combiner=config.combiner,
        pad_value=pad_value,
    )

  placed_table = runner.put_table(table)
  placed_gather = runner.put_array(query.gather_ids)
  placed_scatter = runner.put_array(query.scatter_ids)
  args = (
      (placed_table, placed_gather)
      if placed_scatter is None
      else (placed_table, placed_gather, placed_scatter)
  )
  jitted = runner.jit_replicated(lookup_fn, tuple(P() for _ in args))
  seconds = _time_step(jitted, *args, steps=steps, warmup=warmup)

  max_err = float("nan")
  if check:
    expected = serving_fixtures.reference_lookup(
        table, query, batch_size=config.batch_size, combiner=config.combiner
    )
    actual = np.asarray(jitted(*args), dtype=np.float32)
    max_err = float(np.max(np.abs(actual - expected)))

  return BenchmarkRow(
      name=config.name,
      vocab=config.vocab_size,
      dim=config.dim,
      batch=config.batch_size,
      valency=config.max_valency,
      univalent=config.is_univalent,
      combiner=config.combiner,
      num_ids=config.num_ids,
      us_per_step=seconds * 1e6,
      max_err=max_err,
  )


def _bench_fused_tables(
    runner: _Runner,
    configs: Sequence[serving_fixtures.ServingTableConfig],
    *,
    steps: int,
    warmup: int,
    pad: bool,
    check: bool,
) -> BenchmarkRow:
  """Benchmarks all `configs` fused into one multi-table `lookup_serving`."""
  tables_np = tuple(
      serving_fixtures.make_table(config, seed=i)
      for i, config in enumerate(configs)
  )
  queries = tuple(
      serving_fixtures.make_query(config, seed=i)
      for i, config in enumerate(configs)
  )
  tables = tuple(runner.put_table(table) for table in tables_np)
  gather_ids = tuple(runner.put_array(query.gather_ids) for query in queries)
  scatter_ids = tuple(runner.put_array(query.scatter_ids) for query in queries)

  batch_sizes = tuple(
      None if config.is_univalent else config.batch_size for config in configs
  )
  is_univalents = tuple(config.is_univalent for config in configs)
  combiners = tuple(config.combiner for config in configs)
  pad_value = _PAD_VALUE if pad else None

  def fused_lookup(tbls, g_ids, s_ids):
    return nn.lookup_serving(
        tbls,
        g_ids,
        scatter_ids=s_ids,
        batch_size=batch_sizes,
        is_univalent=is_univalents,
        combiner=combiners,
        pad_value=pad_value,
    )

  in_specs = (
      tuple(P() for _ in tables),
      tuple(P() for _ in gather_ids),
      tuple(None if s_id is None else P() for s_id in scatter_ids),
  )
  out_specs = tuple(P() for _ in tables)
  jitted = runner.jit_replicated(fused_lookup, in_specs, out_specs)
  seconds = _time_step(
      jitted, tables, gather_ids, scatter_ids, steps=steps, warmup=warmup
  )

  max_err = float("nan")
  if check:
    activations = jitted(tables, gather_ids, scatter_ids)
    max_err = 0.0
    for config, table_np, query, actual in zip(
        configs, tables_np, queries, activations, strict=True
    ):
      expected = serving_fixtures.reference_lookup(
          table_np,
          query,
          batch_size=config.batch_size,
          combiner=config.combiner,
      )
      err = float(
          np.max(np.abs(np.asarray(actual, dtype=np.float32) - expected))
      )
      max_err = max(max_err, err)

  unique_combiners = {config.combiner for config in configs}
  combiner_label = (
      next(iter(unique_combiners)) if len(unique_combiners) == 1 else "mixed"
  )
  return BenchmarkRow(
      name=f"fused ({len(configs)} tables)",
      vocab=sum(config.vocab_size for config in configs),
      dim=max(config.dim for config in configs),
      batch=sum(config.batch_size for config in configs),
      valency=max(config.max_valency for config in configs),
      univalent=all(config.is_univalent for config in configs),
      combiner=combiner_label,
      num_ids=sum(config.num_ids for config in configs),
      us_per_step=seconds * 1e6,
      max_err=max_err,
  )


def run_benchmark(
    configs: Sequence[serving_fixtures.ServingTableConfig],
    *,
    steps: int = 20,
    warmup: int = 3,
    fused: bool = False,
    pad: bool = True,
    check: bool = True,
) -> Sequence[BenchmarkRow]:
  """Runs the serving microbenchmark over `configs`.

  Args:
    configs: Serving table configurations to benchmark.
    steps: Number of timed iterations per lookup.
    warmup: Number of untimed warmup iterations before timing.
    fused: If True, runs all tables in a single fused multi-table
      `nn.lookup_serving` call instead of timing each table individually.
    pad: Whether to enable `pad_value` tail-padding masking.
    check: Whether to validate outputs against the NumPy reference.

  Returns:
    Immutable sequence of `BenchmarkRow` timing results.

  Raises:
    ValueError: If `configs` is empty.
  """
  if not configs:
    raise ValueError("configs must be non-empty.")
  runner = _Runner()
  if fused:
    return (
        _bench_fused_tables(
            runner, configs, steps=steps, warmup=warmup, pad=pad, check=check
        ),
    )
  return tuple(
      _bench_single_table(
          runner,
          config,
          seed=i,
          steps=steps,
          warmup=warmup,
          pad=pad,
          check=check,
      )
      for i, config in enumerate(configs)
  )


def format_markdown(rows: Sequence[BenchmarkRow]) -> str:
  """Formats benchmark result rows as a Markdown table with a total summary."""
  cols = (
      "name",
      "vocab",
      "dim",
      "batch",
      "valency",
      "univalent",
      "combiner",
      "num_ids",
      "us_per_step",
      "max_err",
  )
  lines = [
      "| " + " | ".join(cols) + " |",
      "|" + "---|" * len(cols),
  ]
  for row in rows:
    cells = [
        row.name,
        str(row.vocab),
        str(row.dim),
        str(row.batch),
        str(row.valency),
        str(row.univalent),
        row.combiner,
        str(row.num_ids),
        f"{row.us_per_step:.1f}",
        f"{row.max_err:.2e}",
    ]
    lines.append("| " + " | ".join(cells) + " |")
  total_us = sum(row.us_per_step for row in rows)
  lines.append(f"\nTotal: {len(rows)} lookups, {total_us:.1f} us/step")
  return "\n".join(lines)


def _build_configs(
    *,
    num_tables: int,
    num_univalent: int,
    vocab_cap: int,
    batch_size_override: int,
    dtype_name: str,
) -> Sequence[serving_fixtures.ServingTableConfig]:
  """Constructs synthetic table configs with an optional batch-size override."""
  dtype = jnp.bfloat16 if dtype_name == "bfloat16" else jnp.float32
  configs = serving_fixtures.synthetic_serving_tables(
      num_tables=num_tables,
      num_univalent=num_univalent,
      vocab_cap=vocab_cap,
      dtype=dtype,
  )
  if not batch_size_override:
    return configs
  return tuple(
      dataclasses.replace(config, batch_size=batch_size_override)
      for config in configs
  )


def main(argv: Sequence[str]) -> None:
  if len(argv) > 1:
    raise app.UsageError(f"Unexpected positional arguments: {argv[1:]}")
  configs = _build_configs(
      num_tables=_NUM_TABLES.value,
      num_univalent=_NUM_UNIVALENT.value,
      vocab_cap=_VOCAB_CAP.value,
      batch_size_override=_BATCH_SIZE.value,
      dtype_name=_DTYPE.value,
  )
  logging.info(
      "device=%s tables=%d bytes/step=%d",
      jax.devices()[0].device_kind,
      len(configs),
      serving_fixtures.total_lookup_bytes(configs),
  )
  rows = run_benchmark(
      configs,
      steps=_STEPS.value,
      warmup=_WARMUP.value,
      fused=_FUSED.value,
      pad=_PAD.value,
      check=_CHECK.value,
  )
  sys.stdout.write(f"{format_markdown(rows)}\n")


if __name__ == "__main__":
  app.run(main)
