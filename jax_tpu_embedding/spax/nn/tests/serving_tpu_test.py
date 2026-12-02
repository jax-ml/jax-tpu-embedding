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
"""Verifies end-to-end SPAX `lookup_serving` execution on TPU SparseCore.

Covers multivalent COO and CSR lookups, univalent gathers, float32 and bfloat16
tables, combiners (`sum`, `mean`, `sqrtn`), per-ID gains, tail padding,
large HBM activation buffers, and fused multi-table PyTree execution in a
single SparseCore computation.
"""

from typing import override

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from jax_tpu_embedding.spax import nn
from jax_tpu_embedding.spax import testing
from jax_tpu_embedding.spax.testing import serving_fixtures
import numpy as np

_JTU = testing.test_util
_PAD = serving_fixtures.PAD_VALUE


def _tolerance(dtype: jax.typing.DTypeLike) -> tuple[float, float]:
  """Returns `(rtol, atol)` tolerances against the float32 NumPy reference."""
  if jnp.dtype(dtype) == jnp.bfloat16:
    return 2e-2, 2e-2
  return 1e-5, 1e-6


def _entry_sparsecore_offloads(hlo_text: str) -> list[str]:
  """Returns SparseCore offload lines in the HLO ENTRY computation."""
  entry = hlo_text.split("\nENTRY ", maxsplit=1)[1].split("\n}", maxsplit=1)[0]
  return [
      line
      for line in entry.splitlines()
      if 'async_execution_thread="sparsecore"' in line
  ]


class ServingTpuTest(parameterized.TestCase):

  @override
  def setUp(self):
    super().setUp()
    if not (
        jax.devices()[0].device_kind == "TPU v5"
        or _JTU.is_device_tpu_at_least(6)
    ):
      self.skipTest("Does not have a SparseCore present.")
    self.mesh = Mesh(np.array(jax.devices()[:1]), axis_names=("i",))
    self.replicated = NamedSharding(self.mesh, P())

  def _put(self, table: np.ndarray, *arrays: np.ndarray | None):
    placed_table = jax.device_put(
        table, serving_fixtures.table_format(table.dtype, self.replicated)
    )
    placed_arrays = tuple(
        None if arr is None else jax.device_put(arr, self.replicated)
        for arr in arrays
    )
    return (placed_table, *placed_arrays)

  def _jit_replicated(self, fn, in_specs, out_specs=P()):
    return jax.jit(
        jax.shard_map(
            fn,
            mesh=self.mesh,
            in_specs=in_specs,
            out_specs=out_specs,
            check_vma=False,
        )
    )

  def _run(self, fn, *args):
    arg_specs = tuple(P() for _ in args)
    return self._jit_replicated(fn, arg_specs)(*args)

  @parameterized.product(
      dtype=[jnp.float32, jnp.bfloat16],
      dim=[8, 16, 64, 128],
      combiner=["sum", "mean", "sqrtn"],
      with_gains=[False, True],
  )
  def test_multivalent_padded_lookup(self, dtype, dim, combiner, with_gains):
    config = serving_fixtures.ServingTableConfig(
        name="multivalent_padded",
        vocab_size=4096,
        dim=dim,
        batch_size=128,
        max_valency=16,
        is_univalent=False,
        combiner=combiner,
        dtype=dtype,
    )
    table = serving_fixtures.make_table(config)
    query = serving_fixtures.make_query(config, with_gains=with_gains)
    expected = serving_fixtures.reference_lookup(
        table, query, batch_size=config.batch_size, combiner=combiner
    )

    def lookup_with_gains(tbl, gather_ids, scatter_ids, gains):
      return nn.lookup_serving(
          tbl,
          gather_ids,
          scatter_ids,
          gains,
          batch_size=config.batch_size,
          combiner=combiner,
          pad_value=_PAD,
      )

    def lookup_no_gains(tbl, gather_ids, scatter_ids):
      return lookup_with_gains(tbl, gather_ids, scatter_ids, None)

    args = self._put(table, query.gather_ids, query.scatter_ids, query.gains)
    if query.gains is None:
      acts = self._run(lookup_no_gains, *args[:3])
    else:
      acts = self._run(lookup_with_gains, *args)
    self.assertEqual(acts.shape, (config.batch_size, dim))
    rtol, atol = _tolerance(dtype)
    np.testing.assert_allclose(
        np.asarray(acts, dtype=np.float32), expected, rtol=rtol, atol=atol
    )

  @parameterized.product(
      dtype=[jnp.float32, jnp.bfloat16],
      dim=[8, 32, 128],
      padded=[False, True],
      with_gains=[False, True],
  )
  def test_univalent_gather(self, dtype, dim, padded, with_gains):
    config = serving_fixtures.ServingTableConfig(
        name="univalent_gather",
        vocab_size=2048,
        dim=dim,
        batch_size=256,
        max_valency=1,
        is_univalent=True,
        dtype=dtype,
    )
    table = serving_fixtures.make_table(config)
    query = serving_fixtures.make_query(config, with_gains=with_gains)
    gather_ids = query.gather_ids.copy()
    gains = None if query.gains is None else query.gains.copy()
    if padded:
      gather_ids[-16:] = _PAD
      if gains is not None:
        gains[-16:] = 0.0
    padded_query = serving_fixtures.ServingQuery(
        gather_ids=gather_ids,
        scatter_ids=None,
        gains=gains,
        row_lengths=None,
        row_splits=None,
    )
    expected = serving_fixtures.reference_lookup(
        table, padded_query, batch_size=config.batch_size
    )

    def lookup_with_gains(tbl, g_ids, gns):
      return nn.lookup_serving(
          tbl,
          g_ids,
          gains=gns,
          is_univalent=True,
          pad_value=_PAD if padded else None,
      )

    def lookup_no_gains(tbl, g_ids):
      return lookup_with_gains(tbl, g_ids, None)

    args = self._put(table, gather_ids, gains)
    if gains is None:
      acts = self._run(lookup_no_gains, *args[:2])
    else:
      acts = self._run(lookup_with_gains, *args)
    rtol, atol = _tolerance(dtype)
    np.testing.assert_allclose(
        np.asarray(acts, dtype=np.float32), expected, rtol=rtol, atol=atol
    )

  def test_host_row_lengths_match_device_counts(self):
    config = serving_fixtures.ServingTableConfig(
        name="row_lengths_parity",
        vocab_size=1024,
        dim=16,
        batch_size=64,
        max_valency=8,
        is_univalent=False,
        combiner="mean",
    )
    table = serving_fixtures.make_table(config)
    query = serving_fixtures.make_query(config)

    def lookup_with_lengths(tbl, gather_ids, scatter_ids, row_lengths):
      return nn.lookup_serving(
          tbl,
          gather_ids,
          scatter_ids,
          None,
          row_lengths,
          batch_size=config.batch_size,
          combiner="mean",
          pad_value=_PAD,
      )

    def lookup_device_counts(tbl, gather_ids, scatter_ids):
      return lookup_with_lengths(tbl, gather_ids, scatter_ids, None)

    args = self._put(
        table, query.gather_ids, query.scatter_ids, query.row_lengths
    )
    with_host = self._run(lookup_with_lengths, *args)
    on_device = self._run(lookup_device_counts, *args[:3])
    np.testing.assert_allclose(with_host, on_device, rtol=1e-6, atol=1e-6)

  @parameterized.product(
      combiner=["sum", "mean", "sqrtn"],
      use_row_splits=[False, True],
  )
  def test_csr_inputs_match_reference(self, combiner, use_row_splits):
    config = serving_fixtures.ServingTableConfig(
        name="csr_serving",
        vocab_size=2048,
        dim=32,
        batch_size=64,
        max_valency=8,
        is_univalent=False,
        combiner=combiner,
        dtype=jnp.float32,
    )
    table = serving_fixtures.make_table(config)
    query = serving_fixtures.make_query(config, with_gains=True)
    expected = serving_fixtures.reference_lookup(
        table, query, batch_size=config.batch_size, combiner=combiner
    )
    csr_meta = query.row_splits if use_row_splits else query.row_lengths

    def lookup_csr(tbl, gather_ids, gains, meta):
      if use_row_splits:
        return nn.lookup_serving(
            tbl,
            gather_ids,
            gains=gains,
            row_splits=meta,
            combiner=combiner,
            pad_value=_PAD,
        )
      return nn.lookup_serving(
          tbl,
          gather_ids,
          gains=gains,
          row_lengths=meta,
          combiner=combiner,
          pad_value=_PAD,
      )

    acts = self._run(
        lookup_csr, *self._put(table, query.gather_ids, query.gains, csr_meta)
    )
    np.testing.assert_allclose(
        np.asarray(acts, dtype=np.float32), expected, rtol=1e-5, atol=1e-5
    )

  def test_hbm_sorted_scatter_large_activation_buffer(self):
    # Large activation buffer (32768 x 128 float32 = 16 MiB) residing in HBM.
    config = serving_fixtures.ServingTableConfig(
        name="hbm_scatter",
        vocab_size=1024,
        dim=128,
        batch_size=32768,
        max_valency=2,
        is_univalent=False,
        combiner="mean",
        dtype=jnp.float32,
    )
    table = serving_fixtures.make_table(config)
    query = serving_fixtures.make_query(config, with_gains=True)
    expected = serving_fixtures.reference_lookup(
        table, query, batch_size=config.batch_size, combiner="mean"
    )

    def lookup_hbm(tbl, gather_ids, scatter_ids, gains):
      return nn.lookup_serving(
          tbl,
          gather_ids,
          scatter_ids,
          gains,
          batch_size=config.batch_size,
          combiner="mean",
          pad_value=_PAD,
      )

    acts = self._run(
        lookup_hbm,
        *self._put(table, query.gather_ids, query.scatter_ids, query.gains),
    )
    self.assertEqual(acts.shape, (config.batch_size, config.dim))
    np.testing.assert_allclose(
        np.asarray(acts, dtype=np.float32), expected, rtol=1e-5, atol=1e-5
    )

  def test_multi_table_fused_lookup_matches_reference(self):
    raw_configs = serving_fixtures.synthetic_serving_tables(
        num_tables=8, num_univalent=4, vocab_cap=2048, seed=7
    )
    # Mix float32 and bfloat16 tables with bounded valencies inside one call.
    configs = tuple(
        serving_fixtures.ServingTableConfig(
            name=config.name,
            vocab_size=config.vocab_size,
            dim=config.dim,
            batch_size=config.batch_size,
            max_valency=min(config.max_valency, 16),
            is_univalent=config.is_univalent,
            combiner=config.combiner,
            dtype=jnp.bfloat16 if i % 2 else jnp.float32,
        )
        for i, config in enumerate(raw_configs)
    )
    tables_np = tuple(
        serving_fixtures.make_table(config, seed=i)
        for i, config in enumerate(configs)
    )
    queries = tuple(
        serving_fixtures.make_query(config, seed=i, with_gains=(i % 2 == 1))
        for i, config in enumerate(configs)
    )

    tables = tuple(
        jax.device_put(
            tbl, serving_fixtures.table_format(tbl.dtype, self.replicated)
        )
        for tbl in tables_np
    )
    gather_ids = tuple(
        jax.device_put(query.gather_ids, self.replicated) for query in queries
    )
    scatter_ids = tuple(
        None
        if query.scatter_ids is None
        else jax.device_put(query.scatter_ids, self.replicated)
        for query in queries
    )
    gains = tuple(
        None
        if query.gains is None
        else jax.device_put(query.gains, self.replicated)
        for query in queries
    )

    batch_sizes = tuple(
        None if config.is_univalent else config.batch_size for config in configs
    )
    is_univalents = tuple(config.is_univalent for config in configs)
    combiners = tuple(config.combiner for config in configs)

    def multi_lookup(tbls, g_ids, s_ids, gns):
      return nn.lookup_serving(
          tbls,
          g_ids,
          scatter_ids=s_ids,
          gains=gns,
          batch_size=batch_sizes,
          is_univalent=is_univalents,
          combiner=combiners,
          pad_value=_PAD,
      )

    in_specs = (
        tuple(P() for _ in tables),
        tuple(P() for _ in gather_ids),
        tuple(None if s_id is None else P() for s_id in scatter_ids),
        tuple(None if gain is None else P() for gain in gains),
    )
    out_specs = tuple(P() for _ in tables)
    jitted = self._jit_replicated(multi_lookup, in_specs, out_specs)

    activations = jitted(tables, gather_ids, scatter_ids, gains)
    for config, table_np, query, actual in zip(
        configs, tables_np, queries, activations, strict=True
    ):
      expected = serving_fixtures.reference_lookup(
          table_np,
          query,
          batch_size=config.batch_size,
          combiner=config.combiner,
      )
      rtol, atol = _tolerance(config.dtype)
      np.testing.assert_allclose(
          np.asarray(actual, dtype=np.float32),
          expected,
          rtol=rtol,
          atol=atol,
          err_msg=f"Mismatch on table {config.name}",
      )

    compiled_text = (
        jitted.lower(tables, gather_ids, scatter_ids, gains).compile().as_text()
    )
    assert compiled_text is not None
    self.assertLen(_entry_sparsecore_offloads(compiled_text), 1)

  def test_fused_region_contains_single_sparsecore_call(self):
    config = serving_fixtures.ServingTableConfig(
        name="single_sc_region",
        vocab_size=1024,
        dim=32,
        batch_size=64,
        max_valency=8,
        is_univalent=False,
        combiner="mean",
    )
    table = serving_fixtures.make_table(config)
    query = serving_fixtures.make_query(config)

    def lookup_fn(tbl, gather_ids, scatter_ids):
      return nn.lookup_serving(
          tbl,
          gather_ids,
          scatter_ids,
          batch_size=config.batch_size,
          combiner="mean",
          pad_value=_PAD,
      )

    args = self._put(table, query.gather_ids, query.scatter_ids)
    lowered = self._jit_replicated(lookup_fn, (P(), P(), P())).lower(*args)
    hlo_text = lowered.as_text("hlo")
    self.assertIn("sc_gather", hlo_text)
    self.assertIn("sc_scatter", hlo_text)
    self.assertIn("indices_are_sorted=true", hlo_text)

    compiled_text = lowered.compile().as_text()
    assert compiled_text is not None
    self.assertLen(_entry_sparsecore_offloads(compiled_text), 1)


if __name__ == "__main__":
  absltest.main()
