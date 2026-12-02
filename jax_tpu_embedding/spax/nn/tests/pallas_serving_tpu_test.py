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
"""Verifies end-to-end `PallasServingLookupStrategy` execution on TPU SparseCore.

Covers single-table float32 and bfloat16 univalent/CSR lookups with combiners,
gains, and padding, multi-table PyTree lookups, and per-table mixing of
`ServingLookupStrategy` and `PallasServingLookupStrategy` within a single
SparseCore computation.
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
  return 1e-5, 1e-5


class PallasServingTpuTest(parameterized.TestCase):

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

  @parameterized.product(
      dtype=(jnp.float32, jnp.bfloat16),
      combiner=("sum", "mean", "sqrtn"),
      with_gains=(False, True),
  )
  def test_csr_lookup_matches_reference(self, dtype, combiner, with_gains):
    config = serving_fixtures.ServingTableConfig(
        name="pallas_csr",
        vocab_size=2048,
        dim=128,
        batch_size=64,
        max_valency=12,
        is_univalent=False,
        combiner=combiner,
        dtype=dtype,
    )
    table = serving_fixtures.make_table(config)
    query = serving_fixtures.make_query(config, with_gains=with_gains)
    expected = serving_fixtures.reference_lookup(
        table, query, batch_size=config.batch_size, combiner=combiner
    )
    strat = nn.strategy.PallasServingLookupStrategy(
        batch_size=config.batch_size, pad_value=_PAD
    )

    def _lookup_with_gains(tbl, gather_ids, gains, splits):
      return nn.lookup_serving(
          tbl,
          gather_ids,
          gains=gains,
          row_splits=splits,
          combiner=combiner,
          strategy=strat,
      )

    def _lookup_no_gains(tbl, gather_ids, splits):
      return _lookup_with_gains(tbl, gather_ids, None, splits)

    tbl, g_ids, gains, splits = self._put(
        table, query.gather_ids, query.gains, query.row_splits
    )
    if gains is None:
      acts = self._jit_replicated(_lookup_no_gains, (P(), P(), P()))(
          tbl, g_ids, splits
      )
    else:
      acts = self._jit_replicated(_lookup_with_gains, (P(), P(), P(), P()))(
          tbl, g_ids, gains, splits
      )
    rtol, atol = _tolerance(dtype)
    np.testing.assert_allclose(
        np.asarray(acts, dtype=np.float32), expected, rtol=rtol, atol=atol
    )

  @parameterized.parameters(jnp.float32, jnp.bfloat16)
  def test_univalent_lookup_matches_reference(self, dtype):
    config = serving_fixtures.ServingTableConfig(
        name="pallas_uni",
        vocab_size=1024,
        dim=128,
        batch_size=64,
        max_valency=1,
        is_univalent=True,
        combiner="sum",
        dtype=dtype,
    )
    table = serving_fixtures.make_table(config)
    query = serving_fixtures.make_query(config, with_gains=True)
    expected = serving_fixtures.reference_lookup(
        table, query, batch_size=config.batch_size, combiner="sum"
    )
    strat = nn.strategy.PallasServingLookupStrategy(
        is_univalent=True, pad_value=_PAD
    )

    def _lookup(tbl, gather_ids, gains):
      return nn.lookup_serving(tbl, gather_ids, gains=gains, strategy=strat)

    tbl, g_ids, gains = self._put(table, query.gather_ids, query.gains)
    acts = self._jit_replicated(_lookup, (P(), P(), P()))(tbl, g_ids, gains)
    self.assertEqual(acts.dtype, dtype)
    rtol, atol = _tolerance(dtype)
    np.testing.assert_allclose(
        np.asarray(acts, dtype=np.float32), expected, rtol=rtol, atol=atol
    )

  def test_mixed_spax_and_pallas_multi_table_single_offload(self):
    configs = (
        serving_fixtures.ServingTableConfig(
            name="spax_uni",
            vocab_size=1024,
            dim=128,
            batch_size=64,
            max_valency=1,
            is_univalent=True,
            combiner="sum",
            dtype=jnp.bfloat16,
        ),
        serving_fixtures.ServingTableConfig(
            name="pallas_csr_bf16",
            vocab_size=2048,
            dim=128,
            batch_size=64,
            max_valency=10,
            is_univalent=False,
            combiner="mean",
            dtype=jnp.bfloat16,
        ),
        serving_fixtures.ServingTableConfig(
            name="pallas_csr_f32",
            vocab_size=1024,
            dim=128,
            batch_size=64,
            max_valency=8,
            is_univalent=False,
            combiner="sqrtn",
            dtype=jnp.float32,
        ),
    )
    tables_np = tuple(serving_fixtures.make_table(c) for c in configs)
    queries = tuple(
        serving_fixtures.make_query(c, with_gains=(i == 1))
        for i, c in enumerate(configs)
    )
    tables = tuple(
        jax.device_put(
            t, serving_fixtures.table_format(t.dtype, self.replicated)
        )
        for t in tables_np
    )
    gather_ids = tuple(
        jax.device_put(q.gather_ids, self.replicated) for q in queries
    )
    gains = tuple(
        None if q.gains is None else jax.device_put(q.gains, self.replicated)
        for q in queries
    )
    splits = tuple(
        None
        if c.is_univalent
        else jax.device_put(q.row_splits, self.replicated)
        for c, q in zip(configs, queries, strict=True)
    )
    strategies = (
        nn.strategy.ServingLookupStrategy(is_univalent=True, pad_value=_PAD),
        nn.strategy.PallasServingLookupStrategy(pad_value=_PAD),
        nn.strategy.PallasServingLookupStrategy(pad_value=_PAD),
    )
    combiners = tuple(c.combiner for c in configs)

    def _mixed_lookup(tbls, g_ids, gs, r_splits):
      return nn.lookup_serving(
          tbls,
          g_ids,
          gains=gs,
          row_splits=r_splits,
          combiner=combiners,
          strategy=strategies,
      )

    in_specs = (
        tuple(P() for _ in tables),
        tuple(P() for _ in gather_ids),
        tuple(None if g is None else P() for g in gains),
        tuple(None if s is None else P() for s in splits),
    )
    out_specs = tuple(P() for _ in tables)
    jitted = self._jit_replicated(_mixed_lookup, in_specs, out_specs)
    lowered = jitted.lower(tables, gather_ids, gains, splits)
    compiled = lowered.compile()
    compiled_text = compiled.as_text()
    assert compiled_text is not None

    entry_hlo = compiled_text.split("\nENTRY ", maxsplit=1)[1].split(
        "\n}", maxsplit=1
    )[0]
    sc_offloads = [
        line
        for line in entry_hlo.splitlines()
        if 'async_execution_thread="sparsecore"' in line
    ]
    self.assertLen(sc_offloads, 1)
    self.assertIn("tpu_custom_call", compiled_text)

    activations = compiled(tables, gather_ids, gains, splits)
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


if __name__ == "__main__":
  absltest.main()
