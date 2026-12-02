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
"""Verifies synthetic serving table fixtures, queries, and the NumPy reference."""

from absl.testing import absltest
from absl.testing import parameterized
import jax.numpy as jnp
from jax_tpu_embedding.spax import nn
from jax_tpu_embedding.spax.testing import serving_fixtures
import numpy as np

_PAD = serving_fixtures.PAD_VALUE


class ServingFixturesTest(parameterized.TestCase):

  def test_synthetic_serving_tables_shape_statistics(self):
    configs = serving_fixtures.synthetic_serving_tables()
    self.assertLen(configs, 64)
    self.assertEqual(sum(config.is_univalent for config in configs), 32)
    self.assertLen({config.name for config in configs}, 64)
    for config in configs:
      self.assertIn(config.dim, (8, 16, 32, 64))
      self.assertBetween(config.batch_size, 64, 512)
      self.assertBetween(config.vocab_size, 1024, 1 << 20)
      if config.is_univalent:
        self.assertEqual(config.max_valency, 1)
        self.assertEqual(config.num_ids, config.batch_size)
      else:
        self.assertBetween(config.max_valency, 1, 256)
        self.assertEqual(config.num_ids, config.batch_size * config.max_valency)
    multivalent = [config for config in configs if not config.is_univalent]
    self.assertGreater(
        sum(config.combiner == "mean" for config in multivalent),
        len(multivalent) // 2,
    )
    # Deterministic given the same seed.
    self.assertEqual(configs, serving_fixtures.synthetic_serving_tables())
    self.assertLess(
        serving_fixtures.total_lookup_bytes(configs[:1]),
        serving_fixtures.total_lookup_bytes(configs),
    )

  def test_synthetic_serving_tables_rejects_invalid_univalent_count(self):
    with self.assertRaisesRegex(ValueError, "num_univalent must be in"):
      serving_fixtures.synthetic_serving_tables(num_tables=4, num_univalent=5)

  def test_make_query_is_tail_padded_and_consistent(self):
    config = serving_fixtures.ServingTableConfig(
        name="multi_sample",
        vocab_size=100,
        dim=8,
        batch_size=16,
        max_valency=4,
        is_univalent=False,
        combiner="mean",
    )
    query = serving_fixtures.make_query(config, with_gains=True)
    self.assertIsNotNone(query.scatter_ids)
    self.assertIsNotNone(query.gains)
    self.assertIsNotNone(query.row_lengths)
    self.assertIsNotNone(query.row_splits)
    if (
        query.scatter_ids is None
        or query.gains is None
        or query.row_lengths is None
        or query.row_splits is None
    ):
      self.fail("Expected multivalent query fields to be populated.")

    self.assertEqual(query.gather_ids.shape, (config.num_ids,))
    self.assertEqual(query.scatter_ids.shape, (config.num_ids,))
    self.assertEqual(query.row_splits.shape, (config.batch_size + 1,))
    total = int(query.row_lengths.sum())
    self.assertTrue(np.all(query.gather_ids[:total] < 100))
    self.assertTrue(np.all(query.gather_ids[total:] == _PAD))
    self.assertTrue(np.all(query.scatter_ids[total:] == _PAD))
    self.assertTrue(np.all(query.gains[total:] == 0.0))
    # Sample-major layout: scatter IDs are non-decreasing in the valid prefix.
    self.assertTrue(np.all(np.diff(query.scatter_ids[:total]) >= 0))
    np.testing.assert_array_equal(
        np.bincount(query.scatter_ids[:total], minlength=16),
        query.row_lengths,
    )
    np.testing.assert_array_equal(
        np.diff(query.row_splits),
        query.row_lengths,
    )
    self.assertEqual(int(query.row_splits[0]), 0)
    self.assertEqual(int(query.row_splits[-1]), total)

  @parameterized.product(
      is_univalent=[False, True],
      combiner=["sum", "mean", "sqrtn"],
      with_gains=[False, True],
      dtype=[jnp.float32, jnp.bfloat16],
  )
  def test_reference_matches_lookup_serving(
      self, is_univalent, combiner, with_gains, dtype
  ):
    if is_univalent and combiner != "sum":
      self.skipTest("Combiners are the identity for univalent lookups.")
    config = serving_fixtures.ServingTableConfig(
        name="ref_table",
        vocab_size=256,
        dim=16,
        batch_size=32,
        max_valency=8,
        is_univalent=is_univalent,
        combiner=combiner,
        dtype=dtype,
    )
    table = serving_fixtures.make_table(config)
    query = serving_fixtures.make_query(config, with_gains=with_gains)
    expected = serving_fixtures.reference_lookup(
        table, query, batch_size=config.batch_size, combiner=combiner
    )
    acts = nn.lookup_serving(
        jnp.asarray(table),
        jnp.asarray(query.gather_ids),
        None if query.scatter_ids is None else jnp.asarray(query.scatter_ids),
        None if query.gains is None else jnp.asarray(query.gains),
        batch_size=config.batch_size,
        is_univalent=is_univalent,
        combiner=combiner,
        pad_value=_PAD,
    )
    tol = 2e-2 if jnp.dtype(dtype) == jnp.bfloat16 else 1e-5
    np.testing.assert_allclose(
        np.asarray(acts, dtype=np.float32), expected, rtol=tol, atol=tol
    )

  @parameterized.product(
      combiner=["sum", "mean", "sqrtn"],
      use_row_splits=[False, True],
  )
  def test_reference_matches_csr_lookup_serving(self, combiner, use_row_splits):
    config = serving_fixtures.ServingTableConfig(
        name="csr_ref_table",
        vocab_size=256,
        dim=16,
        batch_size=32,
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
    acts = nn.lookup_serving(
        jnp.asarray(table),
        jnp.asarray(query.gather_ids),
        gains=None if query.gains is None else jnp.asarray(query.gains),
        row_lengths=(
            None
            if use_row_splits or query.row_lengths is None
            else jnp.asarray(query.row_lengths)
        ),
        row_splits=(
            jnp.asarray(query.row_splits)
            if use_row_splits and query.row_splits is not None
            else None
        ),
        combiner=combiner,
        pad_value=_PAD,
    )
    np.testing.assert_allclose(
        np.asarray(acts, dtype=np.float32), expected, rtol=1e-5, atol=1e-5
    )


if __name__ == "__main__":
  absltest.main()
