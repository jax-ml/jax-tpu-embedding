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
"""Verifies `PallasServingLookupStrategy` parity, mixing, HLO placement, and export."""

from typing import Any, cast

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.export
import jax.numpy as jnp
from jax_tpu_embedding.spax import nn
from jax_tpu_embedding.spax.optimizer import sgd
import numpy as np


class PallasServingTest(parameterized.TestCase):

  @parameterized.product(
      combiner=("sum", "mean", "sqrtn"),
      dtype=(jnp.float32, jnp.bfloat16),
      batch_size=(1, 13),
  )
  def test_single_table_matches_serving_strategy(
      self, combiner: str, dtype: jax.typing.DTypeLike, batch_size: int
  ) -> None:
    rng = np.random.default_rng(31 + batch_size)
    table = jnp.asarray(rng.uniform(-1.0, 1.0, (32, 128)), dtype=dtype)
    uni_ids = jnp.asarray(rng.integers(0, 32, (batch_size,), dtype=np.int32))
    pallas_strategy = nn.strategy.PallasServingLookupStrategy()
    rtol, atol = (2e-2, 2e-2) if dtype == jnp.bfloat16 else (1e-5, 1e-5)

    uni_actual = jax.jit(
        lambda table, query_ids: nn.lookup_serving(
            table, query_ids, combiner=combiner, strategy=pallas_strategy
        )
    )(table, uni_ids)
    uni_expected = nn.lookup_serving(table, uni_ids, is_univalent=True)
    self.assertEqual(uni_actual.dtype, dtype)
    np.testing.assert_allclose(
        np.asarray(uni_actual, dtype=np.float32),
        np.asarray(uni_expected, dtype=np.float32),
        rtol=rtol,
        atol=atol,
    )

    lengths_np = np.asarray(
        [0 if i % 3 == 1 else (i % 4) + 1 for i in range(batch_size)],
        dtype=np.int32,
    )
    splits_np = np.concatenate([[0], np.cumsum(lengths_np, dtype=np.int32)])
    valid_ids = rng.integers(0, 32, (int(splits_np[-1]),), dtype=np.int32)
    splits = jnp.asarray(splits_np)
    lengths = jnp.asarray(lengths_np)
    padded_ids = jnp.asarray(
        np.concatenate([valid_ids, np.array([31, 0], dtype=np.int32)])
    )
    expected = nn.lookup_serving(
        table, jnp.asarray(valid_ids), row_splits=splits, combiner=combiner
    )
    actual_splits = jax.jit(
        lambda table, query_ids, row_splits: nn.lookup_serving(
            table,
            query_ids,
            row_splits=row_splits,
            combiner=combiner,
            strategy=nn.strategy.PallasServingLookupStrategy(
                batch_size=batch_size
            ),
        )
    )(table, padded_ids, splits)
    actual_lengths = jax.jit(
        lambda table, query_ids, row_lengths: nn.lookup_serving(
            table,
            query_ids,
            row_lengths=row_lengths,
            combiner=combiner,
            strategy=pallas_strategy,
        )
    )(table, padded_ids, lengths)
    self.assertEqual(actual_splits.dtype, jnp.float32)
    self.assertEqual(actual_lengths.dtype, jnp.float32)
    np.testing.assert_allclose(actual_splits, expected, rtol=rtol, atol=atol)
    np.testing.assert_allclose(actual_lengths, expected, rtol=rtol, atol=atol)

  @parameterized.product(
      combiner=("sum", "mean", "sqrtn"),
      oob_policy=("zero", "clamp"),
      dtype=(jnp.float32, jnp.bfloat16),
  )
  def test_gains_pad_value_and_oob_policy_match_serving_strategy(
      self, combiner: str, oob_policy: str, dtype: jax.typing.DTypeLike
  ) -> None:
    rng = np.random.default_rng(73)
    table = jnp.asarray(rng.uniform(-1.0, 1.0, (16, 128)), dtype=dtype)
    pad = -1
    ids = jnp.array([1, pad, -5, 22, 3, pad, 7, 9, pad], dtype=jnp.int32)
    gains = jnp.array(
        [0.5, 2.0, 1.5, 1.25, 0.75, 3.0, 2.0, 0.25, 4.0], dtype=jnp.float32
    )
    splits = jnp.array([0, 4, 6, 8], dtype=jnp.int32)
    rtol, atol = (2e-2, 2e-2) if dtype == jnp.bfloat16 else (1e-5, 1e-5)

    pallas_out = jax.jit(
        lambda table, query_ids, gains, row_splits: nn.lookup_serving(
            table,
            query_ids,
            gains=gains,
            row_splits=row_splits,
            combiner=combiner,
            strategy=nn.strategy.PallasServingLookupStrategy(
                pad_value=pad, oob_policy=oob_policy
            ),
        )
    )(table, ids, gains, splits)
    # Match ServingLookupStrategy's tail-padding contract on the active prefix.
    expected = nn.lookup_serving(
        table,
        ids[:8],
        gains=gains[:8],
        row_splits=splits,
        combiner=combiner,
        pad_value=pad,
        oob_policy=oob_policy,
    )
    np.testing.assert_allclose(pallas_out, expected, rtol=rtol, atol=atol)

    uni_pallas = jax.jit(
        lambda table, query_ids, gains: nn.lookup_serving(
            table,
            query_ids,
            gains=gains,
            strategy=nn.strategy.PallasServingLookupStrategy(
                is_univalent=True, pad_value=pad, oob_policy=oob_policy
            ),
        )
    )(table, ids, gains)
    uni_expected = nn.lookup_serving(
        table,
        ids,
        gains=gains,
        is_univalent=True,
        pad_value=pad,
        oob_policy=oob_policy,
    )
    self.assertEqual(uni_pallas.dtype, dtype)
    np.testing.assert_allclose(
        np.asarray(uni_pallas, dtype=np.float32),
        np.asarray(uni_expected, dtype=np.float32),
        rtol=rtol,
        atol=atol,
    )

  def test_multi_table_pytree_and_mixed_strategies(self) -> None:
    rng = np.random.default_rng(19)
    tables = {
        "uni": jnp.asarray(
            rng.uniform(-1.0, 1.0, (24, 128)), dtype=jnp.bfloat16
        ),
        "csr": jnp.asarray(
            rng.uniform(-1.0, 1.0, (32, 128)), dtype=jnp.float32
        ),
    }
    ids = {
        "uni": jnp.array([0, 3, -1, 5], dtype=jnp.int32),
        "csr": jnp.array([1, 2, -1, 4, 5, 6, -1], dtype=jnp.int32),
    }
    gains = {
        "uni": None,
        "csr": jnp.array(
            [1.0, 0.5, 9.0, 2.0, 1.5, 0.25, 0.0], dtype=jnp.float32
        ),
    }
    splits = {
        "uni": None,
        "csr": jnp.array([0, 3, 3, 6, 6], dtype=jnp.int32),
    }

    # Broadcast a single Pallas strategy across heterogeneous tables.
    all_pallas = jax.jit(
        lambda tables, query_ids, gains, row_splits: nn.lookup_serving(
            tables,
            query_ids,
            gains=gains,
            row_splits=row_splits,
            combiner={"uni": "sum", "csr": "mean"},
            strategy=nn.strategy.PallasServingLookupStrategy(pad_value=-1),
        )
    )(tables, ids, gains, splits)

    # Mix plain SPAX ServingLookupStrategy on the univalent table with
    # PallasServingLookupStrategy on the CSR table in a single call.
    mixed = jax.jit(
        lambda tables, query_ids, gains, row_splits: nn.lookup_serving(
            tables,
            query_ids,
            gains=gains,
            row_splits=row_splits,
            combiner={"uni": "sum", "csr": "mean"},
            strategy={
                "uni": nn.strategy.ServingLookupStrategy(
                    is_univalent=True, pad_value=-1
                ),
                "csr": nn.strategy.PallasServingLookupStrategy(pad_value=-1),
            },
        )
    )(tables, ids, gains, splits)

    ref_uni = nn.lookup_serving(
        tables["uni"], ids["uni"], is_univalent=True, pad_value=-1
    )
    ref_csr = nn.lookup_serving(
        tables["csr"],
        ids["csr"][:6],
        gains=gains["csr"][:6],
        row_splits=splits["csr"],
        combiner="mean",
        pad_value=-1,
    )
    for result in (all_pallas, mixed):
      np.testing.assert_allclose(
          np.asarray(result["uni"], dtype=np.float32),
          np.asarray(ref_uni, dtype=np.float32),
          rtol=2e-2,
          atol=2e-2,
      )
      np.testing.assert_allclose(result["csr"], ref_csr, rtol=1e-5, atol=1e-5)

  def test_lookup_returns_residuals_and_places_in_tpu_embedding_region(
      self,
  ) -> None:
    table = jnp.ones((32, 128), dtype=jnp.float32)
    ids = jnp.array([1, 2, 3, 4], dtype=jnp.int32)
    splits = jnp.array([0, 2, 4], dtype=jnp.int32)
    strat = nn.strategy.PallasServingLookupStrategy()

    def _fn(tbl, q_ids, q_splits):
      return nn.lookup(
          tbl,
          (q_ids, None, None, None, q_splits),
          combiner="mean",
          strategy=strat,
      )

    acts, residuals = jax.jit(_fn)(table, ids, splits)
    self.assertEqual(acts.shape, (2, 128))
    self.assertLen(residuals, 3)
    self.assertIsNone(residuals[0].init_buf)
    self.assertIsNone(residuals[1])

    lowered_hlo = jax.jit(_fn).lower(table, ids, splits).as_text("hlo")
    self.assertIn('compute_type="tpu_embedding"', lowered_hlo)
    self.assertIn('inlineable="false"', lowered_hlo)

  def test_multi_platform_export_cpu_and_tpu(self) -> None:
    if jax.__version_info__ < (0, 12, 0):
      self.skipTest(
          "SparseCore Pallas async_copy(sem=None) requires jax >= 0.12.0."
      )
    table = jnp.ones((32, 128), dtype=jnp.bfloat16)
    ids = jnp.arange(16, dtype=jnp.int32)
    splits = jnp.arange(0, 17, dtype=jnp.int32)
    strat = nn.strategy.PallasServingLookupStrategy(pad_value=-1)

    @jax.jit
    def _serving_fn(tbl, q_ids, q_splits):
      return nn.lookup_serving(
          tbl, q_ids, row_splits=q_splits, combiner="mean", strategy=strat
      )

    exported = jax.export.export(_serving_fn, platforms=("cpu", "tpu"))(
        jax.ShapeDtypeStruct(table.shape, table.dtype),
        jax.ShapeDtypeStruct(ids.shape, ids.dtype),
        jax.ShapeDtypeStruct(splits.shape, splits.dtype),
    )
    mlir_text = exported.mlir_module()
    self.assertIn("tpu_embedding", mlir_text)
    self.assertIn("tpu_custom_call", mlir_text)

    out = exported.call(table, ids, splits)
    np.testing.assert_allclose(
        np.asarray(out), np.ones((16, 128), dtype=np.float32), rtol=2e-2
    )

  def test_invalid_inputs_and_backward_raise_errors(self) -> None:
    table = jnp.zeros((8, 128), dtype=jnp.float32)
    ids = jnp.array([0, 1], dtype=jnp.int32)
    strat = nn.strategy.PallasServingLookupStrategy()

    with self.assertRaisesRegex(ValueError, "scatter_ids"):
      nn.lookup_serving(
          table,
          ids,
          scatter_ids=jnp.array([0, 0], dtype=jnp.int32),
          strategy=strat,
      )
    with self.assertRaisesRegex(ValueError, "mutually exclusive"):
      nn.lookup_serving(
          table,
          ids,
          row_splits=jnp.array([0, 1, 2], dtype=jnp.int32),
          row_lengths=jnp.array([1, 1], dtype=jnp.int32),
          strategy=strat,
      )
    with self.assertRaisesRegex(ValueError, "is_univalent"):
      nn.lookup_serving(
          table,
          ids,
          row_splits=jnp.array([0, 2], dtype=jnp.int32),
          strategy=nn.strategy.PallasServingLookupStrategy(is_univalent=True),
      )
    with self.assertRaisesRegex(ValueError, "batch_size"):
      nn.lookup_serving(
          table,
          ids,
          strategy=nn.strategy.PallasServingLookupStrategy(batch_size=5),
      )
    with self.assertRaisesRegex(ValueError, "vocab_size"):
      nn.lookup_serving(
          table,
          ids,
          strategy=nn.strategy.PallasServingLookupStrategy(vocab_size=16),
      )
    with self.assertRaisesRegex(ValueError, "sharded"):
      prep = strat.prepare_forward(ids)
      strat.partition_and_sort_ids(
          [nn.strategy.PartitionInput(strat, prep, num_shards=2)]
      )
    with self.assertRaises(NotImplementedError):
      nn.apply_and_update(
          table,
          sgd.SGD(0.1).init(table),
          indices=ids,
          grad_output=jnp.ones((2, 128), dtype=jnp.float32),
          optimizer=sgd.SGD(0.1),
          strategy=strat,
      )

  def test_constructor_validation(self) -> None:
    with self.assertRaisesRegex(ValueError, "batch_size"):
      nn.strategy.PallasServingLookupStrategy(batch_size=-1)
    with self.assertRaisesRegex(ValueError, "batch_size"):
      nn.strategy.PallasServingLookupStrategy(batch_size=True)
    with self.assertRaisesRegex(TypeError, "is_univalent"):
      nn.strategy.PallasServingLookupStrategy(is_univalent=cast(Any, 1))
    with self.assertRaisesRegex(ValueError, "pad_value"):
      nn.strategy.PallasServingLookupStrategy(pad_value=False)
    with self.assertRaisesRegex(ValueError, "vocab_size"):
      nn.strategy.PallasServingLookupStrategy(vocab_size=0)
    with self.assertRaisesRegex(ValueError, "OobPolicy"):
      nn.strategy.PallasServingLookupStrategy(oob_policy="raise")


if __name__ == "__main__":
  absltest.main()
