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
"""Unit tests for DedupedCsrLookupStrategy."""

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax.numpy as jnp
from jax_tpu_embedding.spax import optimizer
from jax_tpu_embedding.spax.nn import sharding
from jax_tpu_embedding.spax.nn import strategy
from jax_tpu_embedding.spax.nn.strategy import csr
import numpy as np


class DedupedCsrLookupStrategyTest(parameterized.TestCase):

  def test_missing_local_batch_size_raises(self):
    strat = strategy.DedupedCsrLookupStrategy()
    row_ptrs = jnp.array([0, 2], dtype=jnp.int32)
    indices = jnp.array([0, 1, 1, 2], dtype=jnp.int32)
    segment_ids = jnp.array([0, 0, 1, 1], dtype=jnp.int32)
    gains = jnp.array([1.0, 1.0, 1.0, 1.0], dtype=jnp.float32)

    with self.assertRaisesRegex(
        ValueError, "local_batch_size must be specified"
    ):
      prep = strat.prepare_forward((row_ptrs, indices, segment_ids, gains))
      strat.partition_and_sort_ids([
          strategy.PartitionInput(
              strat, prep, 4, num_shards=2, mode=sharding.ShardingMode.MOD
          )
      ])

  def test_invalid_num_shards_raises(self):
    strat = strategy.DedupedCsrLookupStrategy(local_batch_size=2)
    row_ptrs = jnp.array([0], dtype=jnp.int32)
    indices = jnp.array([0, 1, 1, 2], dtype=jnp.int32)
    segment_ids = jnp.array([0, 0, 1, 1], dtype=jnp.int32)
    gains = jnp.array([1.0, 1.0, 1.0, 1.0], dtype=jnp.float32)
    prep = strat.prepare_forward((row_ptrs, indices, segment_ids, gains))

    with self.assertRaisesRegex(ValueError, "requires num_shards >= 1"):
      strat.partition_and_sort_ids([
          strategy.PartitionInput(
              strat, prep, 4, num_shards=0, mode=sharding.ShardingMode.MOD
          )
      ])

  @parameterized.named_parameters(
      (
          "missing_max_ids_per_device",
          dict(max_unique_ids_per_device=8),
          "max_ids_per_device must be specified",
      ),
      (
          "missing_max_unique_ids_per_device",
          dict(max_ids_per_device=8),
          "max_unique_ids_per_device must be specified",
      ),
  )
  def test_missing_device_limits_raises(self, limits, expected_regex):
    strat = strategy.DedupedCsrLookupStrategy(local_batch_size=2, **limits)
    row_ptrs = jnp.array([2, 4], dtype=jnp.int32)
    indices = jnp.array([0, 1, 1, 2], dtype=jnp.int32)
    segment_ids = jnp.array([0, 0, 1, 1], dtype=jnp.int32)
    gains = jnp.array([1.0, 1.0, 1.0, 1.0], dtype=jnp.float32)
    prep = strat.prepare_forward((row_ptrs, indices, segment_ids, gains))

    with self.assertRaisesRegex(ValueError, expected_regex):
      strat.partition_and_sort_ids([
          strategy.PartitionInput(
              strat, prep, 4, num_shards=2, mode=sharding.ShardingMode.MOD
          )
      ])

  @parameterized.named_parameters(
      ("rounds_up_to_8", 3, 8),
      ("rounds_up_to_16", 9, 16),
      ("already_aligned", 16, 16),
  )
  def test_max_unique_ids_rounds_up(self, max_unique_ids, expected):
    strat = strategy.DedupedCsrLookupStrategy(
        local_batch_size=2,
        max_ids_per_device=64,
        max_unique_ids_per_device=max_unique_ids,
    )
    self.assertEqual(strat._max_unique_ids(), expected)

  def test_csr_prepare_forward(self):
    strat = strategy.DedupedCsrLookupStrategy(local_batch_size=2)
    # `[num_shards]` exclusive end offsets into the ID buffer: shard 0 owns
    # ids[0:2] and shard 1 owns ids[8:10] (starting at round_up(2, 8) = 8).
    row_ptrs = jnp.array([2, 10], dtype=jnp.int32)
    indices = jnp.array([1, 2, 3, 4], dtype=jnp.int32)
    segment_ids = jnp.array([0, 0, 1, 1], dtype=jnp.int32)
    gains = jnp.array([1.0, 1.0, 1.0, 1.0], dtype=jnp.float32)
    prep = strat.prepare_forward(
        (row_ptrs, indices, segment_ids, gains),
        embedding_dim=16,
        dtype=jnp.float32,
    )

    self.assertIsInstance(prep, strategy.PreparedInputs)
    self.assertEqual(prep.indices, (row_ptrs, indices, segment_ids, gains))
    self.assertIsNotNone(prep.init_buf)
    self.assertEqual(prep.init_buf.shape, (2, 16))

  def test_pad_value_defaults_to_int32_max(self):
    strat = strategy.DedupedCsrLookupStrategy(local_batch_size=2)
    self.assertEqual(strat.pad_value, np.iinfo(np.int32).max)

  def test_fused_scatter_passes_pad_value_to_optimizer(self):
    strat = strategy.DedupedCsrLookupStrategy(local_batch_size=2, pad_value=99)
    opt = mock.create_autospec(optimizer.SGD, instance=True)
    opt.apply_sparse_update.return_value = ("table", "state")
    table = jnp.zeros((4, 8), dtype=jnp.float32)
    scatter_indices = jnp.array([0, 99], dtype=jnp.int32)
    grads = jnp.ones((2, 8), dtype=jnp.float32)

    (result,) = strat.fused_scatter_and_optimizer_update(
        [strategy.UpdateInput(strat, table, None, scatter_indices, grads, opt)]
    )
    self.assertEqual(result, ("table", "state"))
    opt.apply_sparse_update.assert_called_once_with(
        table, None, scatter_indices, grads, pad_value=99
    )

  @parameterized.named_parameters(
      # `INT32_MAX`'s low bits are all ones, so one extra bit suffices.
      ("int32_max", 31, np.iinfo(np.int32).max, 6),
      # Low bits of 64 are zeros, so all of its 7 bits are kept.
      ("small_pad", 31, 64, 7),
      # Low 6 bits of 127 are ones.
      ("small_pad_all_ones", 31, 127, 6),
  )
  def test_sort_key_bitwidth(self, max_key, pad_value, expected):
    self.assertEqual(csr._sort_key_bitwidth(max_key, pad_value), expected)

  def test_mark_row_boundaries(self):
    # Rows 1 and 2 end at the same position; row 3 ends at `num_positions`.
    row_ends = jnp.array([3, 8, 8, 16], dtype=jnp.int32)

    np.testing.assert_array_equal(
        csr._mark_row_boundaries(row_ends, 16),
        [0, 0, 0, 1, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0],
    )
    np.testing.assert_array_equal(
        csr._mark_row_boundaries(
            row_ends, 16, jnp.array([5, 1, 2, 7], dtype=jnp.int32)
        ),
        [0, 0, 0, 5, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0],
    )

  def test_is_not_pad_and_dense_rank(self):
    # Row 0 is [0, 3), row 1 is [8, 10), rows 2 and 3 are empty at 16.
    row_ptrs = jnp.array([3, 10, 16, 16], dtype=jnp.int32)

    is_not_pad, dense_rank = csr._is_not_pad_and_dense_rank(row_ptrs, 24)

    np.testing.assert_array_equal(
        is_not_pad,
        [True] * 3 + [False] * 5 + [True] * 2 + [False] * 6 + [True] * 8,
    )
    np.testing.assert_array_equal(
        dense_rank, [0, 1, 2] + [2] * 5 + [3, 4] + [4] * 6 + list(range(5, 13))
    )

  def test_fixed_window_reduce_duplicates(self):
    pad = np.iinfo(np.int32).max
    strat = strategy.DedupedCsrLookupStrategy(local_batch_size=2)
    # Row 0 is [0, 3), row 1 is [8, 19), row 2 is empty at 24 and row 3 is
    # [24, 26). Row 1 holds 9 distinct ids, more than one `ROW_ALIGN` granule.
    row_ptrs = jnp.array([3, 19, 24, 26, 32, 32, 32, 32], dtype=jnp.int32)
    indices_np = np.full((32,), pad, dtype=np.int32)
    indices_np[0:3] = [4, 4, 9]
    indices_np[8:19] = [1, 1, 5, 5, 6, 7, 8, 9, 10, 11, 12]
    indices_np[24:26] = [3, 3]

    send_ids, unique_row_sizes, uniques_mask = (
        strat._fixed_window_reduce_duplicates(
            row_ptrs, jnp.asarray(indices_np), num_unique_slots=32
        )
    )

    # The rows are packed back to back, each padded to `ROW_ALIGN`.
    expected_send_ids = np.full((32,), pad, dtype=np.int32)
    expected_send_ids[0:2] = [4, 9]
    expected_send_ids[8:17] = [1, 5, 6, 7, 8, 9, 10, 11, 12]
    expected_send_ids[24] = 3
    np.testing.assert_array_equal(send_ids, expected_send_ids)
    np.testing.assert_array_equal(unique_row_sizes, [2, 9, 0, 1, 0, 0, 0, 0])
    expected_uniques_mask = np.zeros((32,), dtype=np.int32)
    expected_uniques_mask[[0, 2, 8, 10, 12, 13, 14, 15, 16, 17, 18, 24]] = 1
    np.testing.assert_array_equal(uniques_mask, expected_uniques_mask)

  def test_fixed_window_reduce_duplicates_drops_ids_over_capacity(self):
    pad = np.iinfo(np.int32).max
    strat = strategy.DedupedCsrLookupStrategy(local_batch_size=2)
    # Row 0 holds 9 distinct ids and takes 16 padded slots, so row 1 does not
    # fit the 16 slots.
    row_ptrs = jnp.array([9, 18, 24, 24, 24, 24, 24, 24], dtype=jnp.int32)
    indices_np = np.full((24,), pad, dtype=np.int32)
    indices_np[0:9] = np.arange(9)
    indices_np[16:18] = [20, 21]

    send_ids, unique_row_sizes, _ = strat._fixed_window_reduce_duplicates(
        row_ptrs, jnp.asarray(indices_np), num_unique_slots=16
    )

    expected_send_ids = np.full((16,), pad, dtype=np.int32)
    expected_send_ids[0:9] = np.arange(9)
    np.testing.assert_array_equal(send_ids, expected_send_ids)
    np.testing.assert_array_equal(unique_row_sizes, [9, 2, 0, 0, 0, 0, 0, 0])


if __name__ == "__main__":
  absltest.main()
