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
"""Unit tests for SPAX sharding and mesh utilities."""

from typing import Any, cast, override

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec
from jax_tpu_embedding.spax import optimizer
from jax_tpu_embedding.spax.nn import sharding
import numpy as np

# pylint: disable=protected-access

_TABLE_SHAPE = (16, 8)


class ShardingTest(parameterized.TestCase):

  def test_partition_indices_mod(self):
    ids = jnp.array([0, 1, 2, 3, 4, 5, 6, 7], dtype=jnp.int32)
    target_shards, local_ids = sharding._partition_indices(
        ids, vocab_size=8, num_shards=4, mode=sharding.ShardingMode.MOD
    )
    np.testing.assert_array_equal(target_shards, [0, 1, 2, 3, 0, 1, 2, 3])
    np.testing.assert_array_equal(local_ids, [0, 0, 0, 0, 1, 1, 1, 1])

  def test_partition_indices_div(self):
    ids = jnp.array([0, 1, 2, 3, 4, 5, 6, 7], dtype=jnp.int32)
    target_shards, local_ids = sharding._partition_indices(
        ids, vocab_size=8, num_shards=4, mode=sharding.ShardingMode.DIV
    )
    np.testing.assert_array_equal(target_shards, [0, 0, 1, 1, 2, 2, 3, 3])
    np.testing.assert_array_equal(local_ids, [0, 1, 0, 1, 0, 1, 0, 1])

  def test_partition_indices_indivisible_vocab_raises(self):
    ids = jnp.array([0, 1, 2], dtype=jnp.int32)
    with self.assertRaises(ValueError):
      sharding._partition_indices(ids, vocab_size=10, num_shards=4)

  def test_partition_and_sort_ids_mod(self):
    # IDs: 0 (shard 0, loc 0), 3 (shard 1, loc 1), 2 (shard 0, loc 1), 1 (shard
    # 1, loc 0)
    ids = jnp.array([0, 3, 2, 1], dtype=jnp.int32)
    sorted_local_ids, send_counts, send_offsets, sort_idx = (
        sharding.partition_and_sort_ids(
            ids, vocab_size=4, num_shards=2, mode=sharding.ShardingMode.MOD
        )
    )
    # Target shards: [0, 1, 0, 1]. Sorted order indices: [0, 2, 1, 3]
    # Local IDs: [0, 1, 1, 0] -> sorted local IDs: [0, 1, 1, 0] (shard 0 gets 0,
    # 2; shard 1 gets 3, 1)
    np.testing.assert_array_equal(sort_idx, [0, 2, 1, 3])
    np.testing.assert_array_equal(sorted_local_ids, [0, 1, 1, 0])
    np.testing.assert_array_equal(send_counts, [2, 2])
    np.testing.assert_array_equal(send_offsets, [0, 2])

  def test_partition_and_sort_ids_single_shard(self):
    ids = jnp.array([[10, 20], [30, 40]], dtype=jnp.int32)
    sorted_local_ids, send_counts, send_offsets, sort_idx = (
        sharding.partition_and_sort_ids(ids, num_shards=1)
    )
    self.assertIsNone(sort_idx)
    np.testing.assert_array_equal(sorted_local_ids, [10, 20, 30, 40])
    np.testing.assert_array_equal(send_counts, [4])
    np.testing.assert_array_equal(send_offsets, [0])

  def test_round_up(self):
    self.assertEqual(sharding.round_up(0, 8), 0)
    self.assertEqual(sharding.round_up(3, 8), 8)
    self.assertEqual(sharding.round_up(8, 8), 8)
    self.assertEqual(sharding.round_up(5, 1), 5)
    np.testing.assert_array_equal(
        sharding.round_up(np.array([0, 1, 8, 9], dtype=np.int32), 8),
        np.array([0, 8, 8, 16], dtype=np.int32),
    )
    np.testing.assert_array_equal(
        sharding.round_up(jnp.array([0, 1, 8, 9], dtype=jnp.int32), 8),
        np.array([0, 8, 8, 16], dtype=np.int32),
    )

  def test_resolve_mesh_context_none(self):
    vocab_axis, replicate_axes, input_spec = sharding.resolve_mesh_context(
        None, None
    )
    self.assertIsNone(vocab_axis)
    self.assertEqual(replicate_axes, ())
    self.assertEqual(input_spec, PartitionSpec())

  def test_resolve_mesh_context_replicated(self):
    class FakeMesh:
      axis_names = ("i",)
      shape = {"i": 2}

    mesh = FakeMesh()
    vocab_axis, replicate_axes, input_spec = sharding.resolve_mesh_context(
        cast(Any, mesh), PartitionSpec()
    )
    self.assertIsNone(vocab_axis)
    self.assertEqual(replicate_axes, ("i",))
    self.assertEqual(input_spec, PartitionSpec())

  def test_get_opt_state_spec_sgd_has_no_state(self):
    self.assertIsNone(
        sharding.get_opt_state_spec(
            optimizer.SGD(),
            jnp.zeros(_TABLE_SHAPE),
            PartitionSpec("shard", None),
        )
    )

  def test_get_opt_state_spec_adam(self):
    table_spec = PartitionSpec("shard", None)
    opt_spec = sharding.get_opt_state_spec(
        optimizer.Adam(), jnp.zeros(_TABLE_SHAPE), table_spec
    )
    self.assertEqual(opt_spec.m, table_spec)
    self.assertEqual(opt_spec.v, table_spec)
    self.assertEqual(opt_spec.count, PartitionSpec())
    self.assertEqual(opt_spec.step_size, PartitionSpec())
    self.assertEqual(opt_spec.scaled_eps, PartitionSpec())

  @parameterized.named_parameters(
      ("rectangular_table", _TABLE_SHAPE),
      # `[V, D]` and `[D, D]` leaves have the same shape when V == D.
      ("square_table", (8, 8)),
  )
  def test_get_opt_state_spec_classifies_leaves_by_allocation(
      self, table_shape
  ):
    table_spec = PartitionSpec("shard", "model")
    opt_spec = sharding.get_opt_state_spec(
        _AllLeafKindsOptimizer(), jnp.zeros(table_shape), table_spec
    )
    self.assertEqual(
        opt_spec,
        {
            "slot": table_spec,
            "row": PartitionSpec("shard"),
            "row_gram": PartitionSpec("shard", None),
            "preconditioner": PartitionSpec(),
            "count": PartitionSpec(),
        },
    )

  def test_get_opt_state_spec_replicated_table(self):
    opt_spec = sharding.get_opt_state_spec(
        _AllLeafKindsOptimizer(), jnp.zeros(_TABLE_SHAPE), PartitionSpec()
    )
    self.assertEqual(
        opt_spec,
        {
            "slot": PartitionSpec(),
            "row": PartitionSpec(),
            "row_gram": PartitionSpec(),
            "preconditioner": PartitionSpec(),
            "count": PartitionSpec(),
        },
    )


class _AllLeafKindsOptimizer(optimizer.SGD):
  """Optimizer whose state has every leaf kind `get_opt_state_spec` handles."""

  @override
  def init(self, param: jax.Array) -> Any:
    vocab_size, embedding_dim = param.shape
    return {
        "slot": jnp.zeros_like(param),
        "row": jnp.zeros((vocab_size,)),
        "row_gram": jnp.zeros((vocab_size, vocab_size)),
        "preconditioner": jnp.zeros((embedding_dim, embedding_dim)),
        "count": None,
    }

  @override
  def prepare_step(self, state: Any) -> Any:
    return {**state, "count": jnp.zeros([], jnp.int32)}


if __name__ == "__main__":
  absltest.main()
