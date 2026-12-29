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
"""Unit tests for RaggedLookupStrategy."""

from absl.testing import absltest
import jax.numpy as jnp
from jax_tpu_embedding.spax.nn import sharding
from jax_tpu_embedding.spax.nn import strategy
from jax_tpu_embedding.spax.optimizer import sgd
import numpy as np


class RaggedLookupStrategyTest(absltest.TestCase):

  def test_ragged_lookup_strategy_local(self):
    strat = strategy.RaggedLookupStrategy()
    table = jnp.array(
        [[10.0, 10.0], [20.0, 20.0], [30.0, 30.0], [40.0, 40.0]],
        dtype=jnp.float32,
    )
    values = jnp.array([0, 1, 2, 3], dtype=jnp.int32)
    row_splits = jnp.array([0, 1, 4], dtype=jnp.int32)
    prep = strat.prepare_forward(
        (values, row_splits), embedding_dim=2, dtype=table.dtype
    )

    # 1. Partition and sort
    ((ids, counts, offsets, ctx),) = strat.partition_and_sort_ids(
        [strategy.PartitionInput(strat, prep, 4, 1, sharding.ShardingMode.MOD)]
    )
    # 2. Scatter ids (1 shard = local)
    ((recv_ids, routing_info),) = strat.scatter_ids(
        [strategy.ScatterInput(strat, ids, counts, offsets, embedding_dim=2)]
    )
    # 3. Gather
    (gathered,) = strat.gather_vectors(
        [strategy.GatherInput(strat, table, recv_ids)]
    )
    # 4. Exchange
    (returned,) = strat.exchange_vectors(
        [strategy.ExchangeInput(strat, gathered, routing_info)]
    )
    # 5. Reduce
    (acts,) = strat.reduce_vectors(
        [strategy.ReduceInput(strat, returned, prep, ctx, "sum", table.dtype)]
    )

    # Sample 0 = row 0 = [10, 10]
    # Sample 1 = row 1 + row 2 + row 3 = [20+30+40, 20+30+40] = [90, 90]
    expected_acts = np.array([[10.0, 10.0], [90.0, 90.0]], dtype=np.float32)
    np.testing.assert_allclose(acts, expected_acts, rtol=1e-5)

  def test_backward_strategy_ragged_local(self):
    strat = strategy.RaggedLookupStrategy()
    table = jnp.array(
        [[10.0, 10.0], [20.0, 20.0], [30.0, 30.0], [40.0, 40.0]],
        dtype=jnp.float32,
    )
    values = jnp.array([0, 2, 1, 3], dtype=jnp.int32)
    row_splits = jnp.array([0, 2, 4], dtype=jnp.int32)
    grad_output = jnp.array([[1.0, 1.0], [2.0, 2.0]], dtype=jnp.float32)
    prep = strat.prepare_backward((values, row_splits))

    # Forward context
    ((ids, counts, offsets, ctx),) = strat.partition_and_sort_ids(
        [strategy.PartitionInput(strat, prep, 4, 1, sharding.ShardingMode.MOD)]
    )
    ((_, routing_info),) = strat.scatter_ids(
        [strategy.ScatterInput(strat, ids, counts, offsets, embedding_dim=2)]
    )

    # Backward Stage 5: local gradient reduction
    (grad_vectors,) = strat.local_gradient_reduction(
        [strategy.GradientInput(strat, grad_output, prep, ctx, combiner="sum")]
    )
    # Backward Stage 4: exchange gradients
    ((routed_grads, routed_indices),) = strat.exchange_gradient_vectors(
        [strategy.ExchangeInput(strat, grad_vectors, routing_info)]
    )

    opt = sgd.SGD(learning_rate=0.1)
    opt_state = opt.init(table)

    # Backward Stage 3: fused scatter and optimizer update
    ((new_table, _),) = strat.fused_scatter_and_optimizer_update([
        strategy.UpdateInput(
            strat, table, opt_state, routed_indices, routed_grads, opt
        )
    ])

    expected_table = np.array(
        [[9.9, 9.9], [19.8, 19.8], [29.9, 29.9], [39.8, 39.8]],
        dtype=np.float32,
    )
    np.testing.assert_allclose(new_table, expected_table, rtol=1e-5)

  def test_ragged_prepare_forward(self):
    strat = strategy.RaggedLookupStrategy()
    values = jnp.array([0, 1, 2, 3], dtype=jnp.int32)
    row_splits = jnp.array([0, 1, 4], dtype=jnp.int32)
    prep = strat.prepare_forward(
        (values, row_splits), embedding_dim=8, dtype=jnp.float32
    )

    self.assertIsInstance(prep, strategy.PreparedInputs)
    np.testing.assert_array_equal(
        prep.segment_ids, np.array([0, 1, 1, 1], dtype=np.int32)
    )
    self.assertIsNotNone(prep.init_buf)
    self.assertEqual(prep.init_buf.shape, (2, 8))


if __name__ == "__main__":
  absltest.main()
