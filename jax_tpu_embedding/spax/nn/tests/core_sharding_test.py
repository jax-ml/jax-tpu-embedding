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
"""Tests for `nn.lookup` / `nn.apply_and_update` sharding resolution.

These run on a 4-device CPU mesh so that the per-table sharding plumbing
(broadcast rules, `shard_map` spec construction, replica reductions) is
exercised without TPU hardware. Sharded dense lookups communicate through
`ragged_all_to_all`, which XLA:CPU cannot execute, so sharded cases are
checked at trace time (where sharding resolution and `shard_map` spec
validation happen) and only replicated cases run end to end.
"""

from typing import override

from absl.testing import absltest
import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
from jax_tpu_embedding.sparsecore.lib.nn import quantization_spec
from jax_tpu_embedding.spax import nn
from jax_tpu_embedding.spax import optimizer
import numpy as np


def setUpModule():
  jax.config.update("jax_num_cpu_devices", 4)


class CoreShardingTest(absltest.TestCase):

  @override
  def setUp(self):
    super().setUp()
    self.mesh = jax.sharding.Mesh(
        np.asarray(jax.devices()).reshape(2, 2), ("replicate", "shard")
    )
    # 8 rows split evenly over the 2 "shard" devices; 4 samples split evenly
    # over all 4 devices.
    self.table = jnp.arange(32, dtype=jnp.float32).reshape(8, 4)
    self.indices = jnp.array([[0, 1], [2, 3], [4, 5], [6, 7]], dtype=jnp.int32)
    self.grad_output = jnp.ones((4, 4), dtype=jnp.float32)
    self.optimizer = optimizer.SGD(learning_rate=0.1)
    # Every row is looked up exactly once with a unit gradient, so SGD with
    # learning rate 0.1 subtracts 0.1 from every row.
    self.expected_table = self.table - 0.1

  def test_lookup_single_entry_dict_with_per_table_sharding(self):
    # A one-entry dict must keep its per-table sharding dict instead of having
    # the whole dict broadcast as the spec of its only table.
    acts, _ = jax.eval_shape(
        lambda t, i: nn.lookup(t, i, mesh=self.mesh, sharding={"t1": "shard"}),
        {"t1": self.table},
        {"t1": self.indices},
    )
    self.assertEqual(acts["t1"].shape, (4, 4))

  def test_lookup_tuple_of_tables_with_broadcast_sharding(self):
    # A tuple of tables with a broadcast `str` sharding must not be mistaken
    # for a single multi-axis sharding spec when building `shard_map` specs.
    acts, _ = jax.eval_shape(
        lambda t, i: nn.lookup(t, i, mesh=self.mesh, sharding="shard"),
        (self.table, self.table),
        (self.indices, self.indices),
    )
    self.assertEqual(jax.tree.map(lambda x: x.shape, acts), ((4, 4), (4, 4)))

  def test_lookup_tuple_of_tables_with_per_table_sharding(self):
    acts, _ = jax.eval_shape(
        lambda t, i: nn.lookup(
            t, i, mesh=self.mesh, sharding=("shard", P(None, None))
        ),
        (self.table, self.table),
        (self.indices, self.indices),
    )
    self.assertEqual(jax.tree.map(lambda x: x.shape, acts), ((4, 4), (4, 4)))

  def test_lookup_and_apply_and_update_with_residuals_sharded(self):
    opt_state = self.optimizer.init(self.table)

    def _step(table, opt_state, grad_output, indices):
      _, residuals = nn.lookup(table, indices, mesh=self.mesh, sharding="shard")
      return nn.apply_and_update(
          table,
          opt_state,
          grad_output=grad_output,
          residuals=residuals,
          optimizer=self.optimizer,
          mesh=self.mesh,
          sharding="shard",
      )

    new_table, _ = jax.eval_shape(
        _step, self.table, opt_state, self.grad_output, self.indices
    )
    self.assertEqual(new_table.shape, (8, 4))

  def test_apply_and_update_replicated_table_with_mesh(self):
    # A replicated table under a mesh runs with global semantics: no mesh axis
    # is bound, so no replica reduction may be emitted.
    new_table, _ = nn.apply_and_update(
        self.table,
        self.optimizer.init(self.table),
        grad_output=self.grad_output,
        indices=self.indices,
        optimizer=self.optimizer,
        mesh=self.mesh,
        sharding=P(None, None),
    )
    np.testing.assert_allclose(new_table, self.expected_table, rtol=1e-6)

  def test_apply_and_update_replicated_table_inside_caller_shard_map(self):
    # Inside the caller's `shard_map` the replicated table's gradient rows are
    # summed positionally across all mesh axes, i.e. replicas looking up the
    # same ids contribute partial gradients. Each device holds a quarter of the
    # gradient here, so the reduction restores the full update.
    def _step(table, opt_state, grad_output, indices):
      return nn.apply_and_update(
          table,
          opt_state,
          grad_output=grad_output,
          indices=indices,
          optimizer=self.optimizer,
          mesh=self.mesh,
          sharding=P(None, None),
      )

    new_table, _ = jax.shard_map(
        _step,
        mesh=self.mesh,
        in_specs=(P(None, None), P(), P(None, None), P(None, None)),
        out_specs=(P(None, None), P()),
        check_vma=False,
    )(
        self.table,
        self.optimizer.init(self.table),
        self.grad_output / self.mesh.size,
        self.indices,
    )
    np.testing.assert_allclose(new_table, self.expected_table, rtol=1e-6)

  def test_apply_and_update_mixed_sharded_and_replicated_tables(self):
    # One sharded and one replicated table share a single `shard_map`; the
    # replicated table's gradient must be reduced across the mesh axes bound
    # by that `shard_map`.
    tables = {"sharded": self.table, "replicated": self.table}
    opt_states = jax.tree.map(self.optimizer.init, tables)

    def _step(tables, opt_states, grad_outputs, indices):
      return nn.apply_and_update(
          tables,
          opt_states,
          grad_output=grad_outputs,
          indices=indices,
          optimizer=self.optimizer,
          mesh=self.mesh,
          sharding={"sharded": "shard", "replicated": P(None, None)},
      )

    lowered = jax.jit(_step).lower(
        tables,
        opt_states,
        jax.tree.map(lambda _: self.grad_output, tables),
        jax.tree.map(lambda _: self.indices, tables),
    )
    new_tables, _ = lowered.out_info
    self.assertEqual(
        jax.tree.map(lambda x: x.shape, new_tables),
        {"sharded": (8, 4), "replicated": (8, 4)},
    )
    self.assertIn("all-reduce", lowered.as_text("hlo"))

  def test_lookup_sharded_with_per_table_quantization_config(self):
    tables = {
        "fixed": self.table,
        "absmax": self.table,
        "plain": self.table,
    }
    indices = {
        "fixed": self.indices,
        "absmax": self.indices,
        "plain": self.indices,
    }
    qconfigs = {
        "fixed": quantization_spec.FixedQuantizationConfig(
            min_value=-5.0, max_value=5.0, num_buckets=256
        ),
        "absmax": quantization_spec.AbsmaxQuantizationConfig(num_buckets=256),
        "plain": None,
    }
    lowered = jax.jit(
        lambda t, i: nn.lookup(
            t, i, mesh=self.mesh, sharding="shard", quantization_config=qconfigs
        )[0]
    ).lower(tables, indices)
    hlo_text = lowered.as_text("hlo")
    self.assertIn("floor(", hlo_text)
    self.assertIn("clamp(", hlo_text)
    self.assertIn("reduce(", hlo_text)
    self.assertIn("ragged-all-to-all", hlo_text)

  def test_collectives_disable_spmem_bounce_buffer_frontend_attr(self):
    meta = jnp.ones((4, 2), dtype=jnp.int32)
    hlo_default = (
        jax.jit(
            jax.shard_map(
                lambda m: nn.collectives.all_to_all_metadata_sc(
                    m[0], sharded_axis="shard"
                )[None, :],
                mesh=self.mesh,
                in_specs=P("shard", None),
                out_specs=P("shard", None),
            )
        )
        .lower(meta)
        .as_text("hlo")
    )
    hlo_disabled = (
        jax.jit(
            jax.shard_map(
                lambda m: nn.collectives.all_to_all_metadata_sc(
                    m[0],
                    sharded_axis="shard",
                    disable_spmem_bounce_buffer=True,
                )[None, :],
                mesh=self.mesh,
                in_specs=P("shard", None),
                out_specs=P("shard", None),
            )
        )
        .lower(meta)
        .as_text("hlo")
    )
    self.assertNotIn("_xla_sc_disable_spmem_bounce_buffer", hlo_default)
    self.assertIn('_xla_sc_disable_spmem_bounce_buffer="true"', hlo_disabled)


if __name__ == "__main__":
  absltest.main()
