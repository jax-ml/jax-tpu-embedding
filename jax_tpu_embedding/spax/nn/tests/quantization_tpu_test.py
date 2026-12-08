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
"""Verifies sharded SparseCore simulated quantization and fusion on TPU."""

from typing import override

from absl.testing import absltest
import jax
from jax.experimental import layout
from jax.sharding import Mesh
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from jax_tpu_embedding.sparsecore.lib.nn import quantization_spec
from jax_tpu_embedding.spax import nn
from jax_tpu_embedding.spax import optimizer
from jax_tpu_embedding.spax import testing
from jax_tpu_embedding.spax.examples.sharded import toy_model_sharded_sparse_map_row
import numpy as np

_COMPILER_OPTIONS = {
    "xla_tpu_sc_enable_collectives_in_tpu_embedding": True,
    "xla_tpu_debug_disable_sparse_core_all_to_all_spmem_bounce_buffer": True,
}


def _mod_sharded_physical_table(
    logical_table: np.ndarray, num_devices: int
) -> np.ndarray:
  """Lays out `logical_table` in MOD-sharded physical rows (8-aligned)."""
  vocab_size, dim = logical_table.shape
  local_vocab_size = max(8, ((vocab_size + 7) // 8) * 8)
  phys_table = np.zeros((num_devices * local_vocab_size, dim), dtype=np.float32)
  for coord in range(vocab_size):
    phys_row = (coord % num_devices) * local_vocab_size + (coord // num_devices)
    phys_table[phys_row] = logical_table[coord]
  return phys_table


class QuantizationTpuTest(absltest.TestCase):

  @override
  def setUp(self):
    super().setUp()
    if not testing.test_util.has_sparsecore():
      self.skipTest("Does not have a SparseCore present.")

  def test_sharded_mixed_quantization_forward_and_update(self):
    num_devices = len(jax.devices())
    if num_devices <= 1:
      self.skipTest("Sharded CSR test requires at least 2 devices.")

    vocab_size, dim = 32, 8
    mesh = Mesh(np.array(jax.devices()).reshape(-1, 1), axis_names=("i", "j"))
    sc_layout = layout.Layout(major_to_minor=(0, 1), tiling=((8,),))
    table_format = layout.Format(sc_layout, NamedSharding(mesh, P("i", None)))
    input_sharding = NamedSharding(mesh, P("i"))
    grad_sharding = NamedSharding(mesh, P("i", None))

    row_id_table = np.broadcast_to(
        np.arange(vocab_size, dtype=np.float32)[:, None], (vocab_size, dim)
    ).copy()
    fixed_table = row_id_table + np.array(
        [0.0, 0.25, 0.5, 0.75, 0.0, 0.25, 0.5, 0.75], dtype=np.float32
    )
    fixed_expected_table = np.minimum(
        row_id_table
        + np.array([0.0, 4.0, 9.0, 13.0, 0.0, 4.0, 9.0, 13.0], dtype=np.float32)
        / np.float32(17.0),
        np.float32(15.0),
    )
    rows = np.arange(1, vocab_size + 1, dtype=np.float32)[:, None]
    absmax_table = (
        rows
        * np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 1.0], dtype=np.float32)
        / np.float32(7.0)
    )
    absmax_expected_table = (
        rows
        * np.array(
            [18.0, 36.0, 54.0, 73.0, 91.0, 109.0, 127.0, 18.0],
            dtype=np.float32,
        )
        / np.float32(127.0)
    )

    specs = {
        "fixed": (
            fixed_table,
            fixed_expected_table,
            quantization_spec.FixedQuantizationConfig(
                min_value=0.0, max_value=15.0, num_buckets=256
            ),
        ),
        "absmax": (
            absmax_table,
            absmax_expected_table,
            quantization_spec.AbsmaxQuantizationConfig(num_buckets=256),
        ),
        "none": (row_id_table, row_id_table, None),
    }

    local_batch, valency = 8, 2
    local_ids = np.stack(
        [np.arange(local_batch), np.arange(local_batch) + 16], axis=-1
    ).astype(np.int32)
    batch_size = local_batch * num_devices
    inputs_np = np.tile(local_ids, (num_devices, 1))
    gains_2d = np.ones_like(inputs_np, dtype=np.float32)
    segment_ids_2d = np.repeat(np.arange(batch_size), valency).reshape(
        inputs_np.shape
    )
    row_ptrs_np, indices_np, segment_ids_np, gains_np = (
        toy_model_sharded_sparse_map_row.prepare_csr_data_host(
            inputs_np, segment_ids_2d, gains_2d, num_devices
        )
    )
    csr_input = (
        jax.device_put(row_ptrs_np, input_sharding),
        jax.device_put(indices_np, input_sharding),
        jax.device_put(segment_ids_np, input_sharding),
        jax.device_put(gains_np, input_sharding),
    )
    strategy = nn.strategy.DedupedCsrLookupStrategy(
        local_batch_size=local_batch,
        max_ids_per_device=local_batch * valency,
        max_unique_ids_per_device=local_batch * valency,
    )

    phys_tables = {
        k: _mod_sharded_physical_table(tbl, num_devices)
        for k, (tbl, _, _) in specs.items()
    }
    tables_dev = {
        k: jax.device_put(pt, table_format) for k, pt in phys_tables.items()
    }
    csr_dev = dict.fromkeys(specs, csr_input)
    quant_configs = {k: qcfg for k, (_, _, qcfg) in specs.items()}
    rng = np.random.default_rng(0)
    grads_np = {
        k: rng.uniform(-0.1, 0.1, size=(batch_size, dim)).astype(np.float32)
        for k in specs
    }
    grads_dev = {
        k: jax.device_put(g, grad_sharding) for k, g in grads_np.items()
    }
    opt = optimizer.SGD(1.0)
    opt_states = jax.tree.map(opt.init, tables_dev)

    @jax.jit(compiler_options=_COMPILER_OPTIONS)
    def run_fwd(tables, csrs):
      return nn.lookup(
          tables,
          csrs,
          mesh=mesh,
          sharding="i",
          strategy=strategy,
          quantization_config=quant_configs,
      )

    @jax.jit(compiler_options=_COMPILER_OPTIONS)
    def run_bwd(tables, states, grads, residuals):
      return nn.apply_and_update(
          tables,
          states,
          grad_output=grads,
          residuals=residuals,
          optimizer=opt,
          mesh=mesh,
          sharding="i",
          strategy=strategy,
      )

    fwd_hlo = run_fwd.lower(tables_dev, csr_dev).compile().as_text()
    if fwd_hlo is None:
      self.fail("Expected compiled forward HLO.")
    self.assertLen(testing.test_util.entry_sparsecore_offloads(fwd_hlo), 1)
    acts_dev, residuals = run_fwd(tables_dev, csr_dev)

    bwd_hlo = (
        run_bwd.lower(tables_dev, opt_states, grads_dev, residuals)
        .compile()
        .as_text()
    )
    if bwd_hlo is None:
      self.fail("Expected compiled backward HLO.")
    self.assertLen(testing.test_util.entry_sparsecore_offloads(bwd_hlo), 1)
    new_tables_dev, _ = run_bwd(tables_dev, opt_states, grads_dev, residuals)

    for name, (logical_tbl, q_tbl, qcfg) in specs.items():
      actual_acts = jax.device_get(acts_dev[name])
      expected_acts = q_tbl[inputs_np[:, 0]] + q_tbl[inputs_np[:, 1]]
      unquant_acts = logical_tbl[inputs_np[:, 0]] + logical_tbl[inputs_np[:, 1]]
      np.testing.assert_allclose(
          actual_acts, expected_acts, rtol=1e-5, atol=1e-5
      )
      if qcfg is not None:
        self.assertFalse(np.allclose(actual_acts, unquant_acts, atol=1e-3))

      local_vocab = phys_tables[name].shape[0] // num_devices
      grad_table = np.zeros_like(phys_tables[name])
      for s in range(batch_size):
        for coord in inputs_np[s]:
          phys_row = (int(coord) % num_devices) * local_vocab + (
              int(coord) // num_devices
          )
          grad_table[phys_row] += grads_np[name][s]
      np.testing.assert_allclose(
          jax.device_get(new_tables_dev[name]),
          phys_tables[name] - grad_table,
          rtol=1e-5,
          atol=1e-5,
      )


if __name__ == "__main__":
  absltest.main()
