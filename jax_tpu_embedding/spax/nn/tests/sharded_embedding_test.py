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
"""Tests for sharded embedding lookup API."""

import math
from typing import Sequence

from absl.testing import absltest
import jax
from jax.experimental import layout
import jax.numpy as jnp
from jax_tpu_embedding.spax import nn
from jax_tpu_embedding.spax import optimizer
import numpy as np
import optax


def sort_indices_for_hybrid_mesh(
    indices: np.ndarray,
    vocab_size: int,
    replicate_size: int,
    shard_size: int,
) -> np.ndarray:
  """Sorts indices locally within each mesh block on the host (CPU)."""
  batch_size, valency = indices.shape
  num_blocks = replicate_size * shard_size
  block_size = batch_size // num_blocks

  # Reshape to expose the blocks that will go to each device
  blocks = indices.reshape(num_blocks, block_size, valency)

  # Target shard size of the embedding table (vocab split across shard_size)
  table_shard_size = vocab_size // shard_size

  sorted_blocks = []
  for block in blocks:
    flat = block.ravel()
    target_shards = flat // table_shard_size
    sort_idx = np.argsort(target_shards)
    sorted_flat = flat[sort_idx]
    sorted_blocks.append(sorted_flat.reshape(block.shape))

  # Reconstruct global array on CPU
  return np.stack(sorted_blocks).reshape(indices.shape)


class ShardedLookupTest(absltest.TestCase):

  def _run_lookup_test(
      self,
      mesh_shape: dict[str, int],
      table_sharding_axes: str | Sequence[str],
      combiner: str,
      vocab_size=1000,
      embedding_dim=128,
      indices_shape=(512, 4),
      opt_factory=None,
      num_tables: int = 1,
      use_residuals: bool = True,
  ):
    if num_tables not in (1, 2):
      raise ValueError(f"num_tables must be 1 or 2, got {num_tables}.")
    num_devices = math.prod(mesh_shape.values())
    if isinstance(table_sharding_axes, str):
      table_shard_axes_list = [table_sharding_axes]
    else:
      table_shard_axes_list = list(table_sharding_axes)
    table_shard_size = math.prod(mesh_shape[ax] for ax in table_shard_axes_list)
    replicate_size = num_devices // table_shard_size

    assert indices_shape[0] % num_devices == 0, (
        f"Batch dim {indices_shape[0]} must be divisible by num_devices"
        f" {num_devices}"
    )
    valency = indices_shape[-1]

    # 1. Initialize data on host (CPU)
    rng = np.random.default_rng(0)
    global_table_np = rng.uniform(
        -0.1, 0.1, size=(vocab_size, embedding_dim)
    ).astype(np.float32)
    num_indices = math.prod(indices_shape)
    if num_indices <= vocab_size:
      raw_indices_np = rng.choice(
          vocab_size, size=indices_shape, replace=False
      ).astype(np.int32)
    else:
      raw_indices_np = rng.integers(
          0, vocab_size, size=indices_shape, dtype=np.int32
      )

    # Sort indices locally for the mesh blocks on host
    lookup_indices_np = sort_indices_for_hybrid_mesh(
        raw_indices_np, vocab_size, replicate_size, table_shard_size
    )

    # 2. Reference Lookup (Global, on CPU backend)
    cpu_device = jax.devices("cpu")[0]
    global_table_cpu = jax.device_put(global_table_np, cpu_device)
    lookup_indices_cpu = jax.device_put(lookup_indices_np, cpu_device)
    target_shape = indices_shape[:-1] + (embedding_dim,)
    target_cpu = jax.device_put(
        jnp.ones(target_shape, dtype=jnp.float32), cpu_device
    )

    @jax.jit(backend="cpu")
    def ref_lookup_fn(table, indices):
      gathered = table[indices]
      if combiner == "sum":
        return jnp.sum(gathered, axis=-2)
      elif combiner == "mean":
        return jnp.mean(gathered, axis=-2)
      elif combiner == "sqrtn":
        return jnp.sum(gathered, axis=-2) / math.sqrt(valency)
      else:
        raise ValueError(f"Unknown combiner: {combiner}")

    ref_acts = ref_lookup_fn(global_table_cpu, lookup_indices_cpu)

    # We configure the optimizer
    learning_rate = 0.1
    if opt_factory is None:
      ref_optimizer = optax.sgd(learning_rate=learning_rate)
      tpu_optimizer = optimizer.SGD(learning_rate=learning_rate)
    else:
      ref_optimizer, tpu_optimizer = opt_factory(learning_rate)

    @jax.jit(backend="cpu")
    def run_ref_bwd_and_update(table, indices, target):
      def loss_fn(tbl):
        acts = ref_lookup_fn(tbl, indices)
        return jnp.mean(jnp.square(acts - target))

      loss, grads = jax.value_and_grad(loss_fn)(table)
      opt_state = ref_optimizer.init(table)
      updates, _ = ref_optimizer.update(grads, opt_state, table)
      new_table = optax.apply_updates(table, updates)
      return loss, grads, new_table

    ref_loss, _, ref_new_table = run_ref_bwd_and_update(
        global_table_cpu, lookup_indices_cpu, target_cpu
    )

    # 3. Sharded Lookup on TPU Mesh
    assert (
        len(jax.devices()) >= num_devices
    ), f"Need at least {num_devices} devices, got {len(jax.devices())}"
    device_dims = tuple(mesh_shape.values())
    devices = np.array(jax.devices()[:num_devices]).reshape(device_dims)
    mesh_axes = tuple(mesh_shape.keys())
    mesh = jax.sharding.Mesh(devices, axis_names=mesh_axes)
    sc_layout = layout.Layout(major_to_minor=(0, 1), tiling=((8,),))

    table_spec = jax.sharding.PartitionSpec(table_sharding_axes, None)
    table_sharding = layout.Format(
        sc_layout,
        jax.sharding.NamedSharding(mesh, table_spec),
    )
    indices_spec = jax.sharding.PartitionSpec(
        mesh_axes, *([None] * (len(indices_shape) - 1))
    )
    indices_sharding = jax.sharding.NamedSharding(mesh, indices_spec)

    target_spec = jax.sharding.PartitionSpec(
        mesh_axes, *([None] * (len(target_shape) - 1))
    )
    target_sharding = jax.sharding.NamedSharding(mesh, target_spec)

    sharded_table = jax.device_put(global_table_np, table_sharding)
    sharded_indices = jax.device_put(lookup_indices_np, indices_sharding)
    sharded_target = jax.device_put(
        np.ones(target_shape, dtype=np.float32), target_sharding
    )  # same sharding as acts

    # Compile options for TPU
    compiler_options = {
        "xla_tpu_sc_enable_collectives_in_tpu_embedding": True,
        "xla_tpu_debug_disable_sparse_core_all_to_all_spmem_bounce_buffer": (
            True
        ),
    }

    # TPU forward pass (returns activations and residuals)
    @jax.jit(compiler_options=compiler_options)
    def run_sharded_forward(tables_arg, indices_arg):
      return nn.lookup(
          tables_arg,
          indices_arg,
          mesh=mesh,
          sharding=table_sharding_axes,
          combiner=combiner,
          sharding_mode="div",
      )

    if num_tables > 1:
      extra_table_np = rng.uniform(
          -0.1, 0.1, size=(vocab_size, embedding_dim // 2)
      ).astype(np.float32)
      extra_raw = rng.integers(
          0, vocab_size, size=indices_shape, dtype=np.int32
      )
      extra_indices_np = sort_indices_for_hybrid_mesh(
          extra_raw, vocab_size, replicate_size, table_shard_size
      )
      extra_target_shape = indices_shape[:-1] + (embedding_dim // 2,)
      extra_ref_acts = ref_lookup_fn(
          jax.device_put(extra_table_np, cpu_device),
          jax.device_put(extra_indices_np, cpu_device),
      )
      extra_ref_loss, _, extra_ref_new_table = run_ref_bwd_and_update(
          jax.device_put(extra_table_np, cpu_device),
          jax.device_put(extra_indices_np, cpu_device),
          jax.device_put(
              jnp.ones(extra_target_shape, dtype=jnp.float32), cpu_device
          ),
      )
      extra_table = jax.device_put(extra_table_np, table_sharding)
      extra_indices = jax.device_put(extra_indices_np, indices_sharding)
      extra_sharded_target = jax.device_put(
          np.ones(extra_target_shape, dtype=np.float32), target_sharding
      )
      fwd_tables = (sharded_table, extra_table)
      fwd_indices = (sharded_indices, extra_indices)
      expected_acts = (ref_acts, extra_ref_acts)
      expected_loss = ref_loss + extra_ref_loss
      expected_tables = (ref_new_table, extra_ref_new_table)
    else:
      extra_sharded_target = None
      fwd_tables = sharded_table
      fwd_indices = sharded_indices
      expected_acts = (ref_acts,)
      expected_loss = ref_loss
      expected_tables = (ref_new_table,)

    fwd_compiled_hlo = (
        run_sharded_forward.lower(fwd_tables, fwd_indices).compile().as_text()
    )
    self.assertIsNotNone(fwd_compiled_hlo)
    if fwd_compiled_hlo is None:
      self.fail("Expected compiled forward HLO.")
    self.assertIn('async_execution_thread="sparsecore"', fwd_compiled_hlo)
    self.assertEqual(fwd_compiled_hlo.count("OFFLOAD_EMBEDDING"), 1)
    for tag in ("OFFLOAD_COLLECTIVE", "OFFLOAD_SORT", "OFFLOAD_GATHER"):
      self.assertNotIn(tag, fwd_compiled_hlo)

    sharded_acts, sharded_residuals = run_sharded_forward(
        fwd_tables, fwd_indices
    )

    # Compare forward activations
    acts_list = sharded_acts if num_tables > 1 else (sharded_acts,)
    for actual, expected in zip(acts_list, expected_acts, strict=True):
      np.testing.assert_allclose(
          jax.device_get(actual),
          jax.device_get(expected),
          rtol=1e-5,
          atol=1e-5,
      )

    # TPU backward pass (computes grad_acts w.r.t activations)
    def tpu_loss_fn(acts):
      if num_tables > 1:
        return jnp.mean(jnp.square(acts[0] - sharded_target)) + jnp.mean(
            jnp.square(acts[1] - extra_sharded_target)
        )
      return jnp.mean(jnp.square(acts - sharded_target))

    # We can use jax.grad because acts and target are regular sharded arrays,
    # and tpu_loss_fn is standard JAX code.
    @jax.jit(compiler_options=compiler_options)
    def run_tpu_loss_grad(acts):
      return jax.value_and_grad(tpu_loss_fn)(acts)

    sharded_loss, grad_acts = run_tpu_loss_grad(sharded_acts)

    # Compare loss
    np.testing.assert_allclose(
        jax.device_get(sharded_loss),
        jax.device_get(expected_loss),
        rtol=1e-5,
        atol=1e-5,
    )

    # TPU backward routing and optimizer update using apply_and_update
    tpu_opt_state = tpu_optimizer.init(sharded_table)

    @jax.jit(compiler_options=compiler_options)
    def run_sharded_backward_and_update(
        tables_arg, opt_states_arg, grads_arg, indices_arg, residuals
    ):
      return nn.apply_and_update(
          tables_arg,
          opt_states_arg,
          grad_output=grads_arg,
          indices=indices_arg if not use_residuals else None,
          residuals=residuals if use_residuals else None,
          optimizer=tpu_optimizer,
          mesh=mesh,
          sharding=table_sharding_axes,
          combiner=combiner,
          sharding_mode="div",
      )

    bwd_opt_states = (
        tuple(tpu_optimizer.init(t) for t in fwd_tables)
        if num_tables > 1
        else tpu_opt_state
    )

    bwd_compiled_hlo = (
        run_sharded_backward_and_update.lower(
            fwd_tables,
            bwd_opt_states,
            grad_acts,
            fwd_indices,
            sharded_residuals,
        )
        .compile()
        .as_text()
    )
    self.assertIsNotNone(bwd_compiled_hlo)
    if bwd_compiled_hlo is None:
      self.fail("Expected compiled backward HLO.")
    self.assertIn('async_execution_thread="sparsecore"', bwd_compiled_hlo)
    self.assertEqual(bwd_compiled_hlo.count("OFFLOAD_EMBEDDING"), 1)
    for tag in ("OFFLOAD_COLLECTIVE", "OFFLOAD_SORT", "OFFLOAD_GATHER"):
      self.assertNotIn(tag, bwd_compiled_hlo)

    new_sharded_table, _ = run_sharded_backward_and_update(
        fwd_tables,
        bwd_opt_states,
        grad_acts,
        fwd_indices,
        sharded_residuals,
    )

    # Compare updated table
    new_tables_list = (
        new_sharded_table if num_tables > 1 else (new_sharded_table,)
    )
    for actual, expected in zip(new_tables_list, expected_tables, strict=True):
      np.testing.assert_allclose(
          jax.device_get(actual),
          jax.device_get(expected),
          rtol=1e-4,
          atol=1e-4,
      )

  def test_sharded_multi_table_1x4(self):
    self._run_lookup_test(
        mesh_shape={"replicate": 1, "shard": 4},
        table_sharding_axes="shard",
        combiner="sum",
        vocab_size=1024,
        num_tables=2,
    )

  def test_sharded_recompute_backward_1x4(self):
    self._run_lookup_test(
        mesh_shape={"replicate": 1, "shard": 4},
        table_sharding_axes="shard",
        combiner="sum",
        use_residuals=False,
    )

  def test_sharded_ragged_lookup_1x4(self):
    num_devices = 4
    if len(jax.devices()) < num_devices:
      self.skipTest(f"Need at least {num_devices} devices.")
    vocab_size, embedding_dim = 1024, 128
    local_batch_size, valency = 128, 4
    batch_size = local_batch_size * num_devices

    rng = np.random.default_rng(7)
    global_table_np = rng.uniform(
        -0.1, 0.1, size=(vocab_size, embedding_dim)
    ).astype(np.float32)
    raw_indices_np = rng.integers(
        0, vocab_size, size=(batch_size, valency), dtype=np.int32
    )
    values_np = raw_indices_np.reshape(-1)
    local_splits = np.arange(
        0, local_batch_size * valency + 1, valency, dtype=np.int32
    )
    row_splits_np = np.tile(local_splits, num_devices)

    cpu_device = jax.devices("cpu")[0]
    table_cpu = jax.device_put(global_table_np, cpu_device)
    indices_cpu = jax.device_put(raw_indices_np, cpu_device)
    target_cpu = jax.device_put(
        jnp.ones((batch_size, embedding_dim), dtype=jnp.float32), cpu_device
    )
    ref_opt = optax.sgd(learning_rate=0.1)

    @jax.jit(backend="cpu")
    def run_ref(table):
      def loss_fn(table_param):
        acts = jnp.mean(table_param[indices_cpu], axis=-2)
        return jnp.mean(jnp.square(acts - target_cpu))

      acts = jnp.mean(table[indices_cpu], axis=-2)
      _, grads = jax.value_and_grad(loss_fn)(table)
      updates, _ = ref_opt.update(grads, ref_opt.init(table), table)
      return acts, optax.apply_updates(table, updates)

    ref_acts, ref_new_table = run_ref(table_cpu)

    devices = np.array(jax.devices()[:num_devices]).reshape(1, 4)
    mesh = jax.sharding.Mesh(devices, axis_names=("replicate", "shard"))
    sc_layout = layout.Layout(major_to_minor=(0, 1), tiling=((8,),))
    table_sharding = layout.Format(
        sc_layout,
        jax.sharding.NamedSharding(
            mesh, jax.sharding.PartitionSpec("shard", None)
        ),
    )
    sharding_1d = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec(("replicate", "shard"))
    )
    sharding_2d = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec(("replicate", "shard"), None)
    )

    sharded_table = jax.device_put(global_table_np, table_sharding)
    sharded_values = jax.device_put(values_np, sharding_1d)
    sharded_splits = jax.device_put(row_splits_np, sharding_1d)
    sharded_target = jax.device_put(
        np.ones((batch_size, embedding_dim), dtype=np.float32), sharding_2d
    )

    tpu_opt = optimizer.SGD(learning_rate=0.1)
    tpu_opt_state = tpu_opt.init(sharded_table)
    strat = nn.strategy.RaggedLookupStrategy()
    compiler_options = {
        "xla_tpu_sc_enable_collectives_in_tpu_embedding": True,
        "xla_tpu_debug_disable_sparse_core_all_to_all_spmem_bounce_buffer": (
            True
        ),
    }

    @jax.jit(compiler_options=compiler_options)
    def run_fwd(table, values, splits):
      return nn.lookup(
          table,
          (values, splits),
          mesh=mesh,
          sharding="shard",
          strategy=strat,
          combiner="mean",
          sharding_mode="div",
      )

    @jax.jit(compiler_options=compiler_options)
    def run_bwd(table, opt_state, grad_output, residuals):
      return nn.apply_and_update(
          table,
          opt_state,
          grad_output=grad_output,
          residuals=residuals,
          optimizer=tpu_opt,
          mesh=mesh,
          sharding="shard",
          strategy=strat,
          combiner="mean",
          sharding_mode="div",
      )

    fwd_hlo = (
        run_fwd.lower(sharded_table, sharded_values, sharded_splits)
        .compile()
        .as_text()
    )
    self.assertIsNotNone(fwd_hlo)
    if fwd_hlo is None:
      self.fail("Expected compiled forward HLO.")
    self.assertIn('async_execution_thread="sparsecore"', fwd_hlo)
    self.assertEqual(fwd_hlo.count("OFFLOAD_EMBEDDING"), 1)

    sharded_acts, sharded_residuals = run_fwd(
        sharded_table, sharded_values, sharded_splits
    )
    np.testing.assert_allclose(
        jax.device_get(sharded_acts),
        jax.device_get(ref_acts),
        rtol=1e-5,
        atol=1e-5,
    )

    @jax.jit(compiler_options=compiler_options)
    def compute_grads(acts):
      return jax.grad(lambda act: jnp.mean(jnp.square(act - sharded_target)))(
          acts
      )

    grad_acts = compute_grads(sharded_acts)
    bwd_hlo = (
        run_bwd.lower(
            sharded_table, tpu_opt_state, grad_acts, sharded_residuals
        )
        .compile()
        .as_text()
    )
    self.assertIsNotNone(bwd_hlo)
    if bwd_hlo is None:
      self.fail("Expected compiled backward HLO.")
    self.assertIn('async_execution_thread="sparsecore"', bwd_hlo)
    self.assertEqual(bwd_hlo.count("OFFLOAD_EMBEDDING"), 1)

    new_table, _ = run_bwd(
        sharded_table, tpu_opt_state, grad_acts, sharded_residuals
    )
    np.testing.assert_allclose(
        jax.device_get(new_table),
        jax.device_get(ref_new_table),
        rtol=1e-4,
        atol=1e-4,
    )

  def test_sharded_lookup_2x2_sum(self):
    self._run_lookup_test(
        mesh_shape={"replicate": 2, "shard": 2},
        table_sharding_axes="shard",
        combiner="sum",
    )

  def test_sharded_lookup_2x2_mean(self):
    self._run_lookup_test(
        mesh_shape={"replicate": 2, "shard": 2},
        table_sharding_axes="shard",
        combiner="mean",
    )

  def test_sharded_lookup_2x2_sqrtn(self):
    self._run_lookup_test(
        mesh_shape={"replicate": 2, "shard": 2},
        table_sharding_axes="shard",
        combiner="sqrtn",
    )

  def test_sharded_lookup_1x4_sum(self):
    self._run_lookup_test(
        mesh_shape={"replicate": 1, "shard": 4},
        table_sharding_axes="shard",
        combiner="sum",
    )

  def test_sharded_lookup_3d_mesh_2x2x1_sum(self):
    self._run_lookup_test(
        mesh_shape={"replicate": 2, "shard_row": 2, "shard_col": 1},
        table_sharding_axes=("shard_row", "shard_col"),
        combiner="sum",
        indices_shape=(1024, 4),
    )

  def test_sharded_optimizer_sgd_1x4(self):
    self._run_lookup_test(
        mesh_shape={"replicate": 1, "shard": 4},
        table_sharding_axes="shard",
        combiner="sum",
        vocab_size=4096,
        opt_factory=lambda lr: (
            optax.sgd(learning_rate=lr),
            optimizer.SGD(learning_rate=lr),
        ),
    )

  def test_sharded_optimizer_adagrad_1x4(self):
    self._run_lookup_test(
        mesh_shape={"replicate": 1, "shard": 4},
        table_sharding_axes="shard",
        combiner="sum",
        vocab_size=4096,
        opt_factory=lambda lr: (
            optax.adagrad(
                learning_rate=lr, initial_accumulator_value=0.0, eps=1e-7
            ),
            optimizer.AdaGrad(
                learning_rate=lr, initial_accumulator_value=0.0, eps=1e-7
            ),
        ),
    )

  def test_sharded_optimizer_adam_1x4(self):
    self._run_lookup_test(
        mesh_shape={"replicate": 1, "shard": 4},
        table_sharding_axes="shard",
        combiner="sum",
        vocab_size=4096,
        opt_factory=lambda lr: (
            optax.adam(learning_rate=lr, b1=0.9, b2=0.999, eps=1e-8),
            optimizer.Adam(learning_rate=lr, b1=0.9, b2=0.999, eps=1e-8),
        ),
    )


if __name__ == "__main__":
  absltest.main()
