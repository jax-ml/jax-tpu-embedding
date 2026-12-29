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
"""Verifies sharded DedupedCsrLookupStrategy forward, backward, and optimizer parity on TPU."""

import re
from typing import override

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental import layout
import jax.numpy as jnp
from jax.sharding import Mesh
from jax.sharding import PartitionSpec
from jax_tpu_embedding.spax import nn
from jax_tpu_embedding.spax import optimizer
from jax_tpu_embedding.spax import testing
from jax_tpu_embedding.spax.examples.sharded import toy_model_sharded_sparse_map_row
import numpy as np

_COMPILER_OPTIONS = {
    "xla_tpu_sc_enable_collectives_in_tpu_embedding": True,
    "xla_tpu_debug_disable_sparse_core_all_to_all_spmem_bounce_buffer": True,
}


class ShardedSparseMapRowTest(parameterized.TestCase):

  @override
  def setUp(self):
    super().setUp()
    if not testing.test_util.has_sparsecore():
      self.skipTest("Does not have a SparseCore present.")

  def test_prepare_csr_data_host_small_size(self):
    """Verifies prepare_csr_data_host with small batch size and valency."""
    num_devices = 2

    # Global inputs across 2 devices (2 total rows, valency 2)
    inputs = np.array(
        [
            [0, 3],  # Dev 0 row 0
            [1, 5],  # Dev 1 row 0
        ],
        dtype=np.int32,
    )

    segment_ids = np.array(
        [
            [0, 0],
            [1, 1],
        ],
        dtype=np.int32,
    )

    gains = np.array(
        [
            [1.0, 1.0],
            [1.0, 1.0],
        ],
        dtype=np.float32,
    )

    all_row_ptrs, all_indices, all_segment_ids, all_gains = (
        toy_model_sharded_sparse_map_row.prepare_csr_data_host(
            inputs, segment_ids, gains, num_devices
        )
    )

    # Each device slice has PAD_WIDTH row pointers. Each of the 2 rows is
    # padded to ROW_ALIGN, plus ROW_ALIGN of tail slack.
    row_ptrs_per_device = toy_model_sharded_sparse_map_row.PAD_WIDTH
    indices_per_device = 3 * toy_model_sharded_sparse_map_row.ROW_ALIGN
    self.assertLen(all_row_ptrs, num_devices * row_ptrs_per_device)
    self.assertLen(all_indices, num_devices * indices_per_device)
    self.assertLen(all_segment_ids, num_devices * indices_per_device)
    self.assertLen(all_gains, num_devices * indices_per_device)
    self.assertEqual(all_indices.dtype, np.int32)
    self.assertEqual(all_segment_ids.dtype, np.int32)
    self.assertEqual(all_gains.dtype, np.float32)

  def test_prepare_csr_data_host_row_pointer_values(self):
    """Pins the exact row pointer values and the CSR alignment invariant.

    Row pointers mark the END of the real data in a row. Row i covers
    [round_up(row_ptrs[i-1], ROW_ALIGN), row_ptrs[i]), with row 0 starting
    at 0.
    """
    num_devices = 2
    align = toy_model_sharded_sparse_map_row.ROW_ALIGN
    num_rows = toy_model_sharded_sparse_map_row.PAD_WIDTH

    inputs = np.array([[0, 3], [1, 5]], dtype=np.int32)
    segment_ids = np.array([[0, 0], [1, 1]], dtype=np.int32)
    gains = np.array([[1.0, 1.0], [1.0, 1.0]], dtype=np.float32)

    all_row_ptrs, all_indices, _, _ = (
        toy_model_sharded_sparse_map_row.prepare_csr_data_host(
            inputs, segment_ids, gains, num_devices
        )
    )

    row_ptrs_0 = all_row_ptrs[:num_rows]
    row_ptrs_1 = all_row_ptrs[num_rows:]
    indices_per_device = len(all_indices) // num_devices
    indices_0 = all_indices[:indices_per_device]
    indices_1 = all_indices[indices_per_device:]

    # Device 0 holds id 0 (-> shard 0) and id 3 (-> shard 1), one each.
    # Row 0 = [0, 1), row 1 = [align, align + 1), rest empty at 2 * align.
    np.testing.assert_array_equal(
        row_ptrs_0, [1, align + 1] + [2 * align] * (num_rows - 2)
    )
    self.assertEqual(indices_0[0], 0)
    self.assertEqual(indices_0[align], 1)

    # Device 1 holds ids 1 and 5, both -> shard 1. Row 0 is empty, so it
    # starts and ends at 0; row 1 covers [0, 2).
    np.testing.assert_array_equal(row_ptrs_1, [0, 2] + [align] * (num_rows - 2))
    np.testing.assert_array_equal(indices_1[:2], [0, 2])

    # Alignment invariant: every row must end at or after its aligned start.
    for row_ptrs in (row_ptrs_0, row_ptrs_1):
      prev_end = 0
      for end in row_ptrs:
        start = -(-int(prev_end) // align) * align
        self.assertGreaterEqual(
            int(end),
            start,
            f"row ends at {end} before its aligned start {start}",
        )
        prev_end = end

  @parameterized.named_parameters(
      ("unique_ids", False, 128),
      ("duplicate_ids", True, 128),
      ("duplicate_ids_dim16", True, 16),
      ("duplicate_ids_dim104", True, 104),
      ("duplicate_ids_dim384", True, 384),
      ("duplicate_ids_dim160", True, 160),
      ("duplicate_ids_dim144", True, 144),
  )
  def test_lookup_csr_forward(self, duplicates, embedding_dim):
    """Verifies CSR forward pass against basic embedding lookup on host."""
    vocab_size = 100000
    num_devices = len(jax.devices())
    if num_devices <= 1:
      self.skipTest("Sharded CSR test requires at least 2 devices.")
    local_batch_size = 32
    valency = 4
    batch_size = local_batch_size * num_devices

    # Initialize Variables
    key = jax.random.PRNGKey(0)

    embedding_table = jax.random.uniform(
        key, shape=(vocab_size, embedding_dim), minval=-0.1, maxval=0.1
    )
    rng_inputs = np.random.default_rng(2)
    # With duplicates, ids come from a small range so that they repeat within
    # samples, across samples on a device and across devices.
    num_ids = 64 * num_devices if duplicates else vocab_size
    inputs = rng_inputs.choice(
        num_ids, size=(batch_size, valency), replace=duplicates
    ).astype(np.int32)

    segment_ids = np.repeat(np.arange(inputs.shape[0]), valency).reshape(
        inputs.shape
    )
    rng_gains = np.random.default_rng(1)
    gains = rng_gains.normal(0, 1, size=inputs.shape).astype(np.float32)

    # Host CPU precomputation of CSR layouts
    inputs_np = np.array(inputs)
    segment_ids_np = np.array(segment_ids)
    gains_2d = np.array(gains)
    (
        row_ptrs_np,
        indices_np,
        segment_ids_np,
        gains_np,
    ) = toy_model_sharded_sparse_map_row.prepare_csr_data_host(
        inputs_np, segment_ids_np, gains_2d, num_devices
    )

    # SparseCore setup
    devices = np.array(jax.devices()).reshape(-1, 1)
    mesh = Mesh(devices, axis_names=("i", "j"))
    sc_layout = layout.Layout(major_to_minor=(0, 1), tiling=((8,),))

    # Table is sharded along the vocabulary axis
    table_sharding = layout.Format(
        sc_layout,
        jax.sharding.NamedSharding(mesh, PartitionSpec("i", None)),
    )
    input_sharding_1d = jax.sharding.NamedSharding(mesh, PartitionSpec("i"))

    # Place table with SparseCore layout directly across physical devices
    embedding_table_sharded = jax.device_put(embedding_table, table_sharding)
    indices = jax.device_put(indices_np, input_sharding_1d)
    segment_ids = jax.device_put(segment_ids_np, input_sharding_1d)
    gains = jax.device_put(gains_np, input_sharding_1d)
    row_ptrs = jax.device_put(row_ptrs_np, input_sharding_1d)

    strategy = nn.strategy.DedupedCsrLookupStrategy(
        local_batch_size=local_batch_size,
        # A device never sends more than its own lookups to a shard; with
        # duplicates each shard owns `num_ids // num_devices` distinct ids.
        max_ids_per_device=local_batch_size * valency,
        max_unique_ids_per_device=(
            num_ids // num_devices if duplicates else local_batch_size * valency
        ),
    )

    @jax.jit(compiler_options=_COMPILER_OPTIONS)
    def run_fwd(table, row_ptrs, indices, segment_ids, gains):
      return nn.lookup(
          table,
          (row_ptrs, indices, segment_ids, gains),
          mesh=mesh,
          sharding="i",
          strategy=strategy,
      )

    acts, _ = run_fwd(
        embedding_table_sharded,
        row_ptrs,
        indices,
        segment_ids,
        gains,
    )

    expected_acts = np.zeros((batch_size, embedding_dim), dtype=np.float32)
    table_np = np.array(embedding_table)
    local_vocab_size = vocab_size // num_devices
    for s in range(batch_size):
      for c in range(valency):
        coord = inputs_np[s, c]
        phys_row = (coord % num_devices) * local_vocab_size + (
            coord // num_devices
        )
        expected_acts[s] += table_np[phys_row] * gains_2d[s, c]

    np.testing.assert_allclose(
        jax.device_get(acts), expected_acts, rtol=1e-5, atol=1e-5
    )

  @parameterized.named_parameters(
      # Row sizes are multiples of `ROW_ALIGN` and no id repeats.
      ("aligned_unique_ids", 8, False),
      # Neither the row sizes nor the distinct ids per row are multiples of
      # `ROW_ALIGN`.
      ("unaligned_duplicate_ids", 5, True),
  )
  def test_window_conditional_rows_over_limits(
      self, ids_to_other_shards, duplicates
  ):
    """Verifies lookup and SGD update with CSR rows longer than the limits.

    Every device sends `ids_to_other_shards` ids to every other shard and the
    rest of its ids, more than 64, to its own shard, with
    `max_ids_per_device = max_unique_ids_per_device = 64`, so each device's own
    row overflows the variable-window kernels while the totals still fit the
    `num_shards * max_unique_ids_per_device` buffers. The fixed-window paths
    must give the exact results.

    Args:
      ids_to_other_shards: Ids each device sends to each of the other shards.
      duplicates: Whether ids repeat within a row: 5 times in the own row, which
        keeps more than 64 distinct ids, and twice in the other rows.
    """
    num_devices = len(jax.devices())
    if num_devices <= 1:
      self.skipTest("Sharded CSR test requires at least 2 devices.")
    vocab_size = 100000
    embedding_dim = 128
    valency = 4
    max_ids_per_device = 64
    # The batch grows in steps of 32 samples with the number of devices, so that
    # the ids left for the own shard exceed the limit on every topology.
    ids_to_all_other_shards = ids_to_other_shards * (num_devices - 1)
    local_batch_size = 32 * (
        (max_ids_per_device + ids_to_all_other_shards) // (32 * valency) + 1
    )
    batch_size = local_batch_size * num_devices
    ids_per_device = local_batch_size * valency
    ids_to_own_shard = ids_per_device - ids_to_all_other_shards
    self.assertGreater(ids_to_own_shard, max_ids_per_device)

    key = jax.random.PRNGKey(0)
    k_table, k_grad = jax.random.split(key, 2)
    embedding_table = jax.random.uniform(
        k_table, shape=(vocab_size, embedding_dim), minval=-0.1, maxval=0.1
    )
    rng = np.random.default_rng(3)
    # Shard `shard` owns the ids `shard + num_devices * local_row` (MOD
    # sharding). The local rows come from one shuffled pool, so an id only
    # repeats where a row repeats it.
    local_rows = rng.permutation(vocab_size // num_devices)
    num_local_rows_used = 0
    device_ids = []
    for device in range(num_devices):
      row_ids = []
      for shard in range(num_devices):
        num_ids = ids_to_own_shard if shard == device else ids_to_other_shards
        num_repeats = 0
        if duplicates:
          num_repeats = 5 if shard == device else 2
        num_distinct = num_ids - num_repeats
        distinct_rows = local_rows[
            num_local_rows_used : num_local_rows_used + num_distinct
        ]
        num_local_rows_used += num_distinct
        rows = np.concatenate(
            [distinct_rows, rng.choice(distinct_rows, num_repeats)]
        )
        row_ids.append(shard + num_devices * rows)
      device_ids.append(rng.permutation(np.concatenate(row_ids)))
    inputs_np = np.concatenate(device_ids).astype(np.int32)
    inputs_np = inputs_np.reshape(batch_size, valency)
    segment_ids_np = np.repeat(np.arange(batch_size), valency).reshape(
        inputs_np.shape
    )
    gains_2d = rng.normal(0, 1, size=inputs_np.shape).astype(np.float32)
    row_ptrs_np, indices_np, csr_segment_ids_np, gains_np = (
        toy_model_sharded_sparse_map_row.prepare_csr_data_host(
            inputs_np, segment_ids_np, gains_2d, num_devices
        )
    )

    devices = np.array(jax.devices()).reshape(-1, 1)
    mesh = Mesh(devices, axis_names=("i", "j"))
    sc_layout = layout.Layout(major_to_minor=(0, 1), tiling=((8,),))
    table_sharding = layout.Format(
        sc_layout,
        jax.sharding.NamedSharding(mesh, PartitionSpec("i", None)),
    )
    input_sharding_1d = jax.sharding.NamedSharding(mesh, PartitionSpec("i"))
    embedding_table_sharded = jax.device_put(embedding_table, table_sharding)
    row_ptrs = jax.device_put(row_ptrs_np, input_sharding_1d)
    indices = jax.device_put(indices_np, input_sharding_1d)
    segment_ids = jax.device_put(csr_segment_ids_np, input_sharding_1d)
    gains = jax.device_put(gains_np, input_sharding_1d)
    grad_output = jax.random.uniform(
        k_grad, shape=(batch_size, embedding_dim), minval=-0.1, maxval=0.1
    ).astype(jnp.float32)
    grad_output_sharded = jax.device_put(
        grad_output, jax.sharding.NamedSharding(mesh, PartitionSpec("i", None))
    )
    opt = optimizer.SGD(1.0)
    opt_state = opt.init(embedding_table_sharded)
    strategy = nn.strategy.DedupedCsrLookupStrategy(
        local_batch_size=local_batch_size,
        max_ids_per_device=max_ids_per_device,
        max_unique_ids_per_device=max_ids_per_device,
    )

    @jax.jit(compiler_options=_COMPILER_OPTIONS)
    def run_fwd(table, row_ptrs, indices, segment_ids, gains):
      return nn.lookup(
          table,
          (row_ptrs, indices, segment_ids, gains),
          mesh=mesh,
          sharding="i",
          strategy=strategy,
      )

    @jax.jit(compiler_options=_COMPILER_OPTIONS)
    def run_bwd(
        table, opt_state, row_ptrs, indices, segment_ids, gains, grad_output
    ):
      return nn.apply_and_update(
          table,
          opt_state,
          grad_output=grad_output,
          indices=(row_ptrs, indices, segment_ids, gains),
          optimizer=opt,
          mesh=mesh,
          sharding="i",
          strategy=strategy,
      )

    fwd_args = (embedding_table_sharded, row_ptrs, indices, segment_ids, gains)
    bwd_args = (
        embedding_table_sharded,
        opt_state,
        row_ptrs,
        indices,
        segment_ids,
        gains,
        grad_output_sharded,
    )
    # Forward: stages 1 and 3. Backward: stage 1 and the gradient
    # `sparse_iota`. Every conditional sits directly in the SparseCore region.
    for fn, args in ((run_fwd, fwd_args), (run_bwd, bwd_args)):
      hlo = fn.lower(*args).as_text(dialect="hlo")
      region_names = {
          match.group(1)
          for line in hlo.splitlines()
          if 'compute_type="tpu_embedding"' in line
          and (match := re.search(r"to_apply=(%?[\w.\-]+)", line))
      }
      self.assertNotEmpty(region_names)
      conditional_computations = []
      computation = None
      for line in hlo.splitlines():
        if not line.startswith(" ") and line.rstrip().endswith("{"):
          computation = line.removeprefix("ENTRY ").split()[0]
        elif " conditional(" in line:
          conditional_computations.append(computation)
      self.assertLen(conditional_computations, 2)
      for name in conditional_computations:
        self.assertIn(name, region_names)

    acts, _ = run_fwd(*fwd_args)
    new_table, _ = run_bwd(*bwd_args)

    table_np = np.array(embedding_table)
    grad_output_np = np.array(grad_output)
    expected_acts = np.zeros((batch_size, embedding_dim), dtype=np.float32)
    grad_table_host = np.zeros_like(table_np)
    local_vocab_size = vocab_size // num_devices
    for s in range(batch_size):
      for c in range(valency):
        coord = inputs_np[s, c]
        phys_row = (coord % num_devices) * local_vocab_size + (
            coord // num_devices
        )
        expected_acts[s] += table_np[phys_row] * gains_2d[s, c]
        grad_table_host[phys_row] += grad_output_np[s] * gains_2d[s, c]
    np.testing.assert_allclose(
        jax.device_get(acts), expected_acts, rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        jax.device_get(new_table),
        table_np - 1.0 * grad_table_host,
        rtol=1e-5,
        atol=1e-5,
    )

  @parameterized.named_parameters(
      ("unique_ids", False, 128),
      ("duplicate_ids", True, 128),
      ("duplicate_ids_dim16", True, 16),
      ("duplicate_ids_dim104", True, 104),
      ("duplicate_ids_dim160", True, 160),
      ("duplicate_ids_dim144", True, 144),
      ("duplicate_ids_dim384", True, 384),
  )
  def test_apply_and_update_standalone_backward(
      self, duplicates, embedding_dim
  ):
    """Verifies sharded apply_and_update backward pass without forward pass."""
    vocab_size = 100000
    num_devices = len(jax.devices())
    if num_devices <= 1:
      self.skipTest("Sharded CSR test requires at least 2 devices.")
    local_batch_size = 32
    valency = 4
    batch_size = local_batch_size * num_devices

    key = jax.random.PRNGKey(0)
    k_table, k_grad = jax.random.split(key, 2)

    embedding_table = jax.random.uniform(
        k_table, shape=(vocab_size, embedding_dim), minval=-0.1, maxval=0.1
    )
    rng_inputs = np.random.default_rng(2)
    # With duplicates, ids come from a small range so that they repeat within
    # each device's rows and across devices.
    num_ids = 64 * num_devices if duplicates else vocab_size
    inputs = rng_inputs.choice(
        num_ids, size=(batch_size, valency), replace=duplicates
    ).astype(np.int32)
    segment_ids = np.repeat(np.arange(inputs.shape[0]), valency).reshape(
        inputs.shape
    )
    rng_gains = np.random.default_rng(1)
    gains = rng_gains.normal(0, 1, size=inputs.shape).astype(np.float32)

    inputs_np = np.array(inputs)
    segment_ids_np = np.array(segment_ids)
    gains_2d = np.array(gains)
    (
        row_ptrs_np,
        indices_np,
        segment_ids_np,
        gains_np,
    ) = toy_model_sharded_sparse_map_row.prepare_csr_data_host(
        inputs_np, segment_ids_np, gains_2d, num_devices
    )

    devices = np.array(jax.devices()).reshape(-1, 1)
    mesh = Mesh(devices, axis_names=("i", "j"))
    sc_layout = layout.Layout(major_to_minor=(0, 1), tiling=((8,),))

    table_sharding = layout.Format(
        sc_layout,
        jax.sharding.NamedSharding(mesh, PartitionSpec("i", None)),
    )
    input_sharding_1d = jax.sharding.NamedSharding(mesh, PartitionSpec("i"))

    embedding_table_sharded = jax.device_put(embedding_table, table_sharding)
    indices = jax.device_put(indices_np, input_sharding_1d)
    segment_ids = jax.device_put(segment_ids_np, input_sharding_1d)
    gains = jax.device_put(gains_np, input_sharding_1d)
    row_ptrs = jax.device_put(row_ptrs_np, input_sharding_1d)
    grad_output = jax.random.uniform(
        k_grad, shape=(batch_size, embedding_dim), minval=-0.1, maxval=0.1
    ).astype(jnp.float32)
    grad_sharding = jax.sharding.NamedSharding(mesh, PartitionSpec("i", None))
    grad_output_sharded = jax.device_put(grad_output, grad_sharding)

    opt = optimizer.SGD(1.0)
    opt_state = opt.init(embedding_table_sharded)

    @jax.jit(compiler_options=_COMPILER_OPTIONS)
    def run_bwd(
        table, opt_state, row_ptrs, indices, segment_ids, gains, grad_output
    ):
      return nn.apply_and_update(
          table,
          opt_state,
          grad_output=grad_output,
          indices=(row_ptrs, indices, segment_ids, gains),
          optimizer=opt,
          mesh=mesh,
          sharding="i",
          strategy=nn.strategy.DedupedCsrLookupStrategy(
              local_batch_size=local_batch_size,
              max_ids_per_device=local_batch_size * valency,
              max_unique_ids_per_device=local_batch_size * valency,
          ),
      )

    new_table, _ = run_bwd(
        embedding_table_sharded,
        opt_state,
        row_ptrs,
        indices,
        segment_ids,
        gains,
        grad_output_sharded,
    )

    grad_output_np = np.array(grad_output)
    grad_table_host = np.zeros_like(embedding_table)
    local_vocab_size = vocab_size // num_devices
    for s in range(batch_size):
      for c in range(valency):
        coord = inputs_np[s, c]
        phys_row = (coord % num_devices) * local_vocab_size + (
            coord // num_devices
        )
        grad_table_host[phys_row] += grad_output_np[s] * gains_2d[s, c]
    expected_new_table = embedding_table - 1.0 * grad_table_host

    actual_new_table = jax.device_get(new_table)
    np.testing.assert_allclose(
        actual_new_table,
        expected_new_table,
        rtol=1e-5,
        atol=1e-5,
    )

  def test_csr_tables_keep_distinct_routing_and_adagrad_state(self):
    num_devices = len(jax.devices())
    if num_devices <= 1:
      self.skipTest("Sharded CSR test requires at least 2 devices.")
    mesh = Mesh(np.array(jax.devices()), axis_names=("i",))
    input_sharding = jax.sharding.NamedSharding(mesh, PartitionSpec("i"))
    sharding = jax.sharding.NamedSharding(mesh, PartitionSpec("i", None))
    table_format = layout.Format(
        layout.Layout(major_to_minor=(0, 1), tiling=((8,),)), sharding
    )
    local_batch, local_vocab, dim = 32, 64, 16
    samples = np.arange(local_batch * num_devices, dtype=np.int32)
    source = samples // local_batch
    # Each owner gets one chunk: 11 distinct rows from the previous device
    # for the first table and 19 from the next device for the second.
    local_rows = (np.arange(1, 12), np.arange(16, 35))
    ids = tuple(
        rows[samples % len(rows)] * num_devices + (source + hop) % num_devices
        for rows, hop in zip(local_rows, (1, -1), strict=True)
    )
    gains = tuple(
        np.full(samples.shape, gain, np.float32) for gain in (1.0, -0.5)
    )
    csrs = tuple(
        toy_model_sharded_sparse_map_row.prepare_csr_data_host(
            table_ids, samples, weights, num_devices
        )
        for table_ids, weights in zip(ids, gains, strict=True)
    )
    capacities = (16, 32)
    strategies = tuple(
        nn.strategy.DedupedCsrLookupStrategy(
            local_batch_size=local_batch,
            max_ids_per_device=local_batch,
            max_unique_ids_per_device=capacity,
        )
        for capacity in capacities
    )
    opts = (optimizer.AdaGrad(0.1), optimizer.AdaGrad(0.25))
    rng = np.random.default_rng(0)
    shape = (local_vocab * num_devices, dim)
    tables = tuple(rng.random(shape, dtype=np.float32) for _ in opts)
    states = (np.ones(shape, np.float32), np.full(shape, 2.0, np.float32))
    grads = tuple(
        rng.integers(1, 8, size=(samples.size, dim)).astype(np.float32)
        for _ in opts
    )

    @jax.jit(compiler_options=_COMPILER_OPTIONS)
    def step(tables, states, csrs, grads):
      acts, residuals = nn.lookup(
          tables, csrs, mesh=mesh, sharding="i", strategy=strategies
      )
      updated = nn.apply_and_update(
          tables,
          states,
          grad_output=grads,
          residuals=residuals,
          optimizer=opts,
          mesh=mesh,
          sharding="i",
          strategy=strategies,
      )
      return acts, residuals, updated

    outputs = step(
        jax.device_put(tables, table_format),
        jax.device_put(states, table_format),
        jax.device_put(csrs, input_sharding),
        jax.device_put(grads, sharding),
    )
    acts, residuals, (new_tables, new_states) = jax.device_get(outputs)
    for i, opt in enumerate(opts):
      received = np.full(
          (num_devices, num_devices * capacities[i]), strategies[i].pad_value
      )
      received[:, : len(local_rows[i])] = local_rows[i]
      _, routing, _ = residuals[i]
      np.testing.assert_array_equal(routing.received_ids, received.ravel())
      rows = (ids[i] % num_devices) * local_vocab + ids[i] // num_devices
      weights = gains[i][:, None]
      np.testing.assert_array_equal(acts[i], tables[i][rows] * weights)
      grad = np.zeros_like(tables[i])
      np.add.at(grad, rows, grads[i] * weights)
      state = states[i] + grad**2
      np.testing.assert_array_equal(new_states[i], state)
      expected = tables[i] - opt.learning_rate * grad / np.sqrt(state + opt.eps)
      np.testing.assert_allclose(new_tables[i], expected, rtol=1e-5, atol=1e-5)
      unused = np.all(grad == 0, axis=1)
      np.testing.assert_array_equal(new_tables[i][unused], tables[i][unused])

  def _run_optimizer_test(
      self,
      opt: optimizer.FusedOptimizer,
      duplicates: bool,
      embedding_dim: int = 128,
      num_tables: int = 1,
  ) -> None:
    """Helper verifying sharded CSR apply_and_update with any FusedOptimizer."""
    vocab_size = 100000
    num_devices = len(jax.devices())
    if num_devices <= 1:
      self.skipTest("Sharded CSR test requires at least 2 devices.")
    local_batch_size = 32
    valency = 4
    batch_size = local_batch_size * num_devices

    key = jax.random.PRNGKey(0)
    k_table, k_grad = jax.random.split(key, 2)

    embedding_table = jax.random.uniform(
        k_table, shape=(vocab_size, embedding_dim), minval=-0.1, maxval=0.1
    )
    rng_inputs = np.random.default_rng(2)
    # With duplicates, ids come from a small range so that they repeat within
    # each device's rows and across devices.
    num_ids = 64 * num_devices if duplicates else vocab_size
    inputs = rng_inputs.choice(
        num_ids, size=(batch_size, valency), replace=duplicates
    ).astype(np.int32)
    segment_ids = np.repeat(np.arange(inputs.shape[0]), valency).reshape(
        inputs.shape
    )
    rng_gains = np.random.default_rng(1)
    gains = rng_gains.normal(0, 1, size=inputs.shape).astype(np.float32)

    inputs_np = np.array(inputs)
    segment_ids_np = np.array(segment_ids)
    gains_2d = np.array(gains)
    (
        row_ptrs_np,
        indices_np,
        segment_ids_np,
        gains_np,
    ) = toy_model_sharded_sparse_map_row.prepare_csr_data_host(
        inputs_np, segment_ids_np, gains_2d, num_devices
    )

    devices = np.array(jax.devices()).reshape(-1, 1)
    mesh = Mesh(devices, axis_names=("i", "j"))
    sc_layout = layout.Layout(major_to_minor=(0, 1), tiling=((8,),))

    table_sharding = layout.Format(
        sc_layout,
        jax.sharding.NamedSharding(mesh, PartitionSpec("i", None)),
    )
    input_sharding_1d = jax.sharding.NamedSharding(mesh, PartitionSpec("i"))

    embedding_table_sharded = jax.device_put(embedding_table, table_sharding)
    indices = jax.device_put(indices_np, input_sharding_1d)
    segment_ids = jax.device_put(segment_ids_np, input_sharding_1d)
    gains = jax.device_put(gains_np, input_sharding_1d)
    row_ptrs = jax.device_put(row_ptrs_np, input_sharding_1d)

    grad_output = jax.random.uniform(
        k_grad, shape=(batch_size, embedding_dim), minval=-0.1, maxval=0.1
    ).astype(jnp.float32)
    grad_sharding = jax.sharding.NamedSharding(mesh, PartitionSpec("i", None))
    grad_output_sharded = jax.device_put(grad_output, grad_sharding)

    opt_state = opt.init(embedding_table_sharded)

    strategy = nn.strategy.DedupedCsrLookupStrategy(
        local_batch_size=local_batch_size,
        max_ids_per_device=local_batch_size * valency,
        max_unique_ids_per_device=local_batch_size * valency,
    )

    @jax.jit(compiler_options=_COMPILER_OPTIONS)
    def run_fwd(table, row_ptrs, indices, segment_ids, gains):
      return nn.lookup(
          (table,) * num_tables,
          ((row_ptrs, indices, segment_ids, gains),) * num_tables,
          mesh=mesh,
          sharding="i",
          strategy=strategy,
      )

    @jax.jit(compiler_options=_COMPILER_OPTIONS)
    def run_bwd(
        table, opt_state, row_ptrs, indices, segment_ids, gains, grad_output
    ):
      return nn.apply_and_update(
          (table,) * num_tables,
          (opt_state,) * num_tables,
          grad_output=(grad_output,) * num_tables,
          indices=((row_ptrs, indices, segment_ids, gains),) * num_tables,
          optimizer=opt,
          mesh=mesh,
          sharding="i",
          strategy=strategy,
      )

    @jax.jit(compiler_options=_COMPILER_OPTIONS)
    def run_bwd_with_residuals(table, opt_state, grad_output, residuals):
      return nn.apply_and_update(
          (table,) * num_tables,
          (opt_state,) * num_tables,
          grad_output=(grad_output,) * num_tables,
          optimizer=opt,
          mesh=mesh,
          sharding="i",
          strategy=strategy,
          residuals=residuals,
      )

    _, residuals = run_fwd(
        embedding_table_sharded,
        row_ptrs,
        indices,
        segment_ids,
        gains,
    )
    bwd_with_residuals_hlo = run_bwd_with_residuals.lower(
        embedding_table_sharded,
        opt_state,
        grad_output_sharded,
        residuals,
    ).as_text(dialect="hlo")
    self.assertNotIn("reduce_duplicates", bwd_with_residuals_hlo)
    self.assertLen(
        [
            line
            for line in bwd_with_residuals_hlo.splitlines()
            if "xla_metadata_call" in line and line.endswith("{")
        ],
        1,
    )

    new_tables_res, new_opt_states_res = run_bwd_with_residuals(
        embedding_table_sharded,
        opt_state,
        grad_output_sharded,
        residuals,
    )
    new_tables, new_opt_states = run_bwd(
        embedding_table_sharded,
        opt_state,
        row_ptrs,
        indices,
        segment_ids,
        gains,
        grad_output_sharded,
    )
    self.assertLen(new_tables_res, num_tables)
    self.assertLen(new_opt_states_res, num_tables)
    self.assertLen(new_tables, num_tables)
    self.assertLen(new_opt_states, num_tables)

    grad_output_np = np.array(grad_output)
    grad_table_host = np.zeros_like(embedding_table)
    touched_rows = np.zeros((vocab_size, 1), dtype=np.bool_)
    local_vocab_size = vocab_size // num_devices
    for s in range(batch_size):
      for c in range(valency):
        coord = inputs_np[s, c]
        phys_row = (coord % num_devices) * local_vocab_size + (
            coord // num_devices
        )
        grad_table_host[phys_row] += grad_output_np[s] * gains_2d[s, c]
        touched_rows[phys_row] = True

    # Host reference verification using FusedOptimizer directly on host arrays.
    # Only rows actually touched by active indices are updated on SparseCore.
    host_init_opt_state = opt.init(embedding_table)
    dense_new_table, dense_opt_state = opt.apply_update(
        embedding_table, host_init_opt_state, jnp.array(grad_table_host)
    )
    expected_new_table = jax.device_get(
        jnp.where(touched_rows, dense_new_table, embedding_table)
    )

    def _mask_touched(new_leaf, init_leaf):
      if isinstance(new_leaf, jax.Array) and new_leaf.ndim == 2:
        return jnp.where(touched_rows, new_leaf, init_leaf)
      return new_leaf

    expected_opt_state_host = jax.device_get(
        jax.tree.map(_mask_touched, dense_opt_state, host_init_opt_state)
    )

    for table_idx in range(num_tables):
      actual_table_res = jax.device_get(new_tables_res[table_idx])
      actual_table = jax.device_get(new_tables[table_idx])
      actual_opt_res = jax.device_get(new_opt_states_res[table_idx])
      actual_opt = jax.device_get(new_opt_states[table_idx])

      np.testing.assert_allclose(
          actual_table_res, actual_table, rtol=1e-5, atol=1e-5
      )
      np.testing.assert_allclose(
          actual_table, expected_new_table, rtol=1e-5, atol=1e-5
      )
      for opt_state_to_check in (actual_opt_res, actual_opt):
        jax.tree.map(
            lambda a, e: np.testing.assert_allclose(a, e, rtol=1e-5, atol=1e-5)
            if isinstance(a, (np.ndarray, jax.Array, float, int))
            else None,
            opt_state_to_check,
            expected_opt_state_host,
        )

  @parameterized.named_parameters(
      ("adagrad", optimizer.AdaGrad(0.1), False, 16),
      ("adagrad_duplicate_ids_dim104", optimizer.AdaGrad(0.1), True, 104),
      ("adam", optimizer.Adam(0.001), False, 32),
      ("ftrl", optimizer.FTRL(0.1), False, 32),
      ("sgd", optimizer.SGD(1.0), False, 64, 2),
      ("adagrad_duplicate_ids", optimizer.AdaGrad(0.1), True, 128),
      ("adam_duplicate_ids", optimizer.Adam(0.001), True, 160),
      (
          "ftrl_duplicate_ids",
          optimizer.FTRL(
              0.1,
              l1_regularization_strength=0.01,
              l2_regularization_strength=0.1,
              multiply_linear_by_learning_rate=True,
          ),
          True,
          16,
      ),
      ("sgd_duplicate_ids", optimizer.SGD(1.0), True, 128),
      ("sgd_duplicate_ids_dim16", optimizer.SGD(1.0), True, 16, 2),
      ("sgd_duplicate_ids_dim160", optimizer.SGD(1.0), True, 160),
      ("sgd_duplicate_ids_dim256", optimizer.SGD(1.0), True, 256),
      ("sgd_duplicate_ids_dim144", optimizer.SGD(1.0), True, 144),
      ("adagrad_duplicate_ids_dim384", optimizer.AdaGrad(0.1), True, 384),
  )
  def test_apply_and_update_csr_backward_optimizers(
      self, opt, duplicates, embedding_dim, num_tables=1
  ):
    """Verifies sharded CSR apply_and_update with various optimizers."""
    self._run_optimizer_test(opt, duplicates, embedding_dim, num_tables)


if __name__ == "__main__":
  absltest.main()
