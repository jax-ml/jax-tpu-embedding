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
"""Unit tests for ServingLookupStrategy."""

import functools

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from jax_tpu_embedding.spax import nn
from jax_tpu_embedding.spax import primitives
from jax_tpu_embedding.spax.nn import sharding
from jax_tpu_embedding.spax.nn import strategy
from jax_tpu_embedding.spax.optimizer import sgd
import numpy as np


def _sc_computation_bodies(hlo_text: str) -> list[str]:
  """Returns bodies of HLO computations emitted for `xla_metadata_call`."""
  bodies = []
  current_comp = None
  comp_lines = []
  for line in hlo_text.split("\n"):
    stripped = line.strip()
    if stripped.endswith("{"):
      current_comp = stripped.rstrip("{").strip()
      comp_lines = []
    elif current_comp is not None:
      if stripped == "}":
        if "xla_metadata_call" in current_comp:
          bodies.append("\n".join(comp_lines))
        current_comp = None
      else:
        comp_lines.append(line)
  return bodies


class ServingLookupStrategyTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name="without_gains",
          has_gains=False,
          expected_acts=[[40.0, 40.0], [60.0, 60.0]],
      ),
      dict(
          testcase_name="with_gains",
          has_gains=True,
          expected_acts=[[70.0, 70.0], [50.0, 50.0]],
      ),
  )
  def test_serving_lookup_strategy_multivalent_pipeline(
      self, has_gains, expected_acts
  ):
    strat = strategy.ServingLookupStrategy(batch_size=2)
    table = jnp.array(
        [[10.0, 10.0], [20.0, 20.0], [30.0, 30.0], [40.0, 40.0]],
        dtype=jnp.float32,
    )
    gather_ids = jnp.array([0, 2, 1, 3], dtype=jnp.int32)
    scatter_ids = jnp.array([0, 0, 1, 1], dtype=jnp.int32)
    if has_gains:
      gains = jnp.array([1.0, 2.0, 0.5, 1.0], dtype=jnp.float32)
      inputs = (gather_ids, scatter_ids, gains)
    else:
      inputs = (gather_ids, scatter_ids)
    prep = strat.prepare_forward(inputs, embedding_dim=2, dtype=table.dtype)

    send_ids, send_counts, send_offsets, ctx = strat.partition_and_sort_ids(
        prep, vocab_size=4, num_shards=1, mode=sharding.ShardingMode.MOD
    )
    recv_ids, routing_info = strat.scatter_ids(
        send_ids, send_counts, send_offsets, embedding_dim=2, sharded_axis=""
    )
    gathered = strat.gather_vectors(table, recv_ids)
    returned = strat.exchange_vectors(gathered, routing_info, sharded_axis="")
    acts = strat.reduce_vectors(
        returned, prep, ctx, combiner="sum", table_dtype=table.dtype
    )
    np.testing.assert_allclose(
        acts, np.array(expected_acts, dtype=np.float32), rtol=1e-5
    )

  def test_serving_lookup_strategy_invalid_combiner(self):
    strat = strategy.ServingLookupStrategy(batch_size=2)
    table = jnp.zeros((4, 2), dtype=jnp.float32)
    inputs = (jnp.array([0, 1]), jnp.array([0, 1]))
    prep = strat.prepare_forward(inputs)
    ctx = strategy.StrategyContext(scatter_ids=inputs[1], gains=None)
    with self.assertRaises(ValueError):
      strat.reduce_vectors(
          table, prep, ctx, combiner="max", table_dtype=table.dtype
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="mean",
          combiner="mean",
          host_row_lengths=False,
          expected_acts=[[20.0, 20.0], [40.0, 40.0], [0.0, 0.0]],
      ),
      dict(
          testcase_name="sqrtn",
          combiner="sqrtn",
          host_row_lengths=False,
          expected_acts=[
              [60.0 / 3**0.5, 60.0 / 3**0.5],
              [40.0, 40.0],
              [0.0, 0.0],
          ],
      ),
      dict(
          testcase_name="mean_host_row_lengths",
          combiner="mean",
          host_row_lengths=True,
          expected_acts=[[30.0, 30.0], [10.0, 10.0], [0.0, 0.0]],
      ),
  )
  def test_serving_lookup_strategy_combiner_post_forward(
      self, combiner, host_row_lengths, expected_acts
  ):
    strat = strategy.ServingLookupStrategy(batch_size=3)
    table = jnp.array(
        [[10.0, 10.0], [20.0, 20.0], [30.0, 30.0], [40.0, 40.0]],
        dtype=jnp.float32,
    )
    # Sample 0 pools 3 IDs, sample 1 pools 1 ID, sample 2 is empty.
    gather_ids = jnp.array([0, 1, 2, 3], dtype=jnp.int32)
    scatter_ids = jnp.array([0, 0, 0, 1], dtype=jnp.int32)
    inputs = (gather_ids, scatter_ids)
    if host_row_lengths:
      # Host-provided divisors take precedence over the on-device bincount.
      gains = jnp.ones((4,), dtype=jnp.float32)
      inputs += (gains, jnp.array([2, 4, 1], dtype=jnp.int32))
    prep = strat.prepare_forward(inputs, embedding_dim=2, dtype=table.dtype)

    send_ids, send_counts, send_offsets, ctx = strat.partition_and_sort_ids(
        prep, vocab_size=4, num_shards=1, mode=sharding.ShardingMode.MOD
    )
    recv_ids, routing_info = strat.scatter_ids(
        send_ids, send_counts, send_offsets, embedding_dim=2, sharded_axis=""
    )
    gathered = strat.gather_vectors(table, recv_ids)
    returned = strat.exchange_vectors(gathered, routing_info, sharded_axis="")
    acts = strat.reduce_vectors(
        returned, prep, ctx, combiner=combiner, table_dtype=table.dtype
    )
    np.testing.assert_allclose(
        acts, np.array(expected_acts, dtype=np.float32), rtol=1e-5
    )
    self.assertIs(strat.post_forward(acts, prep, combiner=combiner), acts)

  def test_serving_post_forward_is_identity_for_sum_and_gather_only(self):
    strat = strategy.ServingLookupStrategy(batch_size=2)
    acts = jnp.array([[1.0, 2.0], [3.0, 4.0]], dtype=jnp.float32)
    prep = strat.prepare_forward(
        (jnp.array([0, 1, 2]), jnp.array([0, 0, 1])),
        embedding_dim=2,
        dtype=jnp.float32,
    )
    self.assertIs(strat.post_forward(acts, prep, combiner="sum"), acts)

    # Gather-only lookups have exactly one ID per sample: mean == sum.
    u_strat = strategy.ServingLookupStrategy(is_univalent=True)
    u_prep = u_strat.prepare_forward(jnp.array([0, 1]))
    self.assertIs(u_strat.post_forward(acts, u_prep, combiner="mean"), acts)

  @parameterized.named_parameters(
      dict(testcase_name="mean", combiner="mean", host_row_lengths=False),
      dict(testcase_name="sqrtn", combiner="sqrtn", host_row_lengths=False),
      dict(
          testcase_name="mean_host_row_lengths",
          combiner="mean",
          host_row_lengths=True,
      ),
  )
  def test_lookup_serving_combiner_normalizes_on_sparsecore(
      self, combiner, host_row_lengths
  ):
    table = jnp.array(
        [[10.0, 10.0], [20.0, 20.0], [30.0, 30.0], [40.0, 40.0]],
        dtype=jnp.float32,
    )
    gather_ids = jnp.array([0, 1, 2, 3], dtype=jnp.int32)
    scatter_ids = jnp.array([0, 0, 1, 1], dtype=jnp.int32)
    if host_row_lengths:
      # No gains: the `gains` slot is skipped with `None`.
      gains = None
      row_lengths = jnp.array([4, 1], dtype=jnp.int32)
      expected = np.array([[30.0 / 4, 30.0 / 4], [70.0, 70.0]])
    else:
      gains = jnp.array([1.0, 1.0, 2.0, 2.0], dtype=jnp.float32)
      row_lengths = None
      scale = 2.0 if combiner == "mean" else 2.0**0.5
      expected = np.array([[30.0, 30.0], [140.0, 140.0]]) / scale

    @jax.jit
    def serving_fn(tbl, g_ids, s_ids, gns, r_lens):
      return nn.lookup_serving(
          tbl, g_ids, s_ids, gns, r_lens, batch_size=2, combiner=combiner
      )

    acts = serving_fn(table, gather_ids, scatter_ids, gains, row_lengths)
    np.testing.assert_allclose(acts, expected, rtol=1e-5)

    # Normalization (divide) must be lowered inside the SparseCore region.
    hlo_text = serving_fn.lower(
        table, gather_ids, scatter_ids, gains, row_lengths
    ).as_text("hlo")
    sc_bodies = _sc_computation_bodies(hlo_text)
    self.assertNotEmpty(sc_bodies)
    self.assertTrue(any("sc_scatter" in body for body in sc_bodies))
    self.assertTrue(any("divide(" in body for body in sc_bodies))

  def test_serving_lookup_strategy_no_backward(self):
    strat = strategy.ServingLookupStrategy()
    table = jnp.zeros((4, 2), dtype=jnp.float32)
    grad_output = jnp.zeros((2, 2), dtype=jnp.float32)
    ctx = strategy.StrategyContext()
    opt = sgd.SGD(learning_rate=0.1)
    opt_state = opt.init(table)

    with self.assertRaises(NotImplementedError):
      strat.prepare_backward(jnp.zeros((2, 2)))

    with self.assertRaises(NotImplementedError):
      strat.local_gradient_reduction(
          grad_output,
          strat.prepare_forward(jnp.zeros((2, 2))),
          ctx,
          combiner="sum",
      )

    with self.assertRaises(NotImplementedError):
      strat.exchange_gradient_vectors(
          grad_output, routing_info=None, sharded_axis=""
      )

    with self.assertRaises(NotImplementedError):
      strat.fused_scatter_and_optimizer_update(
          table, opt_state, jnp.zeros(2, dtype=jnp.int32), grad_output, opt
      )

  def test_serving_lookup_strategy_fused_hlo_dump(self):
    strat = strategy.ServingLookupStrategy(batch_size=2)
    table = jnp.zeros((10, 4), dtype=jnp.float32)
    gather_ids = jnp.array([0, 1, 2], dtype=jnp.int32)
    scatter_ids = jnp.array([0, 0, 1], dtype=jnp.int32)

    @jax.jit
    def serving_fn(tbl, inps):
      return nn.lookup(tbl, inps, strategy=strat)[0]

    lowered = serving_fn.lower(table, (gather_ids, scatter_ids))
    hlo_text = lowered.as_text("hlo")
    lines = hlo_text.split("\n")
    computations = {}
    current_comp = None
    comp_lines = []
    for line in lines:
      stripped = line.strip()
      if stripped.endswith("{"):
        current_comp = stripped.rstrip("{").strip()
        comp_lines = []
      elif current_comp is not None:
        if stripped == "}":
          computations[current_comp] = "\n".join(comp_lines)
          current_comp = None
        else:
          comp_lines.append(line)

    # Verify that gather and scatter are in the EXACT SAME computation
    fused_comps = [
        name
        for name, body in computations.items()
        if "gather(" in body and "scatter(" in body
    ]
    self.assertNotEmpty(
        fused_comps,
        "Did not find any HLO computation containing both gather and scatter.",
    )
    self.assertTrue(
        any("xla_metadata_call" in name for name in fused_comps),
        "Expected fused computation name to contain xla_metadata_call, got"
        f" {fused_comps}",
    )
    fused_body = computations[fused_comps[0]]
    self.assertIn("sc_gather", fused_body)
    self.assertIn("sc_scatter", fused_body)

  def test_serving_lookup_strategy_gather_only_univalent(self):
    strat = strategy.ServingLookupStrategy(is_univalent=True)
    self.assertTrue(strat.is_univalent)

    table = jnp.array(
        [[10.0, 10.0], [20.0, 20.0], [30.0, 30.0], [40.0, 40.0]],
        dtype=jnp.float32,
    )
    gather_ids = jnp.array([3, 0, 2, 1], dtype=jnp.int32)

    # Calling lookup without scatter_ids
    acts, _ = nn.lookup(table, gather_ids, strategy=strat)
    expected_acts = np.array(
        [[40.0, 40.0], [10.0, 10.0], [30.0, 30.0], [20.0, 20.0]],
        dtype=np.float32,
    )
    np.testing.assert_allclose(acts, expected_acts, rtol=1e-5)

    # Calling with gains
    gains = jnp.array([0.5, 2.0, 1.0, 0.1], dtype=jnp.float32)
    acts_gains, _ = nn.lookup(table, (gather_ids, None, gains), strategy=strat)
    expected_gains = np.array(
        [[20.0, 20.0], [20.0, 20.0], [30.0, 30.0], [2.0, 2.0]],
        dtype=np.float32,
    )
    np.testing.assert_allclose(acts_gains, expected_gains, rtol=1e-5)

  def test_serving_lookup_strategy_gather_only_no_scatter_ids_provided(self):
    # Default strategy has is_univalent=False, but 1D array is passed
    strat = strategy.ServingLookupStrategy()
    table = jnp.array(
        [[10.0, 10.0], [20.0, 20.0], [30.0, 30.0], [40.0, 40.0]],
        dtype=jnp.float32,
    )
    gather_ids = jnp.array([1, 2], dtype=jnp.int32)
    acts, _ = nn.lookup(table, gather_ids, strategy=strat)
    expected_acts = np.array([[20.0, 20.0], [30.0, 30.0]], dtype=np.float32)
    np.testing.assert_allclose(acts, expected_acts, rtol=1e-5)

  def test_serving_lookup_strategy_gather_only_pipeline(self):
    strat = strategy.ServingLookupStrategy(is_univalent=True)
    table = jnp.array(
        [[10.0, 10.0], [20.0, 20.0], [30.0, 30.0], [40.0, 40.0]],
        dtype=jnp.float32,
    )
    gather_ids = jnp.array([2, 1, 3], dtype=jnp.int32)
    prep = strat.prepare_forward(gather_ids, embedding_dim=2, dtype=table.dtype)

    send_ids, send_counts, send_offsets, ctx = strat.partition_and_sort_ids(
        prep, vocab_size=4, num_shards=1, mode=sharding.ShardingMode.MOD
    )
    self.assertIsNone(ctx.scatter_ids)
    recv_ids, routing_info = strat.scatter_ids(
        send_ids, send_counts, send_offsets, embedding_dim=2, sharded_axis=""
    )
    gathered = strat.gather_vectors(table, recv_ids)
    returned = strat.exchange_vectors(gathered, routing_info, sharded_axis="")
    acts = strat.reduce_vectors(
        returned, prep, ctx, combiner="sum", table_dtype=table.dtype
    )
    expected_acts = np.array(
        [[30.0, 30.0], [20.0, 20.0], [40.0, 40.0]], dtype=np.float32
    )
    np.testing.assert_allclose(acts, expected_acts, rtol=1e-5)

  def test_serving_lookup_strategy_gather_only_hlo_dump(self):
    strat = strategy.ServingLookupStrategy(is_univalent=True)
    table = jnp.zeros((10, 4), dtype=jnp.float32)
    gather_ids = jnp.array([0, 1, 2], dtype=jnp.int32)

    @jax.jit
    def gather_fn(tbl, g_ids):
      return nn.lookup(tbl, g_ids, strategy=strat)[0]

    lowered = gather_fn.lower(table, gather_ids)
    hlo_text = lowered.as_text("hlo")
    self.assertIn("sc_gather", hlo_text)
    self.assertNotIn("sc_scatter", hlo_text)
    self.assertNotIn("scatter(", hlo_text)

  def test_serving_prepare_forward_multivalent(self):
    strat = strategy.ServingLookupStrategy(batch_size=2)
    gather_ids = jnp.array([0, 1, 2, 3], dtype=jnp.int32)
    scatter_ids = jnp.array([0, 0, 1, 1], dtype=jnp.int32)
    prep = strat.prepare_forward(
        (gather_ids, scatter_ids), embedding_dim=8, dtype=jnp.float32
    )

    self.assertIsInstance(prep, strategy.PreparedInputs)
    self.assertIsNone(prep.segment_ids)
    self.assertIsNotNone(prep.init_buf)
    self.assertEqual(prep.init_buf.shape, (2, 8))

  def test_serving_prepare_forward_univalent(self):
    strat = strategy.ServingLookupStrategy(is_univalent=True)
    gather_ids = jnp.array([0, 1, 2], dtype=jnp.int32)
    prep = strat.prepare_forward(gather_ids, embedding_dim=8, dtype=jnp.float32)

    self.assertIsInstance(prep, strategy.PreparedInputs)
    self.assertIsNone(prep.segment_ids)
    # No scatter, so no activation buffer is hoisted.
    self.assertIsNone(prep.init_buf)

  def test_lookup_serving_bf16_pools_in_f32(self):
    table = jnp.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=jnp.bfloat16)
    gather_ids = jnp.array([0, 1, 2, 2], dtype=jnp.int32)
    scatter_ids = jnp.array([0, 0, 1, 1], dtype=jnp.int32)
    gains = jnp.array([1.0, 0.5, 0.25, 1.0], dtype=jnp.bfloat16)
    acts = nn.lookup_serving(
        table, gather_ids, scatter_ids, gains, batch_size=2
    )
    self.assertEqual(acts.dtype, jnp.float32)
    np.testing.assert_allclose(acts, [[2.5, 4.0], [6.25, 7.5]], rtol=1e-6)

  def test_lookup_serving_gather_only_exports_with_symbolic_batch(self):
    table = jax.ShapeDtypeStruct((10, 4), jnp.float32)
    (batch,) = jax.export.symbolic_shape("b")
    gather_ids = jax.ShapeDtypeStruct((batch,), jnp.int32)
    exported = jax.export.export(
        jax.jit(functools.partial(nn.lookup_serving, is_univalent=True)),
        platforms=["cpu"],
    )(table, gather_ids)
    self.assertEqual(str(exported.out_avals[0].shape), "(b, 4)")

  @parameterized.parameters("sum", "mean")
  def test_lookup_serving_csr_matches_coo(self, combiner):
    pad = 2**31 - 1
    table = jnp.arange(20, dtype=jnp.float32).reshape(10, 2)
    gather_ids = jnp.array([1, 4, 7, 2, 9, pad, pad], dtype=jnp.int32)
    scatter_ids = jnp.array([0, 0, 2, 2, 2, pad, pad], dtype=jnp.int32)
    row_lengths = jnp.array([2, 0, 3], dtype=jnp.int32)

    coo = nn.lookup_serving(
        table,
        gather_ids,
        scatter_ids,
        batch_size=3,
        combiner=combiner,
        pad_value=pad,
    )
    csr = jax.jit(
        lambda table, gather_ids, row_lengths: nn.lookup_serving(
            table,
            gather_ids,
            row_lengths=row_lengths,
            combiner=combiner,
            pad_value=pad,
        )
    )(table, gather_ids, row_lengths)
    np.testing.assert_allclose(csr, coo, rtol=1e-6)

  @parameterized.named_parameters(
      dict(testcase_name="sum", combiner="sum", scale=[1.0, 1.0, 1.0]),
      dict(testcase_name="mean", combiner="mean", scale=[0.5, 1.0, 0.0]),
  )
  def test_lookup_serving_pad_value_masks_tail_padding(self, combiner, scale):
    pad = 2**31 - 1
    table = jnp.array(
        [[10.0, 10.0], [20.0, 20.0], [30.0, 30.0], [40.0, 40.0]],
        dtype=jnp.float32,
    )
    # Host pads both ID buffers to a static length of 6 with int32_max.
    gather_ids = jnp.array([0, 1, 3, pad, pad, pad], dtype=jnp.int32)
    scatter_ids = jnp.array([0, 0, 1, pad, pad, pad], dtype=jnp.int32)

    @jax.jit
    def serving_fn(tbl, g_ids, s_ids):
      return nn.lookup_serving(
          tbl, g_ids, s_ids, batch_size=3, combiner=combiner, pad_value=pad
      )

    acts = serving_fn(table, gather_ids, scatter_ids)
    expected = (
        np.array([[30.0, 30.0], [40.0, 40.0], [0.0, 0.0]])
        * np.array(scale)[:, None]
    )
    np.testing.assert_allclose(acts, expected, rtol=1e-5)

    # Software masking runs inside the SparseCore region without hardware filter
    # annotations.
    hlo_text = serving_fn.lower(table, gather_ids, scatter_ids).as_text("hlo")
    self.assertNotIn(primitives.FILTER_INDEX_FRONTEND_ATTR, hlo_text)
    sc_bodies = _sc_computation_bodies(hlo_text)
    self.assertTrue(any("compare(" in body for body in sc_bodies))

  def test_lookup_serving_pad_value_with_gains(self):
    pad = 2**31 - 1
    table = jnp.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]], dtype=jnp.float32)
    gather_ids = jnp.array([1, 2, pad], dtype=jnp.int32)
    scatter_ids = jnp.array([0, 0, pad], dtype=jnp.int32)
    gains = jnp.array([2.0, 3.0, 5.0], dtype=jnp.float32)
    acts = nn.lookup_serving(
        table, gather_ids, scatter_ids, gains, batch_size=1, pad_value=pad
    )
    np.testing.assert_allclose(acts, np.array([[13.0, 13.0]]), rtol=1e-5)

  def test_lookup_serving_pad_value_gather_only_zeroes_padded_rows(self):
    pad = 2**31 - 1
    table = jnp.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]], dtype=jnp.float32)
    gather_ids = jnp.array([2, 0, pad, pad], dtype=jnp.int32)
    acts = nn.lookup_serving(
        table, gather_ids, is_univalent=True, pad_value=pad
    )
    expected = np.array([[3.0, 3.0], [1.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
    np.testing.assert_allclose(acts, expected, rtol=1e-5)

  @parameterized.named_parameters(
      dict(
          testcase_name="univalent_without_gains",
          is_univalent=True,
          has_gains=False,
          expected_dtype=jnp.bfloat16,
          expected=[[3.0, 4.0], [1.0, 2.0], [0.0, 0.0], [0.0, 0.0]],
      ),
      dict(
          testcase_name="univalent_with_bf16_gains",
          is_univalent=True,
          has_gains=True,
          expected_dtype=jnp.bfloat16,
          expected=[[1.5, 2.0], [2.0, 4.0], [0.0, 0.0], [0.0, 0.0]],
      ),
      dict(
          testcase_name="multivalent_without_gains",
          is_univalent=False,
          has_gains=False,
          expected_dtype=jnp.float32,
          expected=[[4.0, 6.0], [0.0, 0.0]],
      ),
      dict(
          testcase_name="multivalent_with_bf16_gains",
          is_univalent=False,
          has_gains=True,
          expected_dtype=jnp.float32,
          expected=[[3.5, 6.0], [0.0, 0.0]],
      ),
  )
  def test_lookup_serving_bf16_pad_value_sets_fuse_limit_on_gains(
      self, is_univalent, has_gains, expected_dtype, expected
  ):
    table = jnp.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=jnp.bfloat16)
    gather_ids = jnp.array([1, 0, -1, -1], dtype=jnp.int32)
    scatter_ids = (
        None if is_univalent else jnp.array([0, 0, -1, -1], dtype=jnp.int32)
    )
    gains = (
        jnp.array([0.5, 2.0, 9.0, 9.0], dtype=jnp.bfloat16)
        if has_gains
        else None
    )
    batch_size = None if is_univalent else 2

    serving_fn = jax.jit(
        functools.partial(
            nn.lookup_serving,
            batch_size=batch_size,
            is_univalent=is_univalent,
            pad_value=-1,
        )
    )

    acts = serving_fn(table, gather_ids, scatter_ids, gains)
    self.assertEqual(acts.dtype, expected_dtype)
    np.testing.assert_allclose(
        acts.astype(jnp.float32),
        np.array(expected, dtype=np.float32),
        rtol=1e-5,
    )

    hlo_text = serving_fn.lower(table, gather_ids, scatter_ids, gains).as_text(
        "hlo"
    )
    sc_bodies = _sc_computation_bodies(hlo_text)
    self.assertLen(sc_bodies, 1)
    fuse_limit_lines = [
        line
        for line in sc_bodies[0].splitlines()
        if 'FUSE_LIMIT="true"' in line
    ]
    self.assertTrue(
        any("f32[4]{0}" in line for line in fuse_limit_lines),
        "Expected 1D f32 gains producer with FUSE_LIMIT='true' in SC body, got"
        f" {fuse_limit_lines}",
    )
    self.assertTrue(
        any(
            "f32[4]{0} select(" in line and 'FUSE_LIMIT="true"' in line
            for line in hlo_text.splitlines()
        ),
        "Expected 1D f32 select with FUSE_LIMIT='true' in HLO",
    )

  def test_lookup_serving_bf16_gains_without_pad_value_sets_fuse_limit(self):
    table = jnp.array([[1.0, 2.0], [3.0, 4.0]], dtype=jnp.bfloat16)
    gather_ids = jnp.array([1, 0], dtype=jnp.int32)
    gains = jnp.array([0.5, 2.0], dtype=jnp.bfloat16)

    serving_fn = jax.jit(
        functools.partial(nn.lookup_serving, is_univalent=True)
    )

    acts = serving_fn(table, gather_ids, gains=gains)
    self.assertEqual(acts.dtype, jnp.bfloat16)
    np.testing.assert_allclose(
        acts.astype(jnp.float32),
        np.array([[1.5, 2.0], [2.0, 4.0]], dtype=np.float32),
        rtol=1e-5,
    )

    hlo_text = serving_fn.lower(table, gather_ids, gains=gains).as_text("hlo")
    sc_bodies = _sc_computation_bodies(hlo_text)
    self.assertLen(sc_bodies, 1)
    fuse_limit_lines = [
        line
        for line in sc_bodies[0].splitlines()
        if 'FUSE_LIMIT="true"' in line
    ]
    self.assertTrue(
        any("f32[2]{0} convert(" in line for line in fuse_limit_lines),
        "Expected 1D f32 convert with FUSE_LIMIT='true', got"
        f" {fuse_limit_lines}",
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="zero",
          oob_policy="zero",
          # OOB IDs contribute nothing and are excluded from the mean divisor.
          expected=[[15.0, 15.0], [0.0, 0.0]],
      ),
      dict(
          testcase_name="clamp",
          oob_policy="clamp",
          # 7 -> 2 and -1 -> 0 are clipped into [0, vocab_size).
          expected=[[20.0, 20.0], [10.0, 10.0]],
      ),
  )
  def test_lookup_serving_oob_policy(self, oob_policy, expected):
    table = jnp.array(
        [[10.0, 10.0], [20.0, 20.0], [30.0, 30.0]], dtype=jnp.float32
    )
    gather_ids = jnp.array([0, 1, 7, -1], dtype=jnp.int32)
    scatter_ids = jnp.array([0, 0, 0, 1], dtype=jnp.int32)
    acts = nn.lookup_serving(
        table,
        gather_ids,
        scatter_ids,
        batch_size=2,
        combiner="mean",
        oob_policy=oob_policy,
    )
    np.testing.assert_allclose(acts, np.array(expected), rtol=1e-5)

  def test_serving_hardware_pad_mode_annotates_sparsecore_ops(self):
    pad = 2**31 - 1
    strat = strategy.ServingLookupStrategy(
        batch_size=2, pad_value=pad, pad_mode=strategy.PadMode.HARDWARE
    )
    table = jnp.zeros((10, 4), dtype=jnp.float32)
    gather_ids = jnp.array([0, 1, pad], dtype=jnp.int32)
    scatter_ids = jnp.array([0, 1, pad], dtype=jnp.int32)

    @jax.jit
    def serving_fn(tbl, g_ids, s_ids):
      return nn.lookup(tbl, (g_ids, s_ids), strategy=strat, combiner="mean")[0]

    hlo_text = serving_fn.lower(table, gather_ids, scatter_ids).as_text("hlo")
    annotated = [
        line
        for line in hlo_text.splitlines()
        if f'{primitives.FILTER_INDEX_FRONTEND_ATTR}="{pad}"' in line
    ]
    # Both the gather and the scatter carry the filter annotation, and the IDs
    # reach the SparseCore region unmodified (no TensorCore select).
    self.assertTrue(any("sc_gather" in line for line in annotated))
    self.assertTrue(any("sc_scatter" in line for line in annotated))
    sc_bodies = _sc_computation_bodies(hlo_text)
    self.assertNotEmpty(sc_bodies)
    self.assertFalse(any("select(" in body for body in sc_bodies))

  def test_serving_strategy_padding_config_errors(self):
    with self.assertRaises(ValueError):
      strategy.ServingLookupStrategy(oob_policy="zero")
    with self.assertRaises(ValueError):
      strategy.ServingLookupStrategy(pad_value=0, pad_mode="software")
    with self.assertRaises(ValueError):
      strategy.ServingLookupStrategy(oob_policy="raise", vocab_size=4)
    # Explicit strategies keep working without any padding configuration.
    strat = strategy.ServingLookupStrategy(batch_size=2)
    self.assertIsNone(strat.pad_value)
    self.assertEqual(strat.oob_policy, strategy.OobPolicy.UNCHECKED)

  @parameterized.parameters("sum", "mean", "sqrtn")
  def test_lookup_serving_row_splits_with_pad_value_and_gains_matches_coo(
      self, combiner
  ):
    pad = 2**31 - 1
    table = jnp.arange(20, dtype=jnp.float32).reshape(10, 2)
    gather_ids = jnp.array([1, 4, 7, 2, 9, pad, pad], dtype=jnp.int32)
    scatter_ids = jnp.array([0, 0, 2, 2, 2, pad, pad], dtype=jnp.int32)
    gains = jnp.array([1.0, 2.0, 0.5, 1.0, 1.5, 99.0, 99.0], dtype=jnp.float32)
    row_splits = jnp.array([0, 2, 2, 5], dtype=jnp.int32)

    coo = nn.lookup_serving(
        table,
        gather_ids,
        scatter_ids,
        gains=gains,
        batch_size=3,
        combiner=combiner,
        pad_value=pad,
    )
    csr_splits = jax.jit(
        lambda table, gather_ids, gains, row_splits: nn.lookup_serving(
            table,
            gather_ids,
            gains=gains,
            row_splits=row_splits,
            combiner=combiner,
            pad_value=pad,
        )
    )(table, gather_ids, gains, row_splits)
    np.testing.assert_allclose(csr_splits, coo, rtol=1e-5)

  def test_lookup_serving_row_lengths_and_row_splits_are_exclusive(self):
    with self.assertRaisesRegex(ValueError, "mutually exclusive"):
      nn.lookup_serving(
          jnp.zeros((4, 2), dtype=jnp.float32),
          jnp.array([0, 1, 2], dtype=jnp.int32),
          row_lengths=jnp.array([1, 2], dtype=jnp.int32),
          row_splits=jnp.array([0, 1, 3], dtype=jnp.int32),
      )

  def test_serving_lookup_strategy_wrap_forward_no_nested_sc_region(self):
    table = jnp.zeros((10, 4), dtype=jnp.float32)
    gather_ids = jnp.array([0, 1, 2], dtype=jnp.int32)
    row_splits = jnp.array([0, 2, 3], dtype=jnp.int32)

    hlo_text = (
        jax.jit(nn.lookup_serving)
        .lower(table, gather_ids, row_splits=row_splits)
        .as_text("hlo")
    )
    sc_bodies = _sc_computation_bodies(hlo_text)
    self.assertLen(sc_bodies, 1)
    self.assertNotIn("xla_metadata_call", sc_bodies[0])

  @parameterized.named_parameters(
      dict(testcase_name="row_splits", use_row_splits=True),
      dict(testcase_name="row_lengths", use_row_splits=False),
  )
  def test_lookup_serving_csr_to_coo_runs_inside_sparsecore_region(
      self, use_row_splits
  ):
    table = jnp.arange(20, dtype=jnp.float32).reshape(10, 2)
    gather_ids = jnp.array([1, 4, 7, 2, 9], dtype=jnp.int32)
    row_splits = jnp.array([0, 0, 2, 2, 5], dtype=jnp.int32)
    row_lengths = jnp.array([0, 2, 0, 3], dtype=jnp.int32)
    scatter_ids = jnp.array([1, 1, 3, 3, 3], dtype=jnp.int32)

    expected = nn.lookup_serving(table, gather_ids, scatter_ids, batch_size=4)

    @jax.jit
    def serving_fn(table, gather_ids, csr):
      if use_row_splits:
        return nn.lookup_serving(table, gather_ids, row_splits=csr)
      return nn.lookup_serving(table, gather_ids, row_lengths=csr)

    csr_arg = row_splits if use_row_splits else row_lengths
    actual = serving_fn(table, gather_ids, csr_arg)
    np.testing.assert_allclose(actual, expected, rtol=1e-6)

    hlo_text = serving_fn.lower(table, gather_ids, csr_arg).as_text("hlo")
    sc_bodies = _sc_computation_bodies(hlo_text)
    self.assertLen(sc_bodies, 1)
    sc_body = sc_bodies[0]
    # Both the 1D boundary-marking sc_scatter and the 2D pooling sc_scatter,
    # plus the cumsum (reduce-window) and sc_gather, live inside the single
    # SparseCore computation.
    self.assertGreaterEqual(sc_body.count("sc_scatter"), 2)
    self.assertIn("cumsum", sc_body)
    self.assertIn("sc_gather", sc_body)
    self.assertIn("reduce-window(", hlo_text)

  def test_lookup_serving_multi_table_tuple_single_sc_region(self):
    table0 = jnp.arange(8, dtype=jnp.float32).reshape(4, 2)
    table1 = jnp.arange(10, 18, dtype=jnp.float32).reshape(4, 2)
    table2 = jnp.arange(20, 32, dtype=jnp.float32).reshape(4, 3)
    id0 = jnp.array([2, 0], dtype=jnp.int32)
    id1_ids = jnp.array([1, 3, 0], dtype=jnp.int32)
    id1_splits = jnp.array([0, 2, 3], dtype=jnp.int32)
    id2 = jnp.array([1, 3], dtype=jnp.int32)

    jit_lookup = jax.jit(
        functools.partial(nn.lookup_serving, is_univalent=(True, False, True))
    )
    embedding0, embedding1, embedding2 = jit_lookup(
        (table0, table1, table2),
        (id0, id1_ids, id2),
        row_splits=(None, id1_splits, None),
    )
    np.testing.assert_allclose(embedding0, table0[id0], rtol=1e-5)
    np.testing.assert_allclose(
        embedding1,
        np.array([[28.0, 30.0], [10.0, 11.0]], dtype=np.float32),
        rtol=1e-5,
    )
    np.testing.assert_allclose(embedding2, table2[id2], rtol=1e-5)

    hlo_text = jit_lookup.lower(
        (table0, table1, table2),
        (id0, id1_ids, id2),
        row_splits=(None, id1_splits, None),
    ).as_text("hlo")
    sc_bodies = _sc_computation_bodies(hlo_text)
    self.assertLen(sc_bodies, 1)
    self.assertIn("sc_gather", sc_bodies[0])
    self.assertIn("sc_scatter", sc_bodies[0])
    self.assertNotIn("xla_metadata_call", sc_bodies[0])

  def test_lookup_serving_multi_table_dict_per_table_combiners(self):
    tables = {
        "table0": jnp.array(
            [[10.0, 10.0], [20.0, 20.0], [30.0, 30.0]], dtype=jnp.float32
        ),
        "table1": jnp.array(
            [[10.0, 10.0], [20.0, 20.0], [30.0, 30.0]], dtype=jnp.float32
        ),
    }
    gather_ids = {
        "table0": jnp.array([0, 2, 1], dtype=jnp.int32),
        "table1": jnp.array([0, 2, 1], dtype=jnp.int32),
    }
    row_splits = {
        "table0": jnp.array([0, 2, 3], dtype=jnp.int32),
        "table1": jnp.array([0, 2, 3], dtype=jnp.int32),
    }
    activations = nn.lookup_serving(
        tables,
        gather_ids,
        row_splits=row_splits,
        combiner={"table0": "sum", "table1": "mean"},
    )
    np.testing.assert_allclose(
        activations["table0"], [[40.0, 40.0], [20.0, 20.0]], rtol=1e-5
    )
    np.testing.assert_allclose(
        activations["table1"], [[20.0, 20.0], [20.0, 20.0]], rtol=1e-5
    )

  def test_partition_keeps_padded_and_oob_scatter_ids_sorted(self):
    pad = 2**31 - 1
    strat = strategy.ServingLookupStrategy(
        batch_size=4,
        pad_value=pad,
        oob_policy=strategy.OobPolicy.ZERO,
        vocab_size=3,
    )
    # Entry 1 is mid-batch OOB (id=9) and must keep its sample index (0);
    # entries 4-5 are tail-padded and must map to the last sample (3).
    gather_ids = jnp.array([0, 9, 1, 2, pad, pad], dtype=jnp.int32)
    scatter_ids = jnp.array([0, 0, 1, 2, pad, pad], dtype=jnp.int32)
    prep = strat.prepare_forward(
        (gather_ids, scatter_ids), embedding_dim=2, dtype=jnp.float32
    )
    safe_gather, _, _, ctx = strat.partition_and_sort_ids(prep)
    np.testing.assert_array_equal(safe_gather, [0, 0, 1, 2, 0, 0])
    np.testing.assert_array_equal(ctx.scatter_ids, [0, 0, 1, 2, 3, 3])
    np.testing.assert_array_equal(ctx.gains, [1.0, 0.0, 1.0, 1.0, 0.0, 0.0])

  @parameterized.named_parameters(
      dict(testcase_name="sum", combiner="sum", expected_scatters=1),
      dict(
          testcase_name="mean_device_counts",
          combiner="mean",
          expected_scatters=2,
      ),
      dict(
          testcase_name="sqrtn_device_counts",
          combiner="sqrtn",
          expected_scatters=2,
      ),
  )
  def test_lookup_serving_emits_sorted_scatters_in_hlo(
      self, combiner, expected_scatters
  ):
    pad = 2**31 - 1
    table = jnp.arange(16, dtype=jnp.float32).reshape(8, 2)
    gather_ids = jnp.array([0, 1, 2, pad, pad], dtype=jnp.int32)
    scatter_ids = jnp.array([0, 0, 2, pad, pad], dtype=jnp.int32)

    serving_fn = jax.jit(
        functools.partial(
            nn.lookup_serving,
            batch_size=4,
            combiner=combiner,
            pad_value=pad,
        )
    )
    hlo_text = serving_fn.lower(table, gather_ids, scatter_ids).as_text("hlo")
    sc_bodies = _sc_computation_bodies(hlo_text)
    self.assertLen(sc_bodies, 1)
    scatter_lines = [
        line
        for line in sc_bodies[0].splitlines()
        if "scatter(" in line and "sc_scatter" in line
    ]
    self.assertLen(scatter_lines, expected_scatters)
    for line in scatter_lines:
      self.assertIn("indices_are_sorted=true", line)
    if expected_scatters == 2:
      self.assertTrue(
          any("f32[4,8]" in line for line in scatter_lines),
          f"Expected 2-D sublane count scatter in HLO, got {scatter_lines}",
      )


if __name__ == "__main__":
  absltest.main()
