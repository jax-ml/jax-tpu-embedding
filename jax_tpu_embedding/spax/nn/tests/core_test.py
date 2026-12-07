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
"""Unit tests for SPAX unified core API."""

from typing import Any, cast, override

from absl.testing import absltest
import jax
from jax.experimental.scheduling_groups import xla_metadata_call
import jax.numpy as jnp
from jax_tpu_embedding.spax import nn
from jax_tpu_embedding.spax import optimizer
import numpy as np


@jax.jit
def _serving_hlo_test_fn(tbl, g_ids, s_ids):
  return nn.lookup_serving(tbl, g_ids, s_ids, batch_size=2)


def _parse_hlo_computations(hlo_text: str) -> dict[str, str]:
  """Splits HLO text into `{computation_name: body}`."""
  computations = {}
  current_comp = None
  comp_lines = []
  for line in hlo_text.split("\n"):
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
  return computations


class CoreTest(absltest.TestCase):

  def test_lookup_local_dense(self):
    table = jnp.array(
        [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]], dtype=jnp.float32
    )
    indices = jnp.array([[0, 1], [2, 3]], dtype=jnp.int32)

    # Forward lookup
    acts, residuals = nn.lookup(table, indices, combiner="sum")
    expected_acts = np.array([[3.0, 3.0], [7.0, 7.0]], dtype=np.float32)
    np.testing.assert_allclose(acts, expected_acts, rtol=1e-5)
    self.assertLen(residuals, 3)
    self.assertIsNone(residuals[0].init_buf)

  def test_apply_and_update_local(self):
    table = jnp.array(
        [[10.0, 10.0], [20.0, 20.0], [30.0, 30.0], [40.0, 40.0]],
        dtype=jnp.float32,
    )
    indices = jnp.array([[0, 1], [2, 3]], dtype=jnp.int32)
    grad_output = jnp.array([[1.0, 1.0], [2.0, 2.0]], dtype=jnp.float32)

    opt = optimizer.SGD(learning_rate=0.1)
    opt_state = opt.init(table)

    new_table, _ = nn.apply_and_update(
        table,
        opt_state,
        grad_output=grad_output,
        indices=indices,
        optimizer=opt,
        combiner="sum",
    )

    # Expected: row0, row1 updated by 1.0 * 0.1 = 0.1 ->
    #           [9.9, 9.9], [19.9, 19.9]
    #           row2, row3 updated by 2.0 * 0.1 = 0.2 ->
    #           [29.8, 29.8], [39.8, 39.8]
    expected_table = np.array(
        [[9.9, 9.9], [19.9, 19.9], [29.8, 29.8], [39.8, 39.8]],
        dtype=np.float32,
    )
    np.testing.assert_allclose(new_table, expected_table, rtol=1e-5)

  def test_apply_and_update_invalid_optimizer(self):
    table = jnp.zeros((4, 2), dtype=jnp.float32)
    indices = jnp.zeros((2, 2), dtype=jnp.int32)
    grad_output = jnp.zeros((2, 2), dtype=jnp.float32)
    with self.assertRaises(TypeError):
      nn.apply_and_update(
          table,
          None,
          grad_output=grad_output,
          indices=indices,
          optimizer=cast(Any, "invalid_optimizer"),
      )

  def test_lookup_autograd_local(self):
    table = jnp.array(
        [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]], dtype=jnp.float32
    )
    indices = jnp.array([[0, 1], [2, 3]], dtype=jnp.int32)

    def loss_fn(tbl):
      acts, _ = nn.lookup(tbl, indices, combiner="sum")
      return jnp.sum(acts)

    loss, grad_table = jax.value_and_grad(loss_fn)(table)
    self.assertEqual(loss, 20.0)
    # Each row 0, 1, 2, 3 looked up once -> gradient should be 1.0 everywhere
    expected_grad = np.ones((4, 2), dtype=np.float32)
    np.testing.assert_allclose(grad_table, expected_grad, rtol=1e-5)

  def test_lookup_combiners(self):
    table = jnp.array(
        [[1.0, 2.0], [3.0, 6.0], [5.0, 10.0], [7.0, 14.0]], dtype=jnp.float32
    )
    indices = jnp.array([[0, 1, 2, 3]], dtype=jnp.int32)  # valency = 4

    # Mean combiner (divide by 4)
    acts_mean, _ = nn.lookup(table, indices, combiner=nn.Combiner.MEAN)
    expected_mean = np.array([[4.0, 8.0]], dtype=np.float32)
    np.testing.assert_allclose(acts_mean, expected_mean, rtol=1e-5)

    # SqrtN combiner (divide by sqrt(4) = 2)
    acts_sqrtn, _ = nn.lookup(table, indices, combiner=nn.Combiner.SQRTN)
    expected_sqrtn = np.array([[8.0, 16.0]], dtype=np.float32)
    np.testing.assert_allclose(acts_sqrtn, expected_sqrtn, rtol=1e-5)

  def test_lookup_ragged(self):
    table = jnp.array(
        [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]], dtype=jnp.float32
    )
    values = jnp.array([0, 1, 2, 3], dtype=jnp.int32)
    row_splits = jnp.array(
        [0, 1, 4], dtype=jnp.int32
    )  # sample 0 has 1 item, sample 1 has 3 items

    acts, _ = nn.lookup(
        table,
        (values, row_splits),
        strategy=nn.strategy.RaggedLookupStrategy(),
        combiner="sum",
    )
    # Sample 0: row 0 = [1, 1]
    # Sample 1: row 1 + row 2 + row 3 = [2+3+4, 2+3+4] = [9, 9]
    expected_acts = np.array([[1.0, 1.0], [9.0, 9.0]], dtype=np.float32)
    np.testing.assert_allclose(acts, expected_acts, rtol=1e-5)

  def test_apply_and_update_ragged(self):
    table = jnp.array(
        [[10.0, 10.0], [20.0, 20.0], [30.0, 30.0], [40.0, 40.0]],
        dtype=jnp.float32,
    )
    values = jnp.array([0, 1, 2, 3], dtype=jnp.int32)
    row_splits = jnp.array([0, 1, 4], dtype=jnp.int32)
    grad_output = jnp.array([[1.0, 1.0], [2.0, 2.0]], dtype=jnp.float32)

    opt = optimizer.SGD(learning_rate=0.1)
    opt_state = opt.init(table)

    new_table, _ = nn.apply_and_update(
        table,
        opt_state,
        grad_output=grad_output,
        indices=(values, row_splits),
        optimizer=opt,
        strategy=nn.strategy.RaggedLookupStrategy(),
        combiner="sum",
    )

    # Sample 0: grad 1.0 -> row 0 updated by 0.1 -> 9.9
    # Sample 1: grad 2.0 -> row 1, 2, 3 updated by 0.2 -> 19.8, 29.8, 39.8
    expected_table = np.array(
        [[9.9, 9.9], [19.8, 19.8], [29.8, 29.8], [39.8, 39.8]],
        dtype=np.float32,
    )
    np.testing.assert_allclose(new_table, expected_table, rtol=1e-5)

  def test_lookup_invalid_strategy_type(self):
    table = jnp.array([[10.0, 11.0], [20.0, 21.0]], dtype=jnp.float32)
    indices = jnp.array([1, 0], dtype=jnp.int32)
    with self.assertRaises(TypeError):
      nn.lookup(table, indices, strategy=cast(Any, "standard"))

  def test_lookup_1d_indices(self):
    table = jnp.array([[10.0, 11.0], [20.0, 21.0]], dtype=jnp.float32)
    indices = jnp.array([1, 0], dtype=jnp.int32)
    acts, _ = nn.lookup(table, indices)
    expected_acts = np.array([[20.0, 21.0], [10.0, 11.0]], dtype=np.float32)
    np.testing.assert_allclose(acts, expected_acts, rtol=1e-5)

  def test_lookup_serving(self):
    table = jnp.array(
        [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]], dtype=jnp.float32
    )
    # Multivalent feature: sample 0 gathers [0, 1], sample 1 gathers [2, 3]
    gather_ids = jnp.array([0, 1, 2, 3], dtype=jnp.int32)
    scatter_ids = jnp.array([0, 0, 1, 1], dtype=jnp.int32)

    acts = nn.lookup_serving(table, gather_ids, scatter_ids, batch_size=2)
    expected_acts = np.array([[3.0, 3.0], [7.0, 7.0]], dtype=np.float32)
    np.testing.assert_allclose(acts, expected_acts, rtol=1e-5)

    # Multivalent with elementwise gains
    gains = jnp.array([0.5, 0.5, 0.5, 0.5], dtype=jnp.float32)
    acts_gains = nn.lookup_serving(
        table, gather_ids, scatter_ids, gains=gains, batch_size=2
    )
    expected_gains = np.array([[1.5, 1.5], [3.5, 3.5]], dtype=np.float32)
    np.testing.assert_allclose(acts_gains, expected_gains, rtol=1e-5)

    # Univalent feature: pure gather
    u_gather_ids = jnp.array([0, 2], dtype=jnp.int32)
    u_strat = nn.strategy.ServingLookupStrategy(is_univalent=True)
    acts_univalent = nn.lookup_serving(table, u_gather_ids, strategy=u_strat)
    expected_u = np.array([[1.0, 1.0], [3.0, 3.0]], dtype=np.float32)
    np.testing.assert_allclose(acts_univalent, expected_u, rtol=1e-5)

    # Also test passing is_univalent=True directly to lookup_serving
    acts_univalent_kwarg = nn.lookup_serving(
        table, u_gather_ids, is_univalent=True
    )
    np.testing.assert_allclose(acts_univalent_kwarg, expected_u, rtol=1e-5)

  def test_lookup_serving_fused_hlo_dump(self):
    table = jnp.zeros((10, 4), dtype=jnp.float32)
    gather_ids = jnp.array([0, 1, 2, 0], dtype=jnp.int32)
    scatter_ids = jnp.array([0, 0, 1, 1], dtype=jnp.int32)

    lowered = _serving_hlo_test_fn.lower(table, gather_ids, scatter_ids)
    computations = _parse_hlo_computations(lowered.as_text("hlo"))

    fused_comps = [
        name
        for name, body in computations.items()
        if "gather(" in body and "scatter(" in body
    ]
    self.assertNotEmpty(
        fused_comps,
        "Did not find any HLO computation containing both gather and scatter in"
        " lookup_serving.",
    )
    self.assertTrue(
        any("xla_metadata_call" in name for name in fused_comps),
        "Expected fused computation name to contain xla_metadata_call, got"
        f" {fused_comps}",
    )
    fused_body = computations[fused_comps[0]]
    self.assertIn("sc_gather", fused_body)
    self.assertIn("sc_scatter", fused_body)

  def test_custom_strategy_wrap_forward(self):
    called = False

    class WrappedStrategy(nn.strategy.DenseLookupStrategy):

      @override
      def wrap_forward(self, forward_fn):
        def _wrapped(*args, **kwargs):
          nonlocal called
          called = True
          return forward_fn(*args, **kwargs)

        return _wrapped

    strat = WrappedStrategy()
    table = jnp.array(
        [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]], dtype=jnp.float32
    )
    indices = jnp.array([[0, 1], [2, 3]], dtype=jnp.int32)

    acts, _ = nn.lookup(table, indices, strategy=strat, combiner="sum")
    expected_acts = np.array([[3.0, 3.0], [7.0, 7.0]], dtype=np.float32)
    np.testing.assert_allclose(acts, expected_acts, rtol=1e-5)
    self.assertTrue(called)

  def test_custom_strategy_post_forward_runs_outside_pipeline(self):
    called = False

    class PostForwardStrategy(nn.strategy.DenseLookupStrategy):

      @override
      def wrap_forward(self, forward_fn):
        return xla_metadata_call(
            forward_fn, compute_type="tpu_embedding", inlineable="false"
        )

      @override
      def post_forward(self, activations, inputs, combiner="sum"):
        nonlocal called
        called = True
        return activations * 3.0

    strat = PostForwardStrategy()
    table = jnp.array(
        [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]], dtype=jnp.float32
    )
    indices = jnp.array([[0, 1], [2, 3]], dtype=jnp.int32)

    acts, _ = nn.lookup(table, indices, strategy=strat, combiner="sum")
    expected_acts = np.array([[9.0, 9.0], [21.0, 21.0]], dtype=np.float32)
    np.testing.assert_allclose(acts, expected_acts, rtol=1e-5)
    self.assertTrue(called)

    # The post-forward scale must stay on TensorCore, outside the SparseCore
    # `xla_metadata_call` region.
    lowered = jax.jit(
        lambda t, i: nn.lookup(t, i, strategy=strat, combiner="sum")[0]
    ).lower(table, indices)
    computations = _parse_hlo_computations(lowered.as_text("hlo"))
    sc_bodies = [
        body
        for name, body in computations.items()
        if "xla_metadata_call" in name
    ]
    self.assertNotEmpty(sc_bodies)
    self.assertFalse(any("multiply(" in body for body in sc_bodies))
    self.assertTrue(
        any(
            "multiply(" in body
            for name, body in computations.items()
            if "xla_metadata_call" not in name
        )
    )

  def test_custom_strategy_wrap_backward(self):
    called = False

    class WrappedBackwardStrategy(nn.strategy.DenseLookupStrategy):

      @override
      def wrap_backward(self, backward_fn):
        def _wrapped(*args, **kwargs):
          nonlocal called
          called = True
          return backward_fn(*args, **kwargs)

        return _wrapped

    strat = WrappedBackwardStrategy()
    table = jnp.array(
        [[10.0, 10.0], [20.0, 20.0], [30.0, 30.0], [40.0, 40.0]],
        dtype=jnp.float32,
    )
    indices = jnp.array([[0, 1], [2, 3]], dtype=jnp.int32)
    grad_output = jnp.array([[1.0, 1.0], [2.0, 2.0]], dtype=jnp.float32)

    opt = optimizer.SGD(learning_rate=0.1)
    opt_state = opt.init(table)

    new_table, _ = nn.apply_and_update(
        table,
        opt_state,
        grad_output=grad_output,
        indices=indices,
        optimizer=opt,
        strategy=strat,
        combiner="sum",
    )

    expected_table = np.array(
        [[9.9, 9.9], [19.9, 19.9], [29.8, 29.8], [39.8, 39.8]],
        dtype=np.float32,
    )
    np.testing.assert_allclose(new_table, expected_table, rtol=1e-5)
    self.assertTrue(called)

  def test_multi_table_lookup_and_apply_fused_in_single_computation(self):
    tables = {
        "t1": jnp.array(
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]],
            dtype=jnp.float32,
        ),
        "t2": jnp.array(
            [[10.0, 20.0], [30.0, 40.0], [50.0, 60.0], [70.0, 80.0]],
            dtype=jnp.float32,
        ),
    }
    indices = {
        "t1": jnp.array([[0, 1], [2, 3]], dtype=jnp.int32),
        "t2": jnp.array([[1, 3], [0, 2]], dtype=jnp.int32),
    }
    grads = {
        "t1": jnp.array([[1.0, 1.0], [2.0, 2.0]], dtype=jnp.float32),
        "t2": jnp.array([[0.5, 0.5], [1.5, 1.5]], dtype=jnp.float32),
    }
    optimizers = {
        "t1": optimizer.SGD(learning_rate=0.1),
        "t2": optimizer.SGD(learning_rate=0.2),
    }
    opt_states = {key: optimizers[key].init(tables[key]) for key in tables}

    forward_fn = jax.jit(nn.lookup)

    @jax.jit
    def backward_fn(tables_arg, states_arg, grads_arg, indices_arg):
      return nn.apply_and_update(
          tables_arg,
          states_arg,
          grad_output=grads_arg,
          indices=indices_arg,
          optimizer=optimizers,
      )

    activations, residuals = forward_fn(tables, indices)
    np.testing.assert_allclose(
        activations["t1"],
        np.array([[4.0, 6.0], [12.0, 14.0]], dtype=np.float32),
    )
    np.testing.assert_allclose(
        activations["t2"],
        np.array([[100.0, 120.0], [60.0, 80.0]], dtype=np.float32),
    )

    new_tables, _ = backward_fn(tables, opt_states, grads, indices)
    np.testing.assert_allclose(
        new_tables["t1"],
        np.array(
            [[0.9, 1.9], [2.9, 3.9], [4.8, 5.8], [6.8, 7.8]],
            dtype=np.float32,
        ),
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        new_tables["t2"],
        np.array(
            [[9.7, 19.7], [29.9, 39.9], [49.7, 59.7], [69.9, 79.9]],
            dtype=np.float32,
        ),
        rtol=1e-5,
    )

    @jax.jit
    def backward_with_residuals_fn(
        tables_arg, states_arg, grads_arg, residuals_arg
    ):
      return nn.apply_and_update(
          tables_arg,
          states_arg,
          grad_output=grads_arg,
          optimizer=optimizers,
          residuals=residuals_arg,
      )

    new_tables_res, _ = backward_with_residuals_fn(
        tables, opt_states, grads, residuals
    )
    np.testing.assert_allclose(
        new_tables_res["t1"], new_tables["t1"], rtol=1e-5
    )
    np.testing.assert_allclose(
        new_tables_res["t2"], new_tables["t2"], rtol=1e-5
    )

    forward_hlo = forward_fn.lower(tables, indices).as_text(dialect="hlo")
    backward_hlo = backward_fn.lower(
        tables, opt_states, grads, indices
    ).as_text(dialect="hlo")
    forward_sc_computations = [
        line
        for line in forward_hlo.splitlines()
        if "xla_metadata_call" in line and line.strip().endswith("{")
    ]
    backward_sc_computations = [
        line
        for line in backward_hlo.splitlines()
        if "xla_metadata_call" in line and line.strip().endswith("{")
    ]
    self.assertLen(forward_sc_computations, 1)
    self.assertLen(backward_sc_computations, 1)

  def test_apply_and_update_with_residuals_skips_preprocessing_stages(self):
    stage_calls = {"prepare_backward": 0, "partition": 0, "scatter": 0}

    class CountingStrategy(nn.strategy.DenseLookupStrategy):

      @override
      def prepare_backward(self, *args, **kwargs):
        stage_calls["prepare_backward"] += 1
        return super().prepare_backward(*args, **kwargs)

      @override
      def partition_and_sort_ids(self, *args, **kwargs):
        stage_calls["partition"] += 1
        return super().partition_and_sort_ids(*args, **kwargs)

      @override
      def scatter_ids(self, *args, **kwargs):
        stage_calls["scatter"] += 1
        return super().scatter_ids(*args, **kwargs)

    strat = CountingStrategy()
    table = jnp.array(
        [[10.0, 10.0], [20.0, 20.0], [30.0, 30.0], [40.0, 40.0]],
        dtype=jnp.float32,
    )
    indices = jnp.array([[0, 1], [2, 3]], dtype=jnp.int32)
    grad_output = jnp.array([[1.0, 1.0], [2.0, 2.0]], dtype=jnp.float32)

    _, residuals = nn.lookup(table, indices, strategy=strat, combiner="sum")
    self.assertEqual(stage_calls["partition"], 1)
    self.assertEqual(stage_calls["scatter"], 1)

    opt = optimizer.SGD(learning_rate=0.1)
    opt_state = opt.init(table)
    new_table, _ = nn.apply_and_update(
        table,
        opt_state,
        grad_output=grad_output,
        optimizer=opt,
        strategy=strat,
        combiner="sum",
        residuals=residuals,
    )

    self.assertEqual(stage_calls["prepare_backward"], 0)
    self.assertEqual(stage_calls["partition"], 1)
    self.assertEqual(stage_calls["scatter"], 1)
    expected_table = np.array(
        [[9.9, 9.9], [19.9, 19.9], [29.8, 29.8], [39.8, 39.8]],
        dtype=np.float32,
    )
    np.testing.assert_allclose(new_table, expected_table, rtol=1e-5)

  def test_apply_and_update_with_residuals_ragged(self):
    table = jnp.array(
        [[10.0, 10.0], [20.0, 20.0], [30.0, 30.0], [40.0, 40.0]],
        dtype=jnp.float32,
    )
    values = jnp.array([0, 1, 2, 3], dtype=jnp.int32)
    row_splits = jnp.array([0, 1, 4], dtype=jnp.int32)
    grad_output = jnp.array([[1.0, 1.0], [2.0, 2.0]], dtype=jnp.float32)

    strat = nn.strategy.RaggedLookupStrategy()
    _, residuals = nn.lookup(
        table, (values, row_splits), strategy=strat, combiner="sum"
    )
    opt = optimizer.SGD(learning_rate=0.1)
    opt_state = opt.init(table)

    new_table, _ = nn.apply_and_update(
        table,
        opt_state,
        grad_output=grad_output,
        optimizer=opt,
        strategy=strat,
        combiner="sum",
        residuals=residuals,
    )
    expected_table = np.array(
        [[9.9, 9.9], [19.8, 19.8], [29.8, 29.8], [39.8, 39.8]],
        dtype=np.float32,
    )
    np.testing.assert_allclose(new_table, expected_table, rtol=1e-5)

  def test_apply_and_update_requires_indices_or_residuals(self):
    table = jnp.zeros((4, 2), dtype=jnp.float32)
    grad_output = jnp.zeros((2, 2), dtype=jnp.float32)
    opt = optimizer.SGD(learning_rate=0.1)
    opt_state = opt.init(table)
    with self.assertRaisesRegex(
        ValueError, "Either `indices` or `residuals` must be provided"
    ):
      nn.apply_and_update(
          table,
          opt_state,
          grad_output=grad_output,
          optimizer=opt,
      )

  def test_lookup_and_serving_quantized(self):
    fixed_cfg = nn.FixedQuantizationConfig(
        min_value=0.0, max_value=15.0, num_buckets=256
    )
    table = jnp.broadcast_to(
        jnp.array([[0.0], [5.0], [16.0], [25.0]], dtype=jnp.float32), (4, 4)
    )
    expected = np.broadcast_to(
        np.array([[15.0], [20.0]], dtype=np.float32), (2, 4)
    )

    dense_acts, _ = nn.lookup(
        table,
        jnp.array([[0, 2], [1, 3]], dtype=jnp.int32),
        quantization_config=fixed_cfg,
    )
    np.testing.assert_allclose(dense_acts, expected, rtol=1e-5, atol=1e-5)

    ragged_acts, _ = nn.lookup(
        table,
        (
            jnp.array([0, 2, 1, 3], dtype=jnp.int32),
            jnp.array([0, 2, 4], dtype=jnp.int32),
        ),
        strategy=nn.strategy.RaggedLookupStrategy(),
        quantization_config=fixed_cfg,
    )
    np.testing.assert_allclose(ragged_acts, expected, rtol=1e-5, atol=1e-5)

    serving_acts = nn.lookup_serving(
        table,
        jnp.array([0, 2, 1, 3], dtype=jnp.int32),
        jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        batch_size=2,
        quantization_config=fixed_cfg,
    )
    np.testing.assert_allclose(serving_acts, expected, rtol=1e-5, atol=1e-5)

    # Trace-test DedupedCsrLookupStrategy (uses TPU-only `sc_sparse_gather`).
    pad = int(jnp.iinfo(jnp.int32).max)
    csr_jaxpr = jax.make_jaxpr(
        lambda t, inp: nn.lookup(
            t,
            inp,
            strategy=nn.strategy.DedupedCsrLookupStrategy(
                local_batch_size=2,
                max_ids_per_device=8,
                max_unique_ids_per_device=8,
            ),
            quantization_config=fixed_cfg,
        )[0]
    )(
        table,
        (
            jnp.array([3, 8, 8, 8, 8, 8, 8, 8], dtype=jnp.int32),
            jnp.array([0, 1, 2] + [pad] * 5, dtype=jnp.int32),
            jnp.array([0, 0, 1] + [pad] * 5, dtype=jnp.int32),
            jnp.array([0.5, 0.5, 1.0] + [0.0] * 5, dtype=jnp.float32),
        ),
    )
    self.assertIn("_simulate_fixed", str(csr_jaxpr))

    absmax_cfg = nn.AbsmaxQuantizationConfig(num_buckets=256)
    absmax_table = jnp.array(
        [[2.0, -1.0, 0.5, -0.25], [0.0, 0.0, 0.0, 0.0]], dtype=jnp.float32
    )
    absmax_idx = jnp.array([[0, 1]], dtype=jnp.int32)
    absmax_acts, _ = nn.lookup(
        absmax_table, absmax_idx, quantization_config=absmax_cfg
    )
    np.testing.assert_allclose(
        absmax_acts,
        np.array([[2.0, -126.0 / 127.0, 64.0 / 127.0, -32.0 / 127.0]]),
        rtol=1e-5,
        atol=1e-5,
    )
    grad_table = jax.grad(
        lambda t: jnp.sum(
            nn.lookup(t, absmax_idx, quantization_config=absmax_cfg)[0]
        )
    )(absmax_table)
    np.testing.assert_allclose(
        grad_table, np.ones((2, 4), dtype=np.float32), rtol=1e-6
    )

  def test_lookup_quantized_mixed_pytree_and_hlo(self):
    fixed_cfg = nn.FixedQuantizationConfig(
        min_value=0.0, max_value=15.0, num_buckets=256
    )
    absmax_cfg = nn.AbsmaxQuantizationConfig(num_buckets=256)
    table = jnp.array(
        [[2.0, -1.0, 0.5, -0.25], [20.0, -10.0, 5.0, -2.5]], dtype=jnp.float32
    )
    idx = jnp.array([[0, 1]], dtype=jnp.int32)
    tables = {"fixed": table, "absmax": table, "none": table}
    indices = {"fixed": idx, "absmax": idx, "none": idx}
    qconfigs = {"fixed": fixed_cfg, "absmax": absmax_cfg, "none": None}

    forward_fn = jax.jit(
        lambda t, i: nn.lookup(t, i, quantization_config=qconfigs)
    )
    acts, _ = forward_fn(tables, indices)
    np.testing.assert_allclose(
        acts["fixed"],
        np.array([[17.0, 0.0, 5.0 + 9.0 / 17.0, 0.0]], dtype=np.float32),
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        acts["absmax"],
        11.0
        * np.array(
            [[2.0, -126.0 / 127.0, 64.0 / 127.0, -32.0 / 127.0]],
            dtype=np.float32,
        ),
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        acts["none"],
        np.array([[22.0, -11.0, 5.5, -2.75]], dtype=np.float32),
        rtol=1e-5,
        atol=1e-5,
    )

    hlo_text = forward_fn.lower(tables, indices).as_text("hlo")
    sc_comps = {
        name: body
        for name, body in _parse_hlo_computations(hlo_text).items()
        if "xla_metadata_call" in name
    }
    self.assertLen(sc_comps, 1)
    sc_body = next(iter(sc_comps.values()))
    self.assertIn("floor(", sc_body)
    self.assertIn("clamp(", sc_body)
    self.assertIn("reduce(", sc_body)

  def test_lookup_quantized_validation_errors(self):
    indices = jnp.array([[0, 1], [2, 3]], dtype=jnp.int32)
    fixed_cfg = nn.FixedQuantizationConfig(
        min_value=0.0, max_value=15.0, num_buckets=256
    )

    with self.assertRaisesRegex(TypeError, "quantization_config"):
      nn.lookup(
          jnp.ones((4, 8), dtype=jnp.float32),
          indices,
          quantization_config=cast(Any, (0.0, 15.0, 256)),
      )

    with self.assertRaisesRegex(ValueError, "PallasServingLookupStrategy"):
      nn.lookup_serving(
          jnp.ones((4, 8), dtype=jnp.float32),
          jnp.array([0, 1], dtype=jnp.int32),
          is_univalent=True,
          strategy=nn.strategy.PallasServingLookupStrategy(is_univalent=True),
          quantization_config=fixed_cfg,
      )

    with self.assertRaisesRegex(
        ValueError, "Quantization is not supported for bfloat16"
    ):
      nn.lookup(
          jnp.ones((4, 16), dtype=jnp.bfloat16),
          indices,
          quantization_config=fixed_cfg,
      )

    with self.assertRaisesRegex(ValueError, "1D scalar embeddings"):
      nn.lookup(
          jnp.ones((4, 1), dtype=jnp.float32),
          indices,
          quantization_config=nn.AbsmaxQuantizationConfig(num_buckets=256),
      )


if __name__ == "__main__":
  absltest.main()
