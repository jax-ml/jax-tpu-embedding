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
"""Tests for SPAX optimizers verifying execution, math, and SparseCore lowering."""

from collections.abc import Callable
import functools
from typing import override

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental.scheduling_groups import xla_metadata_call
import jax.numpy as jnp
from jax_tpu_embedding.spax import optimizer
from jax_tpu_embedding.spax import primitives
from jax_tpu_embedding.spax.optimizer.base import FusedOptimizer
import numpy as np


class OptimizerTest(parameterized.TestCase):

  @override
  def setUp(self):
    super().setUp()
    # Standard hardware-friendly shapes for SC tiling (multiples of 8/128)
    self.vocab_size = 16
    self.dim = 128
    self.param = jnp.ones((self.vocab_size, self.dim), dtype=jnp.float32)
    self.scatter_indices = jnp.array([1, 3], dtype=jnp.int32)
    self.grad_vectors = jnp.full((2, self.dim), 5.0, dtype=jnp.float32)
    self.dense_grad = jnp.full(
        (self.vocab_size, self.dim), 2.0, dtype=jnp.float32
    )

  @parameterized.named_parameters(
      ("sgd", optimizer.SGD(learning_rate=0.1), 0.5, 0.8, 1e-5),
      (
          "adagrad",
          optimizer.AdaGrad(learning_rate=0.1, eps=1e-7),
          0.9,
          0.9,
          1e-5,
      ),
      (
          "adam",
          optimizer.Adam(learning_rate=0.001, b1=0.9, b2=0.999, eps=1e-8),
          0.999,
          0.999,
          1e-5,
      ),
      (
          "ftrl",
          optimizer.FTRL(learning_rate=0.1),
          0.8370793,
          0.74505836,
          1e-5,
      ),
  )
  def test_fused_optimizer_protocol_and_updates(
      self,
      opt: FusedOptimizer,
      expected_sparse_val: float,
      expected_dense_val: float,
      dense_atol: float,
  ):
    self.assertIsInstance(opt, FusedOptimizer)

    # 1. State initialization
    state = opt.init(self.param)

    # 2. Sparse active-row update (SparseCore in-place scatter)
    sparse_state = opt.prepare_step(state)
    new_param, _ = opt.apply_sparse_update(
        self.param, sparse_state, self.scatter_indices, self.grad_vectors
    )
    # Untouched rows must remain unchanged
    np.testing.assert_allclose(new_param[0], self.param[0], atol=1e-5)
    np.testing.assert_allclose(new_param[2], self.param[2], atol=1e-5)
    # Touched rows must be updated to exact expected values
    np.testing.assert_allclose(
        new_param[1],
        np.full((self.dim,), expected_sparse_val, dtype=np.float32),
        atol=1e-5,
    )
    np.testing.assert_allclose(
        new_param[3],
        np.full((self.dim,), expected_sparse_val, dtype=np.float32),
        atol=1e-5,
    )

    # 3. Full-table dense update
    dense_param, dense_state = opt.apply_update(
        self.param, state, self.dense_grad
    )
    np.testing.assert_allclose(
        dense_param,
        np.full(
            (self.vocab_size, self.dim),
            expected_dense_val,
            dtype=np.float32,
        ),
        atol=dense_atol,
    )
    if dense_state is not None:
      self.assertIsNotNone(dense_state)

  @parameterized.named_parameters(
      ("sgd", optimizer.SGD(learning_rate=0.1), 0.5),
      ("adagrad", optimizer.AdaGrad(learning_rate=0.1, eps=1e-7), 0.9),
      ("adam", optimizer.Adam(learning_rate=0.001), 0.999),
      ("ftrl", optimizer.FTRL(learning_rate=0.1), 0.8370793),
  )
  def test_row_update(self, opt: FusedOptimizer, expected_row_val: float):
    row_param = self.param[0]
    row_grad = self.grad_vectors[0]
    full_state = opt.init(self.param)
    if isinstance(full_state, optimizer.AdamState):
      row_state = optimizer.AdamState(
          full_state.m[0],
          full_state.v[0],
          full_state.count,
          full_state.step_size,
          full_state.scaled_eps,
      )
    elif isinstance(full_state, optimizer.FTRLState):
      row_state = optimizer.FTRLState(
          full_state.accumulator[0],
          full_state.linear[0],
      )
    elif full_state is not None:
      row_state = full_state[0]
    else:
      row_state = None

    new_row, _ = opt.apply_row_update(row_param, row_state, row_grad)
    np.testing.assert_allclose(
        new_row, np.full_like(row_param, expected_row_val), atol=1e-5
    )

  def test_sgd_math_parity(self):
    opt = optimizer.SGD(learning_rate=0.1)
    param = jnp.array([[10.0, 20.0] * 8], dtype=jnp.float32)  # dim = 16
    grad = jnp.array([[2.0, 4.0] * 8], dtype=jnp.float32)
    new_param, _ = opt.apply_update(param, None, grad)
    expected = np.array([[9.8, 19.6] * 8], dtype=np.float32)
    np.testing.assert_allclose(new_param, expected, atol=1e-5)

  def test_adagrad_math_parity(self):
    opt = optimizer.AdaGrad(learning_rate=0.1, eps=1e-7)
    param = jnp.zeros((1, 16), dtype=jnp.float32)
    state = opt.init(param)
    grad = jnp.full((1, 16), 2.0, dtype=jnp.float32)
    new_param, new_state = opt.apply_update(param, state, grad)
    expected_v = np.full((1, 16), 4.0, dtype=np.float32)
    expected_param = np.full((1, 16), -0.1, dtype=np.float32)
    np.testing.assert_allclose(new_state, expected_v, atol=1e-5)
    np.testing.assert_allclose(new_param, expected_param, atol=1e-5)

  def test_adam_math_parity(self):
    opt = optimizer.Adam(learning_rate=0.1, b1=0.9, b2=0.999, eps=1e-8)
    param = jnp.zeros((1, 16), dtype=jnp.float32)
    state = opt.init(param)
    grad = jnp.full((1, 16), 5.0, dtype=jnp.float32)
    new_param, new_state = opt.apply_update(param, state, grad)
    self.assertEqual(new_state.count, 1)
    np.testing.assert_allclose(new_state.m, np.full((1, 16), 0.5), atol=1e-5)
    np.testing.assert_allclose(new_state.v, np.full((1, 16), 0.025), atol=1e-5)
    np.testing.assert_allclose(
        new_param, np.full((1, 16), -0.1, dtype=np.float32), atol=1e-5
    )

  def _compute_ftrl(
      self,
      old_table_e_o: np.ndarray,
      grad_g: np.ndarray,
      old_accum_a_o: np.ndarray,
      old_linear_l_o: np.ndarray,
      lr_lambda: float,
      lr_power_k: float,
      l1_gamma1: float,
      l2_gamma2: float,
      beta_b: float,
      mlr_flag: bool,
  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reference FTRL calculation matching `jax_tpu_embedding.sparsecore`."""
    two = jnp.array(2.0, dtype=jnp.float32)
    zero = jnp.array(0.0, dtype=jnp.float32)

    a_new = old_accum_a_o + grad_g * grad_g
    p_old = jnp.power(old_accum_a_o, -lr_power_k)
    p_new = jnp.power(a_new, -lr_power_k)
    delta_p = p_new - p_old

    new_linear_l_o = jnp.where(
        mlr_flag,
        old_linear_l_o + lr_lambda * grad_g - delta_p * old_table_e_o,
        old_linear_l_o + grad_g - (delta_p / lr_lambda) * old_table_e_o,
    )

    l_threshold = jnp.where(mlr_flag, lr_lambda * l1_gamma1, l1_gamma1)
    numerator = jnp.sign(new_linear_l_o) * l_threshold - new_linear_l_o
    abs_l_new = jnp.abs(new_linear_l_o)

    denominator = jnp.where(
        mlr_flag,
        p_new + two * lr_lambda * l2_gamma2 + beta_b,
        (p_new + beta_b) / lr_lambda + two * l2_gamma2,
    )

    w_new = jnp.where(abs_l_new > l_threshold, numerator / denominator, zero)
    return (
        np.asarray(w_new, dtype=np.float32),
        np.asarray(a_new, dtype=np.float32),
        np.asarray(new_linear_l_o, dtype=np.float32),
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="v1_primitive_test_mlr_false",
          row_offset=1,
          initial_accumulator_value=0.002,
          initial_linear_value=0.004,
          learning_rate=0.1,
          learning_rate_power=-0.05,
          l1_regularization_strength=2.0,
          l2_regularization_strength=3.0,
          beta=0.5,
          grad_val=0.012,
          multiply_linear_by_learning_rate=False,
      ),
      dict(
          testcase_name="v1_primitive_test_mlr_true",
          row_offset=1,
          initial_accumulator_value=0.002,
          initial_linear_value=0.004,
          learning_rate=0.1,
          learning_rate_power=-0.05,
          l1_regularization_strength=2.0,
          l2_regularization_strength=3.0,
          beta=0.5,
          grad_val=0.012,
          multiply_linear_by_learning_rate=True,
      ),
      dict(
          testcase_name="v1_custom_optimizer_test_mlr_false",
          row_offset=0,
          initial_accumulator_value=0.1,
          initial_linear_value=0.01,
          learning_rate=0.1,
          learning_rate_power=-0.5,
          l1_regularization_strength=0.001,
          l2_regularization_strength=0.002,
          beta=0.01,
          grad_val=0.01,
          multiply_linear_by_learning_rate=False,
      ),
      dict(
          testcase_name="v1_custom_optimizer_test_mlr_true",
          row_offset=0,
          initial_accumulator_value=0.1,
          initial_linear_value=0.01,
          learning_rate=0.1,
          learning_rate_power=-0.5,
          l1_regularization_strength=0.001,
          l2_regularization_strength=0.002,
          beta=0.01,
          grad_val=0.01,
          multiply_linear_by_learning_rate=True,
      ),
  )
  def test_ftrl_math_parity(
      self,
      row_offset: int,
      initial_accumulator_value: float,
      initial_linear_value: float,
      learning_rate: float,
      learning_rate_power: float,
      l1_regularization_strength: float,
      l2_regularization_strength: float,
      beta: float,
      grad_val: float,
      multiply_linear_by_learning_rate: bool,
  ):
    vocab_size = 32
    emb_size = 128
    input_ids = np.array(
        [5, 3, 9, 1, 6, 12, 0, 4, 15, 13, 11, 7, 8, 14, 2, 10],
        dtype=np.int32,
    )
    embedding_table = jnp.broadcast_to(
        jnp.arange(row_offset, vocab_size + row_offset, dtype=jnp.float32)[
            :, None
        ],
        (vocab_size, emb_size),
    )

    opt = optimizer.FTRL(
        learning_rate=learning_rate,
        learning_rate_power=learning_rate_power,
        initial_accumulator_value=initial_accumulator_value,
        initial_linear_value=initial_linear_value,
        l1_regularization_strength=l1_regularization_strength,
        l2_regularization_strength=l2_regularization_strength,
        beta=beta,
        multiply_linear_by_learning_rate=multiply_linear_by_learning_rate,
    )
    state = opt.init(embedding_table)

    grad_vectors = jnp.full(
        (len(input_ids), emb_size), grad_val, dtype=jnp.float32
    )
    table_grad = (
        jnp.zeros((vocab_size, emb_size), dtype=jnp.float32)
        .at[input_ids, :]
        .add(grad_vectors)
    )

    expected_table, expected_accum, expected_linear = self._compute_ftrl(
        np.asarray(embedding_table),
        np.asarray(table_grad),
        np.asarray(state.accumulator),
        np.asarray(state.linear),
        learning_rate,
        learning_rate_power,
        l1_regularization_strength,
        l2_regularization_strength,
        beta,
        multiply_linear_by_learning_rate,
    )

    # 1. Verify dense apply_update across all rows
    dense_param, dense_state = opt.apply_update(
        embedding_table, state, table_grad
    )
    np.testing.assert_allclose(
        dense_state.accumulator, expected_accum, atol=1e-5
    )
    np.testing.assert_allclose(dense_state.linear, expected_linear, atol=1e-5)
    np.testing.assert_allclose(dense_param, expected_table, atol=1e-5)

    # 2. Verify SparseCore apply_sparse_update on touched vs untouched rows
    sparse_rows = jnp.unique(input_ids)
    sparse_update_mask = (
        jnp.zeros(embedding_table.shape, dtype=jnp.bool_)
        .at[sparse_rows, :]
        .set(True)
    )
    expected_sparse_table = jnp.where(
        sparse_update_mask, expected_table, embedding_table
    )
    expected_sparse_accum = jnp.where(
        sparse_update_mask, expected_accum, state.accumulator
    )
    expected_sparse_linear = jnp.where(
        sparse_update_mask, expected_linear, state.linear
    )

    @jax.jit
    def apply_sparse_fn(p, s, idx, g):
      return opt.apply_sparse_update(p, s, idx, g)

    sparse_param, sparse_state = apply_sparse_fn(
        embedding_table, state, jnp.asarray(input_ids), grad_vectors
    )
    np.testing.assert_allclose(
        sparse_state.accumulator, expected_sparse_accum, atol=1e-5
    )
    np.testing.assert_allclose(
        sparse_state.linear, expected_sparse_linear, atol=1e-5
    )
    np.testing.assert_allclose(sparse_param, expected_sparse_table, atol=1e-5)

  def test_ftrl_invalid_args(self):
    with self.assertRaises(ValueError):
      optimizer.FTRL(initial_accumulator_value=0.0)
    with self.assertRaises(ValueError):
      optimizer.FTRL(learning_rate_power=0.0)
    with self.assertRaises(ValueError):
      optimizer.FTRL(l1_regularization_strength=-1.0)
    with self.assertRaises(ValueError):
      optimizer.FTRL(l2_regularization_strength=-1.0)

  @parameterized.named_parameters(
      ("sgd", optimizer.SGD, 0.1, 0.9),
      ("adagrad", optimizer.AdaGrad, 0.1, 0.9),
      ("adam", optimizer.Adam, 0.001, 0.999),
      (
          "ftrl",
          functools.partial(optimizer.FTRL, initial_accumulator_value=3.0),
          0.1,
          (1.9 - np.sqrt(3.0)) / 2.0,
      ),
      (
          "ftrl_l1_l2_scaled",
          functools.partial(
              optimizer.FTRL,
              initial_accumulator_value=3.0,
              l1_regularization_strength=0.2,
              l2_regularization_strength=1.0,
              multiply_linear_by_learning_rate=True,
          ),
          0.5,
          (0.1 - (0.5 - (2.0 - np.sqrt(3.0)))) / 3.0,
      ),
      (
          "ftrl_custom_power",
          functools.partial(
              optimizer.FTRL,
              learning_rate_power=-0.25,
              initial_accumulator_value=15.0,
          ),
          0.5,
          (2.0 * (2.0 - 15.0**0.25) - 1.0) / 4.0,
      ),
  )
  def test_explicit_sparsecore_scheduling_group(
      self,
      optimizer_cls: Callable[..., FusedOptimizer],
      learning_rate: float,
      expected_updated_val: float,
  ):
    # Verifies that apply_sparse_update can be placed inside an explicit
    # SparseCore scheduling group via @xla_metadata_call with a 0-D array lr.
    table_shape = (16, 128)
    param = jnp.ones(table_shape, dtype=jnp.float32)
    lr = jnp.array(learning_rate, dtype=jnp.float32)
    state = optimizer_cls(learning_rate=lr).init(param)
    scatter_indices = jnp.array([0, 2], dtype=jnp.int32)
    grad_vectors = jnp.ones((2, 128), dtype=jnp.float32)

    @jax.jit
    def apply_fn_sc(p, s, idx, g, step_lr):
      opt = optimizer_cls(learning_rate=step_lr)
      s = opt.prepare_step(s)

      @xla_metadata_call(compute_type="tpu_embedding", inlineable="false")
      def inner(p_, s_, idx_, g_):
        return opt.apply_sparse_update(p_, s_, idx_, g_)

      return inner(p, s, idx, g)

    lowered = apply_fn_sc.lower(param, state, scatter_indices, grad_vectors, lr)
    self.assertNotIn("f32[] negate(", lowered.as_text("hlo"))
    compiled = lowered.compile()
    new_param, _ = compiled(param, state, scatter_indices, grad_vectors, lr)
    np.testing.assert_allclose(
        new_param[0],
        np.full((128,), expected_updated_val, dtype=np.float32),
        atol=1e-5,
    )
    np.testing.assert_allclose(
        new_param[2],
        np.full((128,), expected_updated_val, dtype=np.float32),
        atol=1e-5,
    )
    np.testing.assert_allclose(new_param[1], param[1], atol=1e-5)

  @parameterized.named_parameters(
      # Gathers and scatters indexed by `scatter_indices` in each optimizer.
      ("sgd", optimizer.SGD(learning_rate=0.1), 1),
      ("adagrad", optimizer.AdaGrad(learning_rate=0.1), 3),
      ("adam", optimizer.Adam(learning_rate=0.001), 5),
      ("ftrl", optimizer.FTRL(learning_rate=0.1), 6),
  )
  def test_apply_sparse_update_pad_value(
      self, opt: FusedOptimizer, num_indexed_ops: int
  ):
    pad_value = 12345
    filter_attr = f'{primitives.FILTER_INDEX_FRONTEND_ATTR}="{pad_value}"'
    state = opt.prepare_step(opt.init(self.param))

    def lowered_hlo(**kwargs):
      return (
          jax.jit(functools.partial(opt.apply_sparse_update, **kwargs))
          .lower(self.param, state, self.scatter_indices, self.grad_vectors)
          .as_text("hlo")
      )

    # Every gather and scatter by `scatter_indices` skips `pad_value`.
    self.assertEqual(
        lowered_hlo(pad_value=pad_value).count(filter_attr), num_indexed_ops
    )
    # Without a pad value, nothing is filtered.
    self.assertNotIn(
        primitives.FILTER_INDEX_FRONTEND_ATTR, lowered_hlo(pad_value=None)
    )


if __name__ == "__main__":
  absltest.main()
