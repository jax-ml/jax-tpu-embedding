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
import functools
from typing import Tuple
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.extend.mlir import ir
import jax.numpy as jnp
from jax_tpu_embedding.sparsecore.lib.core import input_preprocessing
from jax_tpu_embedding.sparsecore.lib.core.primitives import sparse_dense_matmul_grad_with_ftrl
from jax_tpu_embedding.sparsecore.lib.nn.tests import test_utils
from jax_tpu_embedding.sparsecore.utils import utils
import numpy as np


_BATCH_SIZE = 16
_VOCAB_SIZE = 32
_EMB_SIZE = 8


class SparseDenseMatmulGradWithFtrlTest(parameterized.TestCase):
  row_pointers = np.array([0, 1, 2, 4], dtype=np.int32)
  sample_ids = np.array([0, 1, 2, 3], dtype=np.int32)
  embedding_ids = np.array([0, 1, 2, 3], dtype=np.int32)
  gains = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)

  embedding_table = np.array(
      [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], dtype=np.float32
  )
  accumulator = np.array(
      [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], dtype=np.float32
  )
  linear = np.array(
      [[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]], dtype=np.float32
  )
  activations_grad = np.array(
      [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], dtype=np.float32
  )

  learning_rate = np.float32(0.01)
  learning_rate_power = np.float32(-0.5)
  l1_regularization_strength = np.float32(0.0)
  l2_regularization_strength = np.float32(0.0)
  beta = np.float32(0.0)
  multiply_linear_by_learning_rate = np.bool(False)

  max_ids_per_partition = 16
  max_unique_ids_per_partition = 16

  _BASE_TEST_PARAMS = dict(
      row_pointers=row_pointers,
      sample_ids=sample_ids,
      embedding_ids=embedding_ids,
      gains=gains,
      embedding_table=embedding_table,
      accumulator=accumulator,
      linear=linear,
      activations_grad=activations_grad,
      learning_rate=learning_rate,
      learning_rate_power=learning_rate_power,
      l1_regularization_strength=l1_regularization_strength,
      l2_regularization_strength=l2_regularization_strength,
      beta=beta,
      max_ids_per_partition=max_ids_per_partition,
      max_unique_ids_per_partition=max_unique_ids_per_partition,
      multiply_linear_by_learning_rate=multiply_linear_by_learning_rate,
  )

  @parameterized.named_parameters(
      dict(
          testcase_name="row_pointers_dtype_is_not_np.int32",
          **{
              **_BASE_TEST_PARAMS,
              "row_pointers": row_pointers.astype(np.float32),
          },
      ),
      dict(
          testcase_name="sample_ids_dtype_is_not_np.int32",
          **{**_BASE_TEST_PARAMS, "sample_ids": sample_ids.astype(np.float32)},
      ),
      dict(
          testcase_name="embedding_ids_dtype_is_not_np.int32",
          **{
              **_BASE_TEST_PARAMS,
              "embedding_ids": embedding_ids.astype(np.float32),
          },
      ),
      dict(
          testcase_name="gains_dtype_is_not_np.float32",
          **{**_BASE_TEST_PARAMS, "gains": gains.astype(np.int32)},
      ),
      dict(
          testcase_name="embedding_table_dtype_is_not_np.float32",
          **{
              **_BASE_TEST_PARAMS,
              "embedding_table": embedding_table.astype(np.int32),
          },
      ),
      dict(
          testcase_name="accumulator_is_not_np.float32",
          **{**_BASE_TEST_PARAMS, "accumulator": accumulator.astype(np.int32)},
      ),
      dict(
          testcase_name="linear_is_not_np.float32",
          **{**_BASE_TEST_PARAMS, "linear": linear.astype(np.int32)},
      ),
      dict(
          testcase_name="activations_grad_dtype_is_not_np.float32",
          **{
              **_BASE_TEST_PARAMS,
              "activations_grad": activations_grad.astype(np.int32),
          },
      ),
      dict(
          testcase_name="learning_rate_is_not_np.float32",
          **{**_BASE_TEST_PARAMS, "learning_rate": 1},
      ),
      dict(
          testcase_name="learning_rate_power_is_not_np.float32",
          **{**_BASE_TEST_PARAMS, "learning_rate_power": 1},
      ),
      dict(
          testcase_name="l1_regularization_strength_is_not_np.float32",
          **{**_BASE_TEST_PARAMS, "l1_regularization_strength": 1},
      ),
      dict(
          testcase_name="l2_regularization_strength_is_not_np.float32",
          **{**_BASE_TEST_PARAMS, "l2_regularization_strength": 1},
      ),
      dict(
          testcase_name="beta_is_not_np.float32",
          **{**_BASE_TEST_PARAMS, "beta": 1},
      ),
      dict(
          testcase_name="row_pointers_shape_rank_is_not_1",
          **{**_BASE_TEST_PARAMS, "row_pointers": np.array([[0, 1, 2, 3]])},
      ),
      dict(
          testcase_name=(
              "embedding_table_shape_does_not_match_accumulator_shape"
          ),
          **{
              **_BASE_TEST_PARAMS,
              "embedding_table": np.array([[1.0, 2.0, 3.0, 4.0]]),
          },
      ),
      dict(
          testcase_name="embedding_table_dim_is_not_2",
          **{
              **_BASE_TEST_PARAMS,
              "embedding_table": np.array([1.0, 2.0, 3.0, 4.0]),
              "accumulator": np.array([1.0, 2.0, 3.0, 4.0]),
              "linear": np.array([0.1, 0.2, 0.3, 0.4]),
          },
      ),
      dict(
          testcase_name="activations_grad_dim_is_not_2",
          **{
              **_BASE_TEST_PARAMS,
              "activations_grad": np.array([1.0, 2.0, 3.0]),
          },
      ),
      dict(
          testcase_name="embedding_table_width_does_not_match_grad_width",
          **{
              **_BASE_TEST_PARAMS,
              "embedding_table": np.array([[1.0, 2.0, 3.0]]),
              "accumulator": np.array([[1.0, 2.0, 3.0]]),
              "linear": np.array([[0.1, 0.2, 0.3]]),
              "activations_grad": np.array([[1.0, 2.0, 3.0, 4.0]]),
          },
      ),
      dict(
          testcase_name="max_ids_per_partition_is_less_than_or_equal_to_0",
          **{**_BASE_TEST_PARAMS, "max_ids_per_partition": 0},
      ),
      dict(
          testcase_name=(
              "max_unique_ids_per_partition_is_less_than_or_equal_to_0"
          ),
          **{**_BASE_TEST_PARAMS, "max_unique_ids_per_partition": 0},
      ),
  )
  def test_raising_value_error_while_evaluating_abstracts(
      self,
      row_pointers,
      sample_ids,
      embedding_ids,
      gains,
      embedding_table,
      accumulator,
      linear,
      activations_grad,
      learning_rate,
      learning_rate_power,
      l1_regularization_strength,
      l2_regularization_strength,
      beta,
      multiply_linear_by_learning_rate,
      max_ids_per_partition,
      max_unique_ids_per_partition,
  ):
    with self.assertRaises(ValueError):
      sparse_dense_matmul_grad_with_ftrl.tpu_sparse_dense_matmul_grad_with_ftrl_primitive.bind(
          row_pointers,
          sample_ids,
          embedding_ids,
          gains,
          1,  # num_minibatches_per_physical_sparse_core
          embedding_table,
          accumulator,
          linear,
          activations_grad,
          learning_rate,
          learning_rate_power,
          l1_regularization_strength,
          l2_regularization_strength,
          beta,
          multiply_linear_by_learning_rate=multiply_linear_by_learning_rate,
          max_ids_per_partition=max_ids_per_partition,
          max_unique_ids_per_partition=max_unique_ids_per_partition,
      )

  def _compute_ftrl(
      self,
      old_table_e_o: np.ndarray,
      grad_g: np.ndarray,
      old_accum_a_o: np.ndarray,
      old_linear_l_o: np.ndarray,
      lr_lambda: np.float32,
      lr_power_k: np.float32,
      l1_gamma1: np.float32,
      l2_gamma2: np.float32,
      beta_b: np.float32,
      mlr_flag: np.bool,
  ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Computes the updated FTRL states (embedding_table, accumulator, linear).

    Args:
      old_table_e_o: Old embedding table row.
      grad_g: Gradient for the row.
      old_accum_a_o: Old accumulator for the row.
      old_linear_l_o: Old linear term for the row.
      lr_lambda: Learning rate.
      lr_power_k: Learning rate power, used as exponent's negative: Ā_α ^ (-k).
      l1_gamma1: L1 regularization strength.
      l2_gamma2: L2 regularization strength.
      beta_b: Beta value.
      mlr_flag: Whether to use multiply linear by learning rate.

    Returns:
      A tuple containing the updated embedding table, accumulator, and linear
      term.
    """
    two = jnp.array(2.0, dtype=jnp.float32)
    zero = jnp.array(0.0, dtype=jnp.float32)

    # Accumulator
    a_new = old_accum_a_o + grad_g * grad_g

    # Power‑law terms
    p_old = jnp.power(old_accum_a_o, -lr_power_k)
    p_new = jnp.power(a_new, -lr_power_k)
    delta_p = p_new - p_old

    # Linear State
    new_linear_l_o = jnp.where(
        mlr_flag,
        # mlr = True
        old_linear_l_o + lr_lambda * grad_g - delta_p * old_table_e_o,
        # mlr == False
        old_linear_l_o + grad_g - (delta_p / lr_lambda) * old_table_e_o,
    )

    # Thresholding and Numerator
    l_threshold = jnp.where(mlr_flag, lr_lambda * l1_gamma1, l1_gamma1)
    numerator = jnp.sign(new_linear_l_o) * l_threshold - new_linear_l_o
    abs_l_new = jnp.abs(new_linear_l_o)

    # Denominator
    denominator = jnp.where(
        mlr_flag,
        # mlr = True
        p_new + two * lr_lambda * l2_gamma2 + beta_b,
        # mlr == False
        (p_new + beta_b) / lr_lambda + two * l2_gamma2,
    )

    # Weight update
    w_new = jnp.where(abs_l_new > l_threshold, numerator / denominator, zero)

    return (
        np.asarray(w_new, dtype=np.float32),
        np.asarray(a_new, dtype=np.float32),
        np.asarray(new_linear_l_o, dtype=np.float32),
    )

  def _shard_table(self, table):
    """Shards a dense table for SparseCore input."""
    return utils.shard_emb_table(
        table,
        num_devices=1,
        num_sc_per_device=utils.num_sparsecores_per_device(),
    )

  def _unshard_table(self, table):
    """Unshards a table from SparseCore output format."""
    return utils.unshard_emb_table(
        table, num_sc_per_device=utils.num_sparsecores_per_device()
    )

  def _compute_table_grad(
      self, inputs_ids, inputs_weights, activations_grad_samples
  ):
    """Computes the dense gradient for the embedding table."""
    inputs_ids_jnp = jnp.asarray(inputs_ids)
    inputs_weights_jnp = jnp.asarray(inputs_weights)
    activations_grad_samples_jnp = jnp.asarray(activations_grad_samples)

    batch_size = activations_grad_samples_jnp.shape[0]
    if inputs_ids_jnp.ndim == 2:  # [batch_size, features_per_sample]
      sample_lengths = jnp.array([inputs_ids_jnp.shape[1]] * batch_size)
    else:  # Fallback for 1D or other structures
      sample_lengths = jnp.array([len(sample) for sample in inputs_ids_jnp])

    rows = jnp.repeat(jnp.arange(batch_size), sample_lengths)
    cols = inputs_ids_jnp.flatten()
    vals = inputs_weights_jnp.flatten().reshape(-1, 1)

    emb_size = activations_grad_samples_jnp.shape[1]
    table_grad = jnp.zeros(shape=(_VOCAB_SIZE, emb_size), dtype=jnp.float32)
    table_grad = table_grad.at[cols, :].add(
        vals * activations_grad_samples_jnp[rows, :]
    )
    return np.asarray(table_grad)

  def _compute_table_grad_1d(
      self, inputs_ids, inputs_weights, activations_grad_samples
  ):
    inputs_ids_jnp = jnp.asarray(inputs_ids)
    inputs_weights_jnp = jnp.asarray(inputs_weights)
    activations_grad_samples_jnp = jnp.asarray(activations_grad_samples)

    batch_size = activations_grad_samples_jnp.shape[0]
    sample_lengths = jnp.array([inputs_ids_jnp.shape[1]] * batch_size)

    rows = jnp.repeat(jnp.arange(batch_size), sample_lengths)
    cols = inputs_ids_jnp.flatten()
    vals = inputs_weights_jnp.flatten()

    table_grad = jnp.zeros(shape=(_VOCAB_SIZE,), dtype=jnp.float32)
    table_grad = table_grad.at[cols].add(
        vals * activations_grad_samples_jnp[rows]
    )
    return np.asarray(table_grad)

  @parameterized.named_parameters(
      # 8 floats is the HBM word size. 5 and 21 are not multiples of it, and
      # exercise the sub-word and multi-word-with-remainder cases respectively.
      dict(
          testcase_name="no_clipping_dim_8",
          min_value=None,
          max_value=None,
          emb_size=_EMB_SIZE,
      ),
      dict(
          testcase_name="no_clipping_dim_5",
          min_value=None,
          max_value=None,
          emb_size=5,
      ),
      dict(
          testcase_name="no_clipping_dim_21",
          min_value=None,
          max_value=None,
          emb_size=21,
      ),
      dict(
          testcase_name="clipping_dim_8",
          min_value=2.0,
          max_value=12.0,
          emb_size=_EMB_SIZE,
      ),
      dict(
          testcase_name="clipping_dim_5",
          min_value=2.0,
          max_value=12.0,
          emb_size=5,
      ),
      dict(
          testcase_name="clipping_dim_21",
          min_value=2.0,
          max_value=12.0,
          emb_size=21,
      ),
  )
  def test_ftrl_optimizer_update(self, min_value, max_value, emb_size: int):
    test_utils.skip_if_unpadded_width_unsupported(self, emb_size)
    # Arrange
    input_tensor = np.array(
        [
            [5],
            [3],
            [9],
            [1],
            [6],
            [12],
            [0],
            [4],
            [15],
            [13],
            [11],
            [7],
            [8],
            [14],
            [2],
            [10],
        ],
        dtype=np.int32,
    )
    input_weights = np.array(
        [[1.0] for _ in range(16)],
        dtype=np.float32,
    )

    global_devices = np.array([mock.create_autospec(jax.Device)])
    mesh = jax.sharding.Mesh(global_devices, "x")
    (
        lhs_row_pointers,
        lhs_local_embedding_ids,
        lhs_local_sample_ids,
        lhs_gains,
    ) = input_preprocessing.preprocess_sparse_dense_matmul_input(
        input_tensor,
        input_weights,
        mesh,
        max_ids_per_partition=16,
        max_unique_ids_per_partition=64,
        num_sc_per_device=utils.num_sparsecores_per_device(),
        sc_simd_width=utils.sparsecore_simd_width(),
        hbm_word_size_in_4b=utils.hbm_word_size_in_4b(),
    )

    # Row i of the table is filled with i + 1.
    embedding_table = test_utils.row_id_initializer(
        (_VOCAB_SIZE, emb_size), offset=1
    )
    embedding_table_sharded = self._shard_table(embedding_table)

    accumulator = jnp.full(embedding_table.shape, 0.002, np.float32)
    accumulator_sharded = self._shard_table(np.asarray(accumulator))

    linear = jnp.full(embedding_table.shape, 0.004, np.float32)
    linear_sharded = self._shard_table(np.asarray(linear))

    learning_rate = np.float32(0.1)
    learning_rate_power = np.float32(-0.05)
    l1_regularization_strength = np.float32(2.0)
    l2_regularization_strength = np.float32(3.0)
    beta = np.float32(0.5)
    multiply_linear_by_learning_rate = np.bool_(False)

    activations_grad = jnp.full((_BATCH_SIZE, emb_size), 0.012, np.float32)

    table_grad = self._compute_table_grad(
        input_tensor, input_weights, activations_grad
    )

    # Compute the expected values on CPU while the primitive runs on TPU.
    # The optimizer only applies a sparse update: only rows involved in the
    # forward pass are updated.
    sparse_rows = jnp.unique(input_tensor.flatten())
    sparse_update_mask = jnp.zeros(embedding_table.shape, dtype=jnp.bool)
    sparse_update_mask = sparse_update_mask.at[sparse_rows, :].set(True)

    expected_embedding_table, expected_accumulator, expected_linear = (
        self._compute_ftrl(
            np.asarray(embedding_table),
            np.asarray(table_grad),
            np.asarray(accumulator),
            np.asarray(linear),
            learning_rate,
            learning_rate_power,
            l1_regularization_strength,
            l2_regularization_strength,
            beta,
            multiply_linear_by_learning_rate,
        )
    )

    expected_embedding_table = jnp.clip(
        expected_embedding_table, min_value, max_value
    )

    # Restore unaffected rows.
    expected_embedding_table = jnp.where(
        sparse_update_mask, expected_embedding_table, embedding_table
    )
    expected_accumulator = jnp.where(
        sparse_update_mask, expected_accumulator, accumulator
    )
    expected_linear = jnp.where(sparse_update_mask, expected_linear, linear)

    # Act
    updated_table, updated_accumulator, updated_linear = (
        sparse_dense_matmul_grad_with_ftrl.tpu_sparse_dense_matmul_grad_with_ftrl_primitive.bind(
            lhs_row_pointers,
            lhs_local_embedding_ids,
            lhs_local_sample_ids,
            lhs_gains,
            1,  # num_minibatches_per_physical_sparse_core
            embedding_table_sharded[0],
            accumulator_sharded[0],
            linear_sharded[0],
            activations_grad,
            learning_rate,
            learning_rate_power,
            l1_regularization_strength,
            l2_regularization_strength,
            beta,
            multiply_linear_by_learning_rate=multiply_linear_by_learning_rate,
            max_ids_per_partition=16,
            max_unique_ids_per_partition=16,
            computation_name=f"optimizer_test_computation_dim_{emb_size}",
            sharding_strategy=1,
            min_value=min_value,
            max_value=max_value,
        )
    )

    # Assert
    updated_table_unsharded = self._unshard_table(
        updated_table[jnp.newaxis, :, :]
    )
    updated_accumulator_unsharded = self._unshard_table(
        updated_accumulator[jnp.newaxis, :, :]
    )
    updated_linear_unsharded = self._unshard_table(
        updated_linear[jnp.newaxis, :, :]
    )

    # Note that expected values are computed on CPU while the primitive
    # runs on TPU.
    np.testing.assert_allclose(
        expected_accumulator, updated_accumulator_unsharded, atol=1e-5
    )
    np.testing.assert_allclose(
        expected_linear, updated_linear_unsharded, atol=1e-5
    )
    np.testing.assert_allclose(
        expected_embedding_table, updated_table_unsharded, atol=1e-5
    )

  def test_ftrl_optimizer_update_1d(self):
    input_tensor = np.array(
        [[i % _VOCAB_SIZE] for i in range(32)],
        dtype=np.int32,
    )
    input_weights = np.array(
        [[1.0] for _ in range(32)],
        dtype=np.float32,
    )

    global_devices = np.array([mock.create_autospec(jax.Device)])
    mesh = jax.sharding.Mesh(global_devices, "x")
    (
        lhs_row_pointers,
        lhs_local_embedding_ids,
        lhs_local_sample_ids,
        lhs_gains,
    ) = input_preprocessing.preprocess_sparse_dense_matmul_input(
        input_tensor,
        input_weights,
        mesh,
        max_ids_per_partition=16,
        max_unique_ids_per_partition=64,
        num_sc_per_device=utils.num_sparsecores_per_device(),
        sc_simd_width=utils.sparsecore_simd_width(),
        hbm_word_size_in_4b=utils.hbm_word_size_in_4b(),
    )

    embedding_table = np.arange(1, _VOCAB_SIZE + 1, dtype=np.float32)
    embedding_table_sharded = self._shard_table(embedding_table)

    accumulator = jnp.full(embedding_table.shape, 0.002, np.float32)
    accumulator_sharded = self._shard_table(np.asarray(accumulator))

    linear = jnp.full(embedding_table.shape, 0.004, np.float32)
    linear_sharded = self._shard_table(np.asarray(linear))

    learning_rate = np.float32(0.1)
    learning_rate_power = np.float32(-0.05)
    l1_regularization_strength = np.float32(2.0)
    l2_regularization_strength = np.float32(3.0)
    beta = np.float32(0.5)
    multiply_linear_by_learning_rate = np.bool_(False)

    activations_grad = jnp.full((32,), 0.012, np.float32)

    table_grad = self._compute_table_grad_1d(
        input_tensor, input_weights, activations_grad
    )

    sparse_rows = jnp.unique(input_tensor.flatten())
    sparse_update_mask = jnp.zeros(embedding_table.shape, dtype=jnp.bool_)
    sparse_update_mask = sparse_update_mask.at[sparse_rows].set(True)

    expected_embedding_table, expected_accumulator, expected_linear = (
        self._compute_ftrl(
            np.asarray(embedding_table)[:, np.newaxis],
            np.asarray(table_grad)[:, np.newaxis],
            np.asarray(accumulator)[:, np.newaxis],
            np.asarray(linear)[:, np.newaxis],
            learning_rate,
            learning_rate_power,
            l1_regularization_strength,
            l2_regularization_strength,
            beta,
            multiply_linear_by_learning_rate,
        )
    )
    expected_embedding_table = expected_embedding_table.squeeze(-1)
    expected_accumulator = expected_accumulator.squeeze(-1)
    expected_linear = expected_linear.squeeze(-1)

    expected_embedding_table = jnp.where(
        sparse_update_mask, expected_embedding_table, embedding_table
    )
    expected_accumulator = jnp.where(
        sparse_update_mask, expected_accumulator, accumulator
    )
    expected_linear = jnp.where(sparse_update_mask, expected_linear, linear)

    tpu_ftrl = (
        sparse_dense_matmul_grad_with_ftrl
        .tpu_sparse_dense_matmul_grad_with_ftrl_primitive.bind
    )

    updated_table, updated_accumulator, updated_linear = tpu_ftrl(
        lhs_row_pointers,
        lhs_local_embedding_ids,
        lhs_local_sample_ids,
        lhs_gains,
        1,
        embedding_table_sharded[0],
        accumulator_sharded[0],
        linear_sharded[0],
        activations_grad,
        learning_rate,
        learning_rate_power,
        l1_regularization_strength,
        l2_regularization_strength,
        beta,
        multiply_linear_by_learning_rate=multiply_linear_by_learning_rate,
        max_ids_per_partition=16,
        max_unique_ids_per_partition=64,
        computation_name="optimizer_test_computation_1d",
        sharding_strategy=1,
    )

    updated_table_unsharded = self._unshard_table(updated_table[jnp.newaxis, :])
    updated_accumulator_unsharded = self._unshard_table(
        updated_accumulator[jnp.newaxis, :]
    )
    updated_linear_unsharded = self._unshard_table(
        updated_linear[jnp.newaxis, :]
    )

    np.testing.assert_allclose(
        expected_accumulator, updated_accumulator_unsharded, atol=1e-5
    )
    np.testing.assert_allclose(
        expected_linear, updated_linear_unsharded, atol=1e-5
    )
    np.testing.assert_allclose(
        expected_embedding_table, updated_table_unsharded, atol=1e-5
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="default",
          minibatching_mode=None,
          enable_minibatching=False,
          expected_mode="disabled",
      ),
      dict(
          testcase_name="disabled",
          minibatching_mode="disabled",
          enable_minibatching=False,
          expected_mode="disabled",
      ),
      dict(
          testcase_name="host",
          minibatching_mode="host",
          enable_minibatching=True,
          expected_mode="host",
      ),
      dict(
          testcase_name="device",
          minibatching_mode="device",
          enable_minibatching=True,
          expected_mode="device",
      ),
  )
  def test_sc_emb_backward_pass_lowering_has_minibatching_mode(
      self,
      minibatching_mode: str | None,
      enable_minibatching: bool,
      expected_mode: str,
  ):
    ids = jax.ShapeDtypeStruct((16,), jnp.int32)
    gains = jax.ShapeDtypeStruct((16,), jnp.float32)
    table = jax.ShapeDtypeStruct((_VOCAB_SIZE, _EMB_SIZE), jnp.float32)
    grad = jax.ShapeDtypeStruct((_BATCH_SIZE, _EMB_SIZE), jnp.float32)
    bind_kwargs: dict[str, int | str | bool] = {
        "multiply_linear_by_learning_rate": False,
        "max_ids_per_partition": 16,
        "max_unique_ids_per_partition": 16,
        "enable_minibatching": enable_minibatching,
    }
    if minibatching_mode is not None:
      bind_kwargs["minibatching_mode"] = minibatching_mode
    lowered = jax.jit(
        functools.partial(
            sparse_dense_matmul_grad_with_ftrl.tpu_sparse_dense_matmul_grad_with_ftrl_primitive.bind,
            **bind_kwargs,
        )
    ).lower(
        ids,
        ids,
        ids,
        gains,
        np.int32(1),
        table,
        table,
        table,
        grad,
        np.float32(0.01),
        np.float32(-0.5),
        np.float32(0.0),
        np.float32(0.0),
        np.float32(0.0),
    )
    module = lowered.compiler_ir()
    self.assertIsNotNone(module)
    with module.context:
      custom_calls = []
      for func in module.body.operations:
        for op in func.regions[0].blocks[0].operations:
          if op.operation.name == "stablehlo.custom_call":
            custom_calls.append(op)
      self.assertLen(custom_calls, 1)
      frontend_attrs = ir.DictAttr(
          custom_calls[0].attributes["mhlo.frontend_attributes"]
      )
      mode = ir.StringAttr(frontend_attrs["_xla_minibatching_mode"]).value
    self.assertEqual(mode, expected_mode)

  def test_sc_emb_backward_pass_invalid_minibatching_mode(self):
    ids = jax.ShapeDtypeStruct((16,), jnp.int32)
    gains = jax.ShapeDtypeStruct((16,), jnp.float32)
    table = jax.ShapeDtypeStruct((_VOCAB_SIZE, _EMB_SIZE), jnp.float32)
    grad = jax.ShapeDtypeStruct((_BATCH_SIZE, _EMB_SIZE), jnp.float32)
    with self.assertRaisesRegex(ValueError, "minibatching_mode must be one of"):
      jax.jit(
          functools.partial(
              sparse_dense_matmul_grad_with_ftrl.tpu_sparse_dense_matmul_grad_with_ftrl_primitive.bind,
              multiply_linear_by_learning_rate=False,
              max_ids_per_partition=16,
              max_unique_ids_per_partition=16,
              minibatching_mode="invalid",
          )
      ).lower(
          ids,
          ids,
          ids,
          gains,
          np.int32(1),
          table,
          table,
          table,
          grad,
          np.float32(0.01),
          np.float32(-0.5),
          np.float32(0.0),
          np.float32(0.0),
          np.float32(0.0),
      )


if __name__ == "__main__":
  absltest.main()
