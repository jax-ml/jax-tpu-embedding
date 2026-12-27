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
from typing import override
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.extend.mlir import ir
import jax.numpy as jnp
from jax_tpu_embedding.sparsecore.lib.core import input_preprocessing
from jax_tpu_embedding.sparsecore.lib.core.primitives import sparse_dense_matmul_grad_with_laprop
from jax_tpu_embedding.sparsecore.lib.nn.tests import test_utils
from jax_tpu_embedding.sparsecore.utils import utils
import numpy as np


# Constants for the test.
_BATCH_SIZE = 16
_VOCAB_SIZE = 32
_EMB_SIZE = 8


class SparseDenseMatmulGradWithLapropTest(parameterized.TestCase):

  @override
  def setUp(self):
    super().setUp()
    self.num_sc_per_device = utils.num_sparsecores_per_device()
    self.sc_simd_width = utils.sparsecore_simd_width()
    self.hbm_word_size_in_4b = utils.hbm_word_size_in_4b()
    self._shard_table = functools.partial(
        utils.shard_emb_table,
        num_devices=1,
        num_sc_per_device=self.num_sc_per_device,
    )
    self._unshard_table = functools.partial(
        utils.unshard_emb_table, num_sc_per_device=self.num_sc_per_device
    )

  row_pointers = np.array([0, 1, 2, 4], dtype=np.int32)
  sample_ids = np.array([0, 1, 2, 3], dtype=np.int32)
  embedding_ids = np.array([0, 1, 2, 3], dtype=np.int32)
  gains = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
  embedding_table = np.array(
      [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], dtype=np.float32
  )
  mu = np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], dtype=np.float32)
  nu = np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], dtype=np.float32)
  activations_grad = np.array(
      [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], dtype=np.float32
  )
  learning_rate = 0.001
  b1 = np.float32(0.9)
  decay_rate = 0.95
  eps = np.float32(1e-8)
  max_ids_per_partition = 16
  max_unique_ids_per_partition = 16

  @parameterized.named_parameters(
      dict(
          testcase_name="row_pointers_dtype is not np.int32",
          row_pointers=row_pointers.astype(np.float32),
          sample_ids=sample_ids,
          embedding_ids=embedding_ids,
          gains=gains,
          embedding_table=embedding_table,
          mu=mu,
          nu=nu,
          activations_grad=activations_grad,
          learning_rate=learning_rate,
          b1=b1,
          decay_rate=decay_rate,
          eps=eps,
          max_ids_per_partition=max_ids_per_partition,
          max_unique_ids_per_partition=max_unique_ids_per_partition,
      ),
      dict(
          testcase_name="sample_ids_dtype is not np.int32",
          row_pointers=row_pointers,
          sample_ids=sample_ids.astype(np.float32),
          embedding_ids=embedding_ids,
          gains=gains,
          embedding_table=embedding_table,
          mu=mu,
          nu=nu,
          activations_grad=activations_grad,
          learning_rate=learning_rate,
          b1=b1,
          decay_rate=decay_rate,
          eps=eps,
          max_ids_per_partition=max_ids_per_partition,
          max_unique_ids_per_partition=max_unique_ids_per_partition,
      ),
      dict(
          testcase_name="embedding_ids_dtype is not np.int32",
          row_pointers=row_pointers,
          sample_ids=sample_ids,
          embedding_ids=embedding_ids.astype(np.float32),
          gains=gains,
          embedding_table=embedding_table,
          mu=mu,
          nu=nu,
          activations_grad=activations_grad,
          learning_rate=learning_rate,
          b1=b1,
          decay_rate=decay_rate,
          eps=eps,
          max_ids_per_partition=max_ids_per_partition,
          max_unique_ids_per_partition=max_unique_ids_per_partition,
      ),
      dict(
          testcase_name="gains_dtype is not np.float32",
          row_pointers=row_pointers,
          sample_ids=sample_ids,
          embedding_ids=embedding_ids,
          gains=gains.astype(np.int32),
          embedding_table=embedding_table,
          mu=mu,
          nu=nu,
          activations_grad=activations_grad,
          learning_rate=learning_rate,
          b1=b1,
          decay_rate=decay_rate,
          eps=eps,
          max_ids_per_partition=max_ids_per_partition,
          max_unique_ids_per_partition=max_unique_ids_per_partition,
      ),
      dict(
          testcase_name="embedding_table_dtype is not np.float32",
          row_pointers=row_pointers,
          sample_ids=sample_ids,
          embedding_ids=embedding_ids,
          gains=gains,
          embedding_table=embedding_table.astype(np.int32),
          mu=mu,
          nu=nu,
          activations_grad=activations_grad,
          learning_rate=learning_rate,
          b1=b1,
          decay_rate=decay_rate,
          eps=eps,
          max_ids_per_partition=max_ids_per_partition,
          max_unique_ids_per_partition=max_unique_ids_per_partition,
      ),
      dict(
          testcase_name="mu is not np.float32",
          row_pointers=row_pointers,
          sample_ids=sample_ids,
          embedding_ids=embedding_ids,
          gains=gains,
          embedding_table=embedding_table,
          mu=mu.astype(np.int32),
          nu=nu,
          activations_grad=activations_grad,
          learning_rate=learning_rate,
          b1=b1,
          decay_rate=decay_rate,
          eps=eps,
          max_ids_per_partition=max_ids_per_partition,
          max_unique_ids_per_partition=max_unique_ids_per_partition,
      ),
      dict(
          testcase_name="nu is not np.float32",
          row_pointers=row_pointers,
          sample_ids=sample_ids,
          embedding_ids=embedding_ids,
          gains=gains,
          embedding_table=embedding_table,
          mu=mu,
          nu=nu.astype(np.int32),
          activations_grad=activations_grad,
          learning_rate=learning_rate,
          b1=b1,
          decay_rate=decay_rate,
          eps=eps,
          max_ids_per_partition=max_ids_per_partition,
          max_unique_ids_per_partition=max_unique_ids_per_partition,
      ),
      dict(
          testcase_name="activations_grad_dtype is not np.float32",
          row_pointers=row_pointers,
          sample_ids=sample_ids,
          embedding_ids=embedding_ids,
          gains=gains,
          embedding_table=embedding_table,
          mu=mu,
          nu=nu,
          activations_grad=activations_grad.astype(np.int32),
          learning_rate=learning_rate,
          b1=b1,
          decay_rate=decay_rate,
          eps=eps,
          max_ids_per_partition=max_ids_per_partition,
          max_unique_ids_per_partition=max_unique_ids_per_partition,
      ),
      dict(
          testcase_name="b1 is not np.float32",
          row_pointers=row_pointers,
          sample_ids=sample_ids,
          embedding_ids=embedding_ids,
          gains=gains,
          embedding_table=embedding_table,
          mu=mu,
          nu=nu,
          activations_grad=activations_grad,
          learning_rate=learning_rate,
          b1=1,
          decay_rate=decay_rate,
          eps=eps,
          max_ids_per_partition=max_ids_per_partition,
          max_unique_ids_per_partition=max_unique_ids_per_partition,
      ),
      dict(
          testcase_name="decay_rate is not np.float32",
          row_pointers=row_pointers,
          sample_ids=sample_ids,
          embedding_ids=embedding_ids,
          gains=gains,
          embedding_table=embedding_table,
          mu=mu,
          nu=nu,
          activations_grad=activations_grad,
          learning_rate=learning_rate,
          b1=b1,
          decay_rate=1,
          eps=eps,
          max_ids_per_partition=max_ids_per_partition,
          max_unique_ids_per_partition=max_unique_ids_per_partition,
      ),
      dict(
          testcase_name="eps is not np.float32",
          row_pointers=row_pointers,
          sample_ids=sample_ids,
          embedding_ids=embedding_ids,
          gains=gains,
          embedding_table=embedding_table,
          mu=mu,
          nu=nu,
          activations_grad=activations_grad,
          learning_rate=learning_rate,
          b1=b1,
          decay_rate=decay_rate,
          eps=1,
          max_ids_per_partition=max_ids_per_partition,
          max_unique_ids_per_partition=max_unique_ids_per_partition,
      ),
      dict(
          testcase_name="row_pointers_shape rank is not 1",
          row_pointers=np.array([[0, 1, 2, 3]]),
          sample_ids=sample_ids,
          embedding_ids=embedding_ids,
          gains=gains,
          embedding_table=embedding_table,
          mu=mu,
          nu=nu,
          activations_grad=activations_grad,
          learning_rate=learning_rate,
          b1=b1,
          decay_rate=decay_rate,
          eps=eps,
          max_ids_per_partition=max_ids_per_partition,
          max_unique_ids_per_partition=max_unique_ids_per_partition,
      ),
      dict(
          testcase_name="embedding_table_shape doesn't match accumulator shape",
          row_pointers=row_pointers,
          sample_ids=sample_ids,
          embedding_ids=embedding_ids,
          gains=gains,
          embedding_table=np.array([[1.0, 2.0, 3.0, 4.0]]),
          mu=mu,
          nu=nu,
          activations_grad=activations_grad,
          learning_rate=learning_rate,
          b1=b1,
          decay_rate=decay_rate,
          eps=eps,
          max_ids_per_partition=max_ids_per_partition,
          max_unique_ids_per_partition=max_unique_ids_per_partition,
      ),
      dict(
          testcase_name="embedding_table_dim is not 2",
          row_pointers=row_pointers,
          sample_ids=sample_ids,
          embedding_ids=embedding_ids,
          gains=gains,
          embedding_table=np.array([1.0, 2.0, 3.0, 4.0]),
          mu=mu.astype(np.int32),
          nu=nu,
          activations_grad=activations_grad,
          learning_rate=learning_rate,
          b1=b1,
          decay_rate=decay_rate,
          eps=eps,
          max_ids_per_partition=max_ids_per_partition,
          max_unique_ids_per_partition=max_unique_ids_per_partition,
      ),
      dict(
          testcase_name="activations_grad_dim is not 2",
          row_pointers=row_pointers,
          sample_ids=sample_ids,
          embedding_ids=embedding_ids,
          gains=gains,
          embedding_table=embedding_table,
          mu=mu,
          nu=nu,
          activations_grad=np.array([1.0, 2.0, 3.0]),
          learning_rate=learning_rate,
          b1=b1,
          decay_rate=decay_rate,
          eps=eps,
          max_ids_per_partition=max_ids_per_partition,
          max_unique_ids_per_partition=max_unique_ids_per_partition,
      ),
      dict(
          testcase_name=(
              "embedding_table_activations_width doesn't match grad width"
          ),
          row_pointers=row_pointers,
          sample_ids=sample_ids,
          embedding_ids=embedding_ids,
          gains=gains,
          embedding_table=np.array([[1.0, 2.0, 3.0, 4.0]]),
          mu=mu,
          nu=nu,
          activations_grad=np.array([[1.0, 2.0, 3.0]]),
          learning_rate=learning_rate,
          b1=b1,
          decay_rate=decay_rate,
          eps=eps,
          max_ids_per_partition=max_ids_per_partition,
          max_unique_ids_per_partition=max_unique_ids_per_partition,
      ),
      dict(
          testcase_name="max_ids_per_partition is less than or equal to 0",
          row_pointers=row_pointers,
          sample_ids=sample_ids,
          embedding_ids=embedding_ids,
          gains=gains,
          embedding_table=embedding_table,
          mu=mu,
          nu=nu.astype(np.int32),
          activations_grad=activations_grad,
          learning_rate=learning_rate,
          b1=b1,
          decay_rate=decay_rate,
          eps=eps,
          max_ids_per_partition=0,
          max_unique_ids_per_partition=max_unique_ids_per_partition,
      ),
      dict(
          testcase_name=(
              "max_unique_ids_per_partition is less than or equal to 0"
          ),
          row_pointers=row_pointers,
          sample_ids=sample_ids,
          embedding_ids=embedding_ids,
          gains=gains,
          embedding_table=embedding_table,
          mu=mu,
          nu=nu,
          activations_grad=activations_grad,
          learning_rate=learning_rate,
          b1=b1,
          decay_rate=decay_rate,
          eps=eps,
          max_ids_per_partition=max_ids_per_partition,
          max_unique_ids_per_partition=0,
      ),
  )
  def test_raising_value_error_while_evaluating_abstracts(
      self,
      row_pointers,
      sample_ids,
      embedding_ids,
      gains,
      embedding_table,
      mu,
      nu,
      activations_grad,
      learning_rate,
      b1,
      decay_rate,
      eps,
      max_ids_per_partition,
      max_unique_ids_per_partition,
  ):
    with self.assertRaises(ValueError):
      sparse_dense_matmul_grad_with_laprop.tpu_sparse_dense_matmul_grad_with_laprop_primitive.bind(
          row_pointers,
          sample_ids,
          embedding_ids,
          gains,
          1,  # num_minibatches_per_physical_sparse_core
          embedding_table,
          mu,
          nu,
          activations_grad,
          learning_rate,
          b1,
          decay_rate,
          eps,
          max_ids_per_partition=max_ids_per_partition,
          max_unique_ids_per_partition=max_unique_ids_per_partition,
      )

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
  def test_laprop_optimizer_update(self, min_value, max_value, emb_size: int):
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
        num_sc_per_device=self.num_sc_per_device,
        sc_simd_width=self.sc_simd_width,
        hbm_word_size_in_4b=self.hbm_word_size_in_4b,
    )
    emb_table = test_utils.row_id_initializer((_VOCAB_SIZE, emb_size))
    emb_table_sharded = self._shard_table(emb_table)
    mu_init = jnp.full_like(emb_table_sharded[0], 0.002)
    nu_init = jnp.full_like(emb_table_sharded[0], 0.004)

    learning_rate = np.float32(0.1)
    b1 = np.float32(0.9)
    decay_rate = 0.95
    eps = np.float32(1e-8)

    z_grad = jnp.full(
        (
            _BATCH_SIZE,
            emb_size,
        ),
        0.01,
        np.float32,
    )

    def _compute_laprop(theta, g, mu, nu, alpha, beta_1, decay_rate, epsilon):
      grad_square = g * g + epsilon
      nu_new = decay_rate * nu + (1.0 - decay_rate) * grad_square
      update = g / jnp.sqrt(nu_new)
      mu_new = beta_1 * mu + jnp.sqrt(1.0 - beta_1**2) * update
      theta_new = theta - alpha * mu_new
      return (theta_new, mu_new, nu_new)

    # Compute the expected results on CPU while the primitive runs on TPU.
    # The optimizer only applies a sparse update: only rows involved in the
    # forward pass are updated.
    table_grad = jnp.zeros(shape=(_VOCAB_SIZE, emb_size))
    sparse_rows = jnp.unique(input_tensor.flatten())
    sparse_update_mask = jnp.zeros(emb_table.shape, dtype=jnp.bool)
    sparse_update_mask = sparse_update_mask.at[sparse_rows, :].set(True)
    # Gradients for updated rows: 1.0 (gain) * 0.01 (z_grad) = 0.01
    table_grad = table_grad.at[sparse_rows, :].set(0.01)

    mu_init_cpu = np.full_like(emb_table, 0.002, dtype=np.float32)
    nu_init_cpu = np.full_like(emb_table, 0.004, dtype=np.float32)

    expected_embedding_table, expected_mu, expected_nu = _compute_laprop(
        np.asarray(emb_table),
        np.asarray(table_grad),
        mu_init_cpu,
        nu_init_cpu,
        learning_rate,
        b1,
        decay_rate,
        eps,
    )

    # Apply manual bounds clamping matching exactly what SparseCore should do.
    expected_embedding_table = jnp.clip(
        expected_embedding_table, min_value, max_value
    )

    # Restore unaffected rows.
    expected_embedding_table = jnp.where(
        sparse_update_mask, expected_embedding_table, emb_table
    )
    expected_mu = jnp.where(sparse_update_mask, expected_mu, mu_init_cpu)
    expected_nu = jnp.where(sparse_update_mask, expected_nu, nu_init_cpu)

    # Act
    updated_table, updated_mu, updated_nu = (
        sparse_dense_matmul_grad_with_laprop.tpu_sparse_dense_matmul_grad_with_laprop_primitive.bind(
            lhs_row_pointers,
            lhs_local_embedding_ids,
            lhs_local_sample_ids,
            lhs_gains,
            1,  # num_minibatches_per_physical_sparse_core
            emb_table_sharded[0],
            mu_init,
            nu_init,
            z_grad,
            learning_rate,
            b1,
            decay_rate,
            eps,
            max_ids_per_partition=16,
            max_unique_ids_per_partition=16,
            computation_name=f"optimizer_test_computation_dim_{emb_size}",
            sharding_strategy=1,
            min_value=min_value,
            max_value=max_value,
        )
    )

    # Assert
    updated_table = self._unshard_table(updated_table[jnp.newaxis, :, :])
    updated_mu = self._unshard_table(updated_mu[jnp.newaxis, :, :])
    updated_nu = self._unshard_table(updated_nu[jnp.newaxis, :, :])

    np.testing.assert_allclose(
        expected_embedding_table, updated_table, atol=1e-5
    )
    np.testing.assert_allclose(expected_mu, updated_mu, atol=1e-5)
    np.testing.assert_allclose(expected_nu, updated_nu, atol=1e-5)

  def test_laprop_optimizer_update_1d(self):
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

    def _shard_table(table):
      return utils.shard_emb_table(
          table,
          num_devices=1,
          num_sc_per_device=utils.num_sparsecores_per_device(),
      )

    embedding_table = np.arange(1, _VOCAB_SIZE + 1, dtype=np.float32)
    embedding_table_sharded = _shard_table(embedding_table)

    mu = jnp.full(embedding_table.shape, 0.002, np.float32)
    mu_sharded = _shard_table(np.asarray(mu))

    nu = jnp.full(embedding_table.shape, 0.004, np.float32)
    nu_sharded = _shard_table(np.asarray(nu))

    learning_rate = np.float32(0.001)
    b1 = np.float32(0.9)
    decay_rate = np.float32(0.999)
    eps = np.float32(1e-8)

    activations_grad = jnp.full((32,), 0.01, np.float32)

    def _compute_laprop(theta, g, mu_, nu_, alpha, beta_1, decay_r, epsilon):
      grad_square = g * g + epsilon
      nu_new = decay_r * nu_ + (1.0 - decay_r) * grad_square
      update = g / jnp.sqrt(nu_new)
      mu_new = beta_1 * mu_ + jnp.sqrt(1.0 - beta_1**2) * update
      theta_new = theta - alpha * mu_new
      return (theta_new, mu_new, nu_new)

    table_grad = jnp.zeros(shape=(_VOCAB_SIZE,))
    sparse_rows = jnp.unique(input_tensor.flatten())
    sparse_update_mask = jnp.zeros(embedding_table.shape, dtype=jnp.bool_)
    sparse_update_mask = sparse_update_mask.at[sparse_rows].set(True)
    table_grad = table_grad.at[sparse_rows].set(0.01)

    expected_embedding_table, expected_mu, expected_nu = _compute_laprop(
        np.asarray(embedding_table),
        np.asarray(table_grad),
        np.asarray(mu),
        np.asarray(nu),
        learning_rate,
        b1,
        decay_rate,
        eps,
    )

    expected_embedding_table = jnp.where(
        sparse_update_mask, expected_embedding_table, embedding_table
    )
    expected_mu = jnp.where(sparse_update_mask, expected_mu, mu)
    expected_nu = jnp.where(sparse_update_mask, expected_nu, nu)

    tpu_laprop = (
        sparse_dense_matmul_grad_with_laprop
        .tpu_sparse_dense_matmul_grad_with_laprop_primitive.bind
    )

    updated_vars = tpu_laprop(
        lhs_row_pointers,
        lhs_local_embedding_ids,
        lhs_local_sample_ids,
        lhs_gains,
        1,
        embedding_table_sharded[0],
        mu_sharded[0],
        nu_sharded[0],
        activations_grad,
        learning_rate,
        b1,
        decay_rate,
        eps,
        max_ids_per_partition=16,
        max_unique_ids_per_partition=64,
        computation_name="laprop_test_computation_1d",
        sharding_strategy=1,
    )

    updated_table, updated_mu, updated_nu = updated_vars

    def _unshard_table(table):
      return utils.unshard_emb_table(
          jnp.expand_dims(table, axis=0),
          num_sc_per_device=utils.num_sparsecores_per_device(),
      )

    updated_table_unsharded = _unshard_table(updated_table)
    updated_mu_unsharded = _unshard_table(updated_mu)
    updated_nu_unsharded = _unshard_table(updated_nu)

    np.testing.assert_allclose(
        expected_embedding_table, updated_table_unsharded, atol=1e-5
    )
    np.testing.assert_allclose(expected_mu, updated_mu_unsharded, atol=1e-5)
    np.testing.assert_allclose(expected_nu, updated_nu_unsharded, atol=1e-5)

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
        "max_ids_per_partition": 16,
        "max_unique_ids_per_partition": 16,
        "enable_minibatching": enable_minibatching,
    }
    if minibatching_mode is not None:
      bind_kwargs["minibatching_mode"] = minibatching_mode
    lowered = jax.jit(
        functools.partial(
            sparse_dense_matmul_grad_with_laprop.tpu_sparse_dense_matmul_grad_with_laprop_primitive.bind,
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
        np.float32(0.001),
        np.float32(0.9),
        np.float32(0.95),
        np.float32(1e-8),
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
              sparse_dense_matmul_grad_with_laprop.tpu_sparse_dense_matmul_grad_with_laprop_primitive.bind,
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
          np.float32(0.001),
          np.float32(0.9),
          np.float32(0.95),
          np.float32(1e-8),
      )


if __name__ == "__main__":
  absltest.main()
