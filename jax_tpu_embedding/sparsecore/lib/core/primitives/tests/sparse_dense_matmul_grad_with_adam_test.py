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
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.extend.mlir import ir
import jax.numpy as jnp
from jax_tpu_embedding.sparsecore.lib.core import input_preprocessing
from jax_tpu_embedding.sparsecore.lib.core.primitives import sparse_dense_matmul_grad_with_adam
from jax_tpu_embedding.sparsecore.lib.nn.tests import test_utils
from jax_tpu_embedding.sparsecore.utils import utils
import numpy as np

# Constants for the test.
_BATCH_SIZE = 16
_VOCAB_SIZE = 32
_EMB_SIZE = 8


class SparseDenseMatmulGradWithadamTest(parameterized.TestCase):
  row_pointers = np.array([0, 1, 2, 4], dtype=np.int32)
  sample_ids = np.array([0, 1, 2, 3], dtype=np.int32)
  embedding_ids = np.array([0, 1, 2, 3], dtype=np.int32)
  gains = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
  embedding_table = np.array(
      [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], dtype=np.float32
  )
  momentum = np.array(
      [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], dtype=np.float32
  )
  velocity = np.array(
      [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], dtype=np.float32
  )
  activations_grad = np.array(
      [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], dtype=np.float32
  )
  learning_rate = 0.001
  beta_1 = np.float32(0.9)
  beta_2 = np.float32(0.999)
  epsilon = np.float32(1e-8)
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
          momentum=momentum,
          velocity=velocity,
          activations_grad=activations_grad,
          learning_rate=learning_rate,
          beta_1=beta_1,
          beta_2=beta_2,
          epsilon=epsilon,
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
          momentum=momentum,
          velocity=velocity,
          activations_grad=activations_grad,
          learning_rate=learning_rate,
          beta_1=beta_1,
          beta_2=beta_2,
          epsilon=epsilon,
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
          momentum=momentum,
          velocity=velocity,
          activations_grad=activations_grad,
          learning_rate=learning_rate,
          beta_1=beta_1,
          beta_2=beta_2,
          epsilon=epsilon,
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
          momentum=momentum,
          velocity=velocity,
          activations_grad=activations_grad,
          learning_rate=learning_rate,
          beta_1=beta_1,
          beta_2=beta_2,
          epsilon=epsilon,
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
          momentum=momentum,
          velocity=velocity,
          activations_grad=activations_grad,
          learning_rate=learning_rate,
          beta_1=beta_1,
          beta_2=beta_2,
          epsilon=epsilon,
          max_ids_per_partition=max_ids_per_partition,
          max_unique_ids_per_partition=max_unique_ids_per_partition,
      ),
      dict(
          testcase_name="momentum is not np.float32",
          row_pointers=row_pointers,
          sample_ids=sample_ids,
          embedding_ids=embedding_ids,
          gains=gains,
          embedding_table=embedding_table,
          momentum=momentum.astype(np.int32),
          velocity=velocity,
          activations_grad=activations_grad,
          learning_rate=learning_rate,
          beta_1=beta_1,
          beta_2=beta_2,
          epsilon=epsilon,
          max_ids_per_partition=max_ids_per_partition,
          max_unique_ids_per_partition=max_unique_ids_per_partition,
      ),
      dict(
          testcase_name="velocity is not np.float32",
          row_pointers=row_pointers,
          sample_ids=sample_ids,
          embedding_ids=embedding_ids,
          gains=gains,
          embedding_table=embedding_table,
          momentum=momentum,
          velocity=velocity.astype(np.int32),
          activations_grad=activations_grad,
          learning_rate=learning_rate,
          beta_1=beta_1,
          beta_2=beta_2,
          epsilon=epsilon,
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
          momentum=momentum,
          velocity=velocity,
          activations_grad=activations_grad.astype(np.int32),
          learning_rate=learning_rate,
          beta_1=beta_1,
          beta_2=beta_2,
          epsilon=epsilon,
          max_ids_per_partition=max_ids_per_partition,
          max_unique_ids_per_partition=max_unique_ids_per_partition,
      ),
      dict(
          testcase_name="beta_1 is not np.float32",
          row_pointers=row_pointers,
          sample_ids=sample_ids,
          embedding_ids=embedding_ids,
          gains=gains,
          embedding_table=embedding_table,
          momentum=momentum,
          velocity=velocity,
          activations_grad=activations_grad,
          learning_rate=learning_rate,
          beta_1=1,
          beta_2=beta_2,
          epsilon=epsilon,
          max_ids_per_partition=max_ids_per_partition,
          max_unique_ids_per_partition=max_unique_ids_per_partition,
      ),
      dict(
          testcase_name="beta_2 is not np.float32",
          row_pointers=row_pointers,
          sample_ids=sample_ids,
          embedding_ids=embedding_ids,
          gains=gains,
          embedding_table=embedding_table,
          momentum=momentum,
          velocity=velocity,
          activations_grad=activations_grad,
          learning_rate=learning_rate,
          beta_1=beta_1,
          beta_2=1,
          epsilon=epsilon,
          max_ids_per_partition=max_ids_per_partition,
          max_unique_ids_per_partition=max_unique_ids_per_partition,
      ),
      dict(
          testcase_name="epsilon is not np.float32",
          row_pointers=row_pointers,
          sample_ids=sample_ids,
          embedding_ids=embedding_ids,
          gains=gains,
          embedding_table=embedding_table,
          momentum=momentum,
          velocity=velocity,
          activations_grad=activations_grad,
          learning_rate=learning_rate,
          beta_1=beta_1,
          beta_2=beta_2,
          epsilon=1,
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
          momentum=momentum,
          velocity=velocity,
          activations_grad=activations_grad,
          learning_rate=learning_rate,
          beta_1=beta_1,
          beta_2=beta_2,
          epsilon=epsilon,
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
          momentum=momentum,
          velocity=velocity,
          activations_grad=activations_grad,
          learning_rate=learning_rate,
          beta_1=beta_1,
          beta_2=beta_2,
          epsilon=epsilon,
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
          momentum=momentum.astype(np.int32),
          velocity=velocity,
          activations_grad=activations_grad,
          learning_rate=learning_rate,
          beta_1=beta_1,
          beta_2=beta_2,
          epsilon=epsilon,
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
          momentum=momentum,
          velocity=velocity,
          activations_grad=np.array([1.0, 2.0, 3.0]),
          learning_rate=learning_rate,
          beta_1=beta_1,
          beta_2=beta_2,
          epsilon=epsilon,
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
          momentum=momentum,
          velocity=velocity,
          activations_grad=np.array([[1.0, 2.0, 3.0]]),
          learning_rate=learning_rate,
          beta_1=beta_1,
          beta_2=beta_2,
          epsilon=epsilon,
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
          momentum=momentum,
          velocity=velocity.astype(np.int32),
          activations_grad=activations_grad,
          learning_rate=learning_rate,
          beta_1=beta_1,
          beta_2=beta_2,
          epsilon=epsilon,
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
          momentum=momentum,
          velocity=velocity,
          activations_grad=activations_grad,
          learning_rate=learning_rate,
          beta_1=beta_1,
          beta_2=beta_2,
          epsilon=epsilon,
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
      momentum,
      velocity,
      activations_grad,
      learning_rate,
      beta_1,
      beta_2,
      epsilon,
      max_ids_per_partition,
      max_unique_ids_per_partition,
  ):
    with self.assertRaises(ValueError):
      sparse_dense_matmul_grad_with_adam.tpu_sparse_dense_matmul_grad_with_adam_primitive.bind(
          row_pointers,
          sample_ids,
          embedding_ids,
          gains,
          1,  # num_minibatches_per_physical_sparse_core
          embedding_table,
          momentum,
          velocity,
          activations_grad,
          learning_rate,
          beta_1,
          beta_2,
          epsilon,
          max_ids_per_partition=max_ids_per_partition,
          max_unique_ids_per_partition=max_unique_ids_per_partition,
      )

  def _compute_adam(self, theta, g, m, v, alpha, beta_1, beta_2, epsilon, t):
    """Compute's the updated Adam states (theta, m, v)."""
    t = t + 1
    m = beta_1 * m + (1 - beta_1) * g
    v = beta_2 * v + (1 - beta_2) * (g * g)
    m_hat = m / (1 - jnp.power(beta_1, t))
    v_hat = v / (1 - jnp.power(beta_2, t))
    theta = theta - (alpha * m_hat) / (jnp.sqrt(v_hat) + epsilon)
    return (theta, m, v)

  def _shard_table(self, table):
    return utils.shard_emb_table(
        table,
        num_devices=1,
        num_sc_per_device=utils.num_sparsecores_per_device(),
    )

  def _unshard_table(self, table):
    return utils.unshard_emb_table(
        table, num_sc_per_device=utils.num_sparsecores_per_device()
    )

  def _compute_table_grad(self, inputs, weights, activation_grad):
    # Assemble input as matrix:
    batch_size = activation_grad.shape[0]
    sample_lengths = jnp.array([len(sample) for sample in inputs])
    # Flatten all samples into one COO matrix.
    rows = jnp.repeat(jnp.arange(batch_size), sample_lengths)
    cols = jnp.concatenate(np.unstack(inputs))
    vals = jnp.concatenate(np.unstack(weights)).reshape(-1, 1)

    # grad = transpose(A) @ activation_grad
    grad = jnp.zeros(shape=(_VOCAB_SIZE, activation_grad.shape[1]))
    grad = grad.at[cols, :].add(vals * activation_grad[rows, :])
    return grad

  def _compute_table_grad_1d(self, inputs, weights, activation_grad):
    batch_size = activation_grad.shape[0]
    sample_lengths = jnp.array([len(sample) for sample in inputs])
    rows = jnp.repeat(jnp.arange(batch_size), sample_lengths)
    cols = jnp.concatenate(np.unstack(inputs))
    vals = jnp.concatenate(np.unstack(weights))

    grad = jnp.zeros(shape=(_VOCAB_SIZE,))
    grad = grad.at[cols].add(vals * activation_grad[rows])
    return grad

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
          max_value=10.0,
          emb_size=_EMB_SIZE,
      ),
      dict(
          testcase_name="clipping_dim_5",
          min_value=2.0,
          max_value=10.0,
          emb_size=5,
      ),
      dict(
          testcase_name="clipping_dim_21",
          min_value=2.0,
          max_value=10.0,
          emb_size=21,
      ),
  )
  def test_adam_optimizer_update(self, min_value, max_value, emb_size: int):
    test_utils.skip_if_unpadded_width_unsupported(self, emb_size)
    # Arrange
    # Process the input.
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
    embedding_table = test_utils.row_id_initializer(
        (_VOCAB_SIZE, emb_size), offset=1
    )
    embedding_table_sharded = self._shard_table(embedding_table)

    momentum = jnp.full(embedding_table.shape, 0.002, np.float32)
    momentum_sharded = self._shard_table(np.asarray(momentum))

    velocity = jnp.full(embedding_table.shape, 0.004, np.float32)
    velocity_sharded = self._shard_table(np.asarray(velocity))

    learning_rate = np.float32(0.1)
    beta_1 = np.float32(0.9)
    beta_2 = np.float32(0.999)
    epsilon = np.float32(1e-8)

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
    expected_embedding_table, expected_momentum, expected_velocity = (
        self._compute_adam(
            np.asarray(embedding_table),
            np.asarray(table_grad),
            np.asarray(momentum),
            np.asarray(velocity),
            learning_rate,
            beta_1,
            beta_2,
            epsilon,
            t=0,
        )
    )

    # Apply manual bounds clamping matching exactly what SparseCore should do.
    expected_embedding_table = jnp.clip(
        expected_embedding_table, min_value, max_value
    )

    # Restore unaffected rows.
    expected_embedding_table = jnp.where(
        sparse_update_mask, expected_embedding_table, embedding_table
    )
    expected_momentum = jnp.where(
        sparse_update_mask, expected_momentum, momentum
    )
    expected_velocity = jnp.where(
        sparse_update_mask, expected_velocity, velocity
    )

    c_2 = jnp.sqrt(1.0 - beta_2)
    alpha_t = learning_rate * c_2 / (1.0 - beta_1)
    epsilon_hat = epsilon * c_2

    # Act
    updated_table, updated_momentum, updated_velocity = (
        sparse_dense_matmul_grad_with_adam.tpu_sparse_dense_matmul_grad_with_adam_primitive.bind(
            lhs_row_pointers,
            lhs_local_embedding_ids,
            lhs_local_sample_ids,
            lhs_gains,
            1,  # num_minibatches_per_physical_sparse_core
            embedding_table_sharded[0],
            momentum_sharded[0],
            velocity_sharded[0],
            activations_grad,
            alpha_t,
            beta_1,
            beta_2,
            epsilon_hat,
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
    updated_momentum = self._unshard_table(updated_momentum[jnp.newaxis, :, :])
    updated_velocity = self._unshard_table(updated_velocity[jnp.newaxis, :, :])

    # Note that expected values are computed on CPU while the primitive
    # runs on TPU.
    np.testing.assert_allclose(expected_momentum, updated_momentum, atol=1e-5)
    np.testing.assert_allclose(expected_velocity, updated_velocity, atol=1e-5)
    np.testing.assert_allclose(
        expected_embedding_table, updated_table, atol=1e-5
    )

  def test_adam_optimizer_update_1d(self):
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

    momentum = jnp.full(embedding_table.shape, 0.002, np.float32)
    momentum_sharded = self._shard_table(np.asarray(momentum))

    velocity = jnp.full(embedding_table.shape, 0.004, np.float32)
    velocity_sharded = self._shard_table(np.asarray(velocity))

    learning_rate = np.float32(0.1)
    beta_1 = np.float32(0.9)
    beta_2 = np.float32(0.999)
    epsilon = np.float32(1e-8)

    activations_grad = jnp.full((32,), 0.012, np.float32)
    table_grad = self._compute_table_grad_1d(
        input_tensor, input_weights, activations_grad
    )

    expected_embedding_table, expected_momentum, expected_velocity = (
        self._compute_adam(
            embedding_table[:, np.newaxis],
            table_grad[:, np.newaxis],
            momentum[:, np.newaxis],
            velocity[:, np.newaxis],
            learning_rate,
            beta_1,
            beta_2,
            epsilon,
            t=0,
        )
    )
    expected_embedding_table = expected_embedding_table.squeeze(-1)
    expected_momentum = expected_momentum.squeeze(-1)
    expected_velocity = expected_velocity.squeeze(-1)

    sparse_update_mask = np.zeros(_VOCAB_SIZE, dtype=bool)
    for sample_ids in input_tensor:
      for id_val in sample_ids:
        sparse_update_mask[id_val] = True
    expected_embedding_table = jnp.where(
        sparse_update_mask, expected_embedding_table, embedding_table
    )
    expected_momentum = jnp.where(
        sparse_update_mask, expected_momentum, momentum
    )
    expected_velocity = jnp.where(
        sparse_update_mask, expected_velocity, velocity
    )

    c_2 = jnp.sqrt(1.0 - beta_2)
    alpha_t = learning_rate * c_2 / (1.0 - beta_1)
    epsilon_hat = epsilon * c_2

    tpu_adam = (
        sparse_dense_matmul_grad_with_adam
        .tpu_sparse_dense_matmul_grad_with_adam_primitive.bind
    )

    updated_table, updated_momentum, updated_velocity = tpu_adam(
        lhs_row_pointers,
        lhs_local_embedding_ids,
        lhs_local_sample_ids,
        lhs_gains,
        np.int32(1),
        embedding_table_sharded[0],
        momentum_sharded[0],
        velocity_sharded[0],
        activations_grad,
        alpha_t,
        beta_1,
        beta_2,
        epsilon_hat,
        max_ids_per_partition=16,
        max_unique_ids_per_partition=64,
    )
    updated_table = self._unshard_table(updated_table[jnp.newaxis, :])
    updated_momentum = self._unshard_table(updated_momentum[jnp.newaxis, :])
    updated_velocity = self._unshard_table(updated_velocity[jnp.newaxis, :])

    np.testing.assert_allclose(expected_momentum, updated_momentum, atol=1e-5)
    np.testing.assert_allclose(expected_velocity, updated_velocity, atol=1e-5)
    np.testing.assert_allclose(
        expected_embedding_table, updated_table, atol=1e-5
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
        "max_ids_per_partition": 16,
        "max_unique_ids_per_partition": 16,
        "enable_minibatching": enable_minibatching,
    }
    if minibatching_mode is not None:
      bind_kwargs["minibatching_mode"] = minibatching_mode
    lowered = jax.jit(
        functools.partial(
            sparse_dense_matmul_grad_with_adam.tpu_sparse_dense_matmul_grad_with_adam_primitive.bind,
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
        np.float32(0.9),
        np.float32(0.999),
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
              sparse_dense_matmul_grad_with_adam.tpu_sparse_dense_matmul_grad_with_adam_primitive.bind,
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
          np.float32(0.9),
          np.float32(0.999),
          np.float32(1e-8),
      )


if __name__ == "__main__":
  absltest.main()
