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
import json
from typing import override
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.extend.mlir import ir
import jax.numpy as jnp
from jax_tpu_embedding.sparsecore.lib.core import input_preprocessing
from jax_tpu_embedding.sparsecore.lib.core.primitives import sparse_dense_matmul_grad_with_sgd
from jax_tpu_embedding.sparsecore.lib.nn.tests import test_utils
from jax_tpu_embedding.sparsecore.utils import utils
import numpy as np


class SparseDenseMatmulGradWithSgdTest(parameterized.TestCase):

  @override
  def setUp(self):
    super().setUp()
    self.num_chips = 1
    self.batch_size = 16
    self.vocab_size = 32
    self.emb_size = 8
    self.num_sc_per_device = utils.num_sparsecores_per_device()
    self.sc_simd_width = utils.sparsecore_simd_width()
    self.hbm_word_size_in_4b = utils.hbm_word_size_in_4b()
    self._shard_table = functools.partial(
        utils.shard_emb_table,
        num_devices=self.num_chips,
        num_sc_per_device=self.num_sc_per_device,
    )
    self.input_tensor = np.array(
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
    self.input_weights = np.ones_like(self.input_tensor, np.float32)

    self.global_devices = np.array([mock.create_autospec(jax.Device)])

    self.z_init = jnp.full(
        (
            self.batch_size // self.num_chips,
            self.emb_size,
        ),
        0.0,
        np.float32,
    )

    self.tpu_sparse_dense_matmul_grad_with_sgd = jax.named_call(
        sparse_dense_matmul_grad_with_sgd.tpu_sparse_dense_matmul_grad_with_sgd_primitive.bind,
        name="tpu_sparse_dense_matmul_grad_with_sgd",
    )

  @parameterized.named_parameters(
      # 8 floats is the HBM word size. 5 and 21 are not multiples of it, and
      # exercise the sub-word and multi-word-with-remainder cases respectively.
      dict(
          testcase_name="no_clipping_dim_8",
          min_value=None,
          max_value=None,
          emb_size=8,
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
          emb_size=8,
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
  def test_sc_emb_backward_pass(self, min_value, max_value, emb_size: int):
    test_utils.skip_if_unpadded_width_unsupported(self, emb_size)
    # Arrange
    mesh = jax.sharding.Mesh(self.global_devices, "x")
    (
        lhs_row_pointers,
        lhs_local_embedding_ids,
        lhs_local_sample_ids,
        lhs_gains,
    ) = input_preprocessing.preprocess_sparse_dense_matmul_input(
        self.input_tensor,
        self.input_weights,
        mesh,
        max_ids_per_partition=16,
        max_unique_ids_per_partition=64,
        num_sc_per_device=self.num_sc_per_device,
        sc_simd_width=self.sc_simd_width,
        hbm_word_size_in_4b=self.hbm_word_size_in_4b,
    )

    emb_table = test_utils.row_id_initializer((self.vocab_size, emb_size))
    emb_table_sharded = self._shard_table(
        emb_table,
    )

    z_grad = jnp.full(
        (
            self.batch_size // self.num_chips,
            emb_size,
        ),
        0.01,
        np.float32,
    )

    # Act

    # Do the embedding update.
    updated_emb_table = self.tpu_sparse_dense_matmul_grad_with_sgd(
        lhs_row_pointers,
        lhs_local_embedding_ids,
        lhs_local_sample_ids,
        lhs_gains,
        1,  # num_minibatches_per_physical_sparse_core
        emb_table_sharded[0],
        z_grad,
        0.01,
        max_ids_per_partition=16,
        max_unique_ids_per_partition=16,
        computation_name=f"sgd_test_computation_dim_{emb_size}",
        sharding_strategy=1,
        min_value=min_value,
        max_value=max_value,
    )

    # Assert
    # Check the embedding activations.
    actual_emb_table_unsharded = utils.unshard_emb_table(
        updated_emb_table[np.newaxis, :, :],
        num_sc_per_device=self.num_sc_per_device,
    )

    # Compute the expected results on CPU while the primitive runs on TPU.
    # The optimizer only applies a sparse update: only rows involved in the
    # forward pass are updated.
    expected_emb_table_unsharded = np.array(emb_table)
    updated_rows = np.unique(self.input_tensor.flatten())
    expected_emb_table_unsharded[updated_rows, :] -= 1e-4

    # Only clip updated rows!
    expected_emb_table_unsharded[updated_rows, :] = np.clip(
        expected_emb_table_unsharded[updated_rows, :], min_value, max_value
    )

    np.testing.assert_allclose(
        actual_emb_table_unsharded, expected_emb_table_unsharded, atol=1e-5
    )

  @parameterized.named_parameters(
      ("no_clipping", None, None),
      ("clipping", 2.0, 12.0),
  )
  def test_sc_emb_backward_pass_dim1(self, min_value, max_value):
    # Arrange
    mesh = jax.sharding.Mesh(self.global_devices, "x")
    (
        lhs_row_pointers,
        lhs_local_embedding_ids,
        lhs_local_sample_ids,
        lhs_gains,
    ) = input_preprocessing.preprocess_sparse_dense_matmul_input(
        self.input_tensor,
        self.input_weights,
        mesh,
        max_ids_per_partition=16,
        max_unique_ids_per_partition=64,
        num_sc_per_device=self.num_sc_per_device,
        sc_simd_width=self.sc_simd_width,
        hbm_word_size_in_4b=self.hbm_word_size_in_4b,
    )

    emb_table_dim1 = np.arange(self.vocab_size, dtype=np.float32) + 1.0
    emb_table_sharded = self._shard_table(
        emb_table_dim1,
    )

    z_grad = jnp.full(
        (self.batch_size // self.num_chips,),
        0.01,
        np.float32,
    )

    # Act
    # Do the embedding update.
    updated_emb_table = self.tpu_sparse_dense_matmul_grad_with_sgd(
        lhs_row_pointers,
        lhs_local_embedding_ids,
        lhs_local_sample_ids,
        lhs_gains,
        1,  # num_minibatches_per_physical_sparse_core
        emb_table_sharded[0],
        z_grad,
        0.01,
        max_ids_per_partition=16,
        max_unique_ids_per_partition=16,
        computation_name="sgd_test_computation_dim1",
        sharding_strategy=1,
        min_value=min_value,
        max_value=max_value,
    )

    # Assert
    # Check the embedding activations.
    actual_emb_table_unsharded = utils.unshard_emb_table(
        updated_emb_table[np.newaxis, :],
        num_sc_per_device=self.num_sc_per_device,
    )

    # Compute the expected results on CPU while the primitive runs on TPU.
    # The optimizer only applies a sparse update: only rows involved in the
    # forward pass are updated.
    expected_emb_table_unsharded = emb_table_dim1.copy()
    updated_rows = np.unique(self.input_tensor.flatten())
    expected_emb_table_unsharded[updated_rows] -= 1e-4

    # Only clip updated rows!
    expected_emb_table_unsharded[updated_rows] = np.clip(
        expected_emb_table_unsharded[updated_rows], min_value, max_value
    )

    np.testing.assert_allclose(
        actual_emb_table_unsharded, expected_emb_table_unsharded, atol=1e-5
    )

  def test_sc_emb_backward_pass_lowering_has_table_name(self):
    ids = jax.ShapeDtypeStruct((16,), jnp.int32)
    gains = jax.ShapeDtypeStruct((16,), jnp.float32)
    table = jax.ShapeDtypeStruct((self.vocab_size, self.emb_size), jnp.float32)
    grad = jax.ShapeDtypeStruct((self.batch_size, self.emb_size), jnp.float32)
    lowered = jax.jit(
        functools.partial(
            sparse_dense_matmul_grad_with_sgd.tpu_sparse_dense_matmul_grad_with_sgd_primitive.bind,
            max_ids_per_partition=16,
            max_unique_ids_per_partition=16,
            table_name="my_table",
        )
    ).lower(ids, ids, ids, gains, np.int32(1), table, grad, np.float32(0.01))
    module = lowered.compiler_ir()
    assert module is not None
    with module.context:
      custom_calls = []
      for func in module.body.operations:
        for op in func.regions[0].blocks[0].operations:
          if op.operation.name == "stablehlo.custom_call":
            custom_calls.append(op)
      self.assertLen(custom_calls, 1)
      config = json.loads(
          ir.StringAttr(custom_calls[0].attributes["backend_config"]).value
      )
    self.assertEqual(
        config["sparse_dense_matmul_config"]["table_name"], "my_table"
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
    table = jax.ShapeDtypeStruct((self.vocab_size, self.emb_size), jnp.float32)
    grad = jax.ShapeDtypeStruct((self.batch_size, self.emb_size), jnp.float32)
    bind_kwargs: dict[str, int | str | bool] = {
        "max_ids_per_partition": 16,
        "max_unique_ids_per_partition": 16,
        "enable_minibatching": enable_minibatching,
    }
    if minibatching_mode is not None:
      bind_kwargs["minibatching_mode"] = minibatching_mode
    lowered = jax.jit(
        functools.partial(
            sparse_dense_matmul_grad_with_sgd.tpu_sparse_dense_matmul_grad_with_sgd_primitive.bind,
            **bind_kwargs,
        )
    ).lower(ids, ids, ids, gains, np.int32(1), table, grad, np.float32(0.01))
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
    table = jax.ShapeDtypeStruct((self.vocab_size, self.emb_size), jnp.float32)
    grad = jax.ShapeDtypeStruct((self.batch_size, self.emb_size), jnp.float32)
    with self.assertRaisesRegex(ValueError, "minibatching_mode must be one of"):
      jax.jit(
          functools.partial(
              sparse_dense_matmul_grad_with_sgd.tpu_sparse_dense_matmul_grad_with_sgd_primitive.bind,
              max_ids_per_partition=16,
              max_unique_ids_per_partition=16,
              minibatching_mode="invalid",
          )
      ).lower(ids, ids, ids, gains, np.int32(1), table, grad, np.float32(0.01))


if __name__ == "__main__":
  absltest.main()
