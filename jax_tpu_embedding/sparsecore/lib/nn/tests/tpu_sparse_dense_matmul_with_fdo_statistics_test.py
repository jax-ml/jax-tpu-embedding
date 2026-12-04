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
import collections
import functools
from typing import override

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding  # pylint: disable=g-importing-member
from jax.sharding import PartitionSpec as P  # pylint: disable=g-importing-member
from jax_tpu_embedding.sparsecore.lib.nn import embedding
from jax_tpu_embedding.sparsecore.lib.nn import embedding_spec
from jax_tpu_embedding.sparsecore.lib.nn.tests import test_utils
from jax_tpu_embedding.sparsecore.utils import utils
import numpy as np

VariableInfo = collections.namedtuple("VariableInfo", ["shape", "offset"])

_BATCH_SIZE = 64
_TABLE_NAMES = ("table_feature_a", "table_feature_b")


def _create_embedding_variable(
    var_shapes: list[VariableInfo],
    devices: list[jax.Device],
    mesh: jax.sharding.Mesh,
) -> jax.Array:
  """Creates a stacked embedding variable sharded across `devices`."""
  num_sc_per_device = utils.num_sparsecores_per_device(mesh.devices.item(0))
  dim = var_shapes[0].shape[1]
  total_vocab = sum(v.shape[0] for v in var_shapes)
  emb_tables = [
      test_utils.row_id_initializer(v.shape, offset=v.offset)
      for v in var_shapes
  ]
  emb_table_sharded = test_utils.create_per_device_sharded_stacked_tables(
      emb_tables,
      num_devices=len(devices),
      num_sparsecore_per_device=num_sc_per_device,
      rotation=num_sc_per_device,
  )
  return jax.make_array_from_single_device_arrays(
      shape=(total_vocab, dim),
      sharding=NamedSharding(mesh, P("x", None)),
      arrays=[
          jax.device_put(emb_table_sharded[i], device=device)
          for i, device in enumerate(devices)
      ],
  )


class TpuSparseDenseMatmulWithFdoStatisticsTest(parameterized.TestCase):

  @override
  def setUp(self):
    super().setUp()
    self.devices = jax.devices()[:2]
    self.mesh = jax.sharding.Mesh(self.devices, "x")
    self.num_sc_per_device = utils.num_sparsecores_per_device(self.devices[0])
    self.hbm_word_size_in_4b = utils.hbm_word_size_in_4b(self.devices[0])

    def table_spec(name: str) -> embedding_spec.TableSpec:
      return embedding_spec.TableSpec(
          vocabulary_size=64,
          embedding_dim=8,
          initializer=lambda *_: jnp.zeros((64, 8), dtype=jnp.float32),
          optimizer=embedding_spec.SGDOptimizerSpec(),
          combiner="sum",
          name=name,
          # Large enough that no IDs are dropped, so that the host and the
          # device observe the same IDs.
          max_ids_per_partition=64,
          max_unique_ids_per_partition=64,
      )

    self.feature_specs = {
        name: embedding_spec.FeatureSpec(
            table_spec=table_spec(f"table_{name}"),
            input_shape=(_BATCH_SIZE, 2),
            output_shape=(_BATCH_SIZE, 8),
            name=name,
        )
        for name in ("feature_a", "feature_b")
    }
    embedding.prepare_feature_specs_for_training(
        self.feature_specs,
        global_device_count=len(self.devices),
        num_sc_per_device=self.num_sc_per_device,
    )
    # In `feature_a`, every sample looks up ID 0, so the partition of ID 0
    # receives many IDs but few unique IDs, and the maximum number of IDs and of
    # unique IDs per partition differ. `feature_b` repeats a few IDs.
    self.features = {
        "feature_a": np.array(
            [[0, i] for i in range(_BATCH_SIZE)], dtype=np.int32
        ),
        "feature_b": np.array(
            [[i % 4, i % 3] for i in range(_BATCH_SIZE)], dtype=np.int32
        ),
    }
    self.embedding_variables = {
        name: embedding.EmbeddingVariables(
            table=_create_embedding_variable(
                [VariableInfo((64, 8), 0)], self.devices, self.mesh
            ),
            slot=(),
        )
        for name in _TABLE_NAMES
    }

  def _preprocess_input(self, enable_minibatching: bool):
    """Returns the preprocessed inputs and the stats computed on the host."""
    preprocess = functools.partial(
        embedding.preprocess_sparse_dense_matmul_input,
        self.features,
        features_weights=None,  # uniform weights
        feature_specs=self.feature_specs,
        local_device_count=len(self.devices),
        global_device_count=len(self.devices),
        num_sc_per_device=self.num_sc_per_device,
        sharding_strategy="MOD",
        batch_number=42,
    )
    if enable_minibatching:
      # Device minibatching always produces a single minibatch per step, which
      # the TPU compiler requires for FDO statistics with minibatching.
      return preprocess(minibatching_mode="DEVICE")
    return preprocess()

  def _shard_map(self, matmul, enable_minibatching: bool):
    return jax.jit(
        jax.shard_map(
            functools.partial(
                matmul,
                feature_specs=tuple(jax.tree.leaves(self.feature_specs)),
                global_device_count=self.mesh.size,
                sharding_strategy="MOD",
                enable_minibatching=enable_minibatching,
            ),
            mesh=self.mesh,
            in_specs=(P("x"), P("x", None)),
            out_specs=P("x"),
            check_vma=False,
        )
    )

  @parameterized.named_parameters(
      dict(testcase_name="without_minibatching", enable_minibatching=False),
      dict(testcase_name="with_minibatching", enable_minibatching=True),
  )
  def test_device_statistics_match_host_statistics(
      self, enable_minibatching: bool
  ):
    preprocessed_inputs, host_stats = self._preprocess_input(
        enable_minibatching
    )
    for table_name, drop_count in host_stats.id_drop_counters.items():
      self.assertEqual(drop_count, 0, msg=f"IDs dropped for {table_name}")
    if enable_minibatching:
      np.testing.assert_array_equal(preprocessed_inputs.num_minibatches, 1)

    _, device_stats = self._shard_map(
        embedding.tpu_sparse_dense_matmul_with_fdo_statistics,
        enable_minibatching,
    )(preprocessed_inputs, self.embedding_variables)

    # The device only computes the maximum IDs and unique IDs per partition.
    self.assertIsInstance(device_stats, embedding.SparseDenseMatmulInputStats)
    self.assertEmpty(device_stats.required_buffer_size_per_sc)
    self.assertEmpty(device_stats.id_drop_counters)
    # One HBM word per SparseCore of each device.
    expected_shape = (
        len(self.devices) * self.num_sc_per_device * self.hbm_word_size_in_4b,
    )
    for device_statistic, host_statistic in (
        (
            device_stats.max_ids_per_partition,
            host_stats.max_ids_per_partition,
        ),
        (
            device_stats.max_unique_ids_per_partition,
            host_stats.max_unique_ids_per_partition,
        ),
    ):
      self.assertCountEqual(device_statistic.keys(), _TABLE_NAMES)
      for table_name in _TABLE_NAMES:
        with self.subTest(table_name):
          self.assertEqual(device_statistic[table_name].shape, expected_shape)
          self.assertEqual(device_statistic[table_name].dtype, jnp.int32)
          self.assertEqual(
              np.max(device_statistic[table_name]),
              np.max(host_statistic[table_name]),
          )
    # The statistics differ for `feature_a`, so the test can tell them apart.
    self.assertNotEqual(
        np.max(device_stats.max_ids_per_partition["table_feature_a"]),
        np.max(device_stats.max_unique_ids_per_partition["table_feature_a"]),
    )

  @parameterized.named_parameters(
      dict(testcase_name="without_minibatching", enable_minibatching=False),
      dict(testcase_name="with_minibatching", enable_minibatching=True),
  )
  def test_activations_match_tpu_sparse_dense_matmul(
      self, enable_minibatching: bool
  ):
    preprocessed_inputs, _ = self._preprocess_input(enable_minibatching)
    expected_activations = self._shard_map(
        embedding.tpu_sparse_dense_matmul, enable_minibatching
    )(preprocessed_inputs, self.embedding_variables)

    activations, _ = self._shard_map(
        embedding.tpu_sparse_dense_matmul_with_fdo_statistics,
        enable_minibatching,
    )(preprocessed_inputs, self.embedding_variables)

    jax.tree.map(
        np.testing.assert_array_equal, activations, expected_activations
    )

  def test_stacked_activations_without_unstacking(self):
    preprocessed_inputs, _ = self._preprocess_input(enable_minibatching=False)
    expected_activations = self._shard_map(
        functools.partial(
            embedding.tpu_sparse_dense_matmul, perform_unstacking=False
        ),
        enable_minibatching=False,
    )(preprocessed_inputs, self.embedding_variables)

    activations, device_stats = self._shard_map(
        functools.partial(
            embedding.tpu_sparse_dense_matmul_with_fdo_statistics,
            perform_unstacking=False,
        ),
        enable_minibatching=False,
    )(preprocessed_inputs, self.embedding_variables)

    # The stacked activations and the stats are keyed by stacked table name.
    self.assertCountEqual(activations.keys(), _TABLE_NAMES)
    self.assertCountEqual(
        device_stats.max_ids_per_partition.keys(), _TABLE_NAMES
    )
    jax.tree.map(
        np.testing.assert_array_equal, activations, expected_activations
    )


if __name__ == "__main__":
  absltest.main()
