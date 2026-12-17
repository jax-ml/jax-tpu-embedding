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
from concurrent import futures
import dataclasses
import functools
import math
import threading
import typing
from typing import override

from absl.testing import absltest
from absl.testing import parameterized
from jax_tpu_embedding.sparsecore.lib.core import constants
from jax_tpu_embedding.sparsecore.lib.core import pybind_input_preprocessing
from jax_tpu_embedding.sparsecore.lib.core.pybind_input_preprocessing import ShardingStrategy
from jax_tpu_embedding.sparsecore.lib.core.tests import test_utils
from jax_tpu_embedding.sparsecore.lib.fdo import file_fdo_client
from jax_tpu_embedding.sparsecore.lib.nn import embedding
from jax_tpu_embedding.sparsecore.lib.nn import embedding_spec
import numpy as np
import portpicker


@dataclasses.dataclass(frozen=True)
class MockDevice:
  id: int


class InputPreprocessingColumnTransformationTest(parameterized.TestCase):
  table_spec = embedding_spec.TableSpec(
      vocabulary_size=16,
      embedding_dim=8,
      initializer=lambda: np.zeros((16, 8), dtype=np.float32),
      optimizer=embedding_spec.SGDOptimizerSpec(
          learning_rate=0.001,
      ),
      combiner="sum",
      name="table_b",
      max_ids_per_partition=8,
      max_unique_ids_per_partition=8,
      _setting_in_stack=embedding_spec.TableSettingInStack(
          stack_name="one_table_to_rule_them_all",
          padded_vocab_size=48,
          padded_embedding_dim=8,
          row_offset_in_shard=0,
          shard_rotation=0,
      ),
      _stacked_table_spec=embedding_spec.StackedTableSpec(
          stack_name="one_table_to_rule_them_all",
          stack_vocab_size=48,
          stack_embedding_dim=8,
          optimizer=embedding_spec.SGDOptimizerSpec(
              learning_rate=0.001,
          ),
          combiner="sum",
          total_sample_count=16,
          max_ids_per_partition=16,
          max_unique_ids_per_partition=16,
      ),
  )
  feature_spec = embedding_spec.FeatureSpec(
      table_spec=table_spec,
      input_shape=[8, 4],
      output_shape=[
          8,
          table_spec.embedding_dim,
      ],
      name="feature_spec_b",
      _id_transformation=embedding_spec.FeatureIdTransformation(
          row_offset=0,
          col_offset=32,
          col_shift=4,
      ),
  )
  input_features = np.array(
      [
          [2, 4, 6, 8],
          [10, 12, 14, 14],
          [1, 3, 5, 7],
          [9, 11, 13, 15],
          [3, 4, 5, 6],
          [7, 8, 9, 10],
          [4, 5, 6, 7],
          [8, 9, 10, 11],
      ],
      dtype=np.int32,
  )
  input_weights = np.array(
      [
          [1.0, 1.0, 1.0, 1.0],
          [1.0, 1.0, 1.0, 1.0],
          [1.0, 1.0, 1.0, 1.0],
          [1.0, 1.0, 1.0, 1.0],
          [1.0, 1.0, 1.0, 1.0],
          [1.0, 1.0, 1.0, 1.0],
          [1.0, 1.0, 1.0, 1.0],
          [1.0, 1.0, 1.0, 1.0],
      ],
      dtype=np.float32,
  )
  local_device_count = 1
  global_device_count = 1

  @parameterized.product(
      has_leading_dimension=(False, True),
      num_sc_per_device=(2, 4),
  )
  def test_transformation_with_col_transformations(
      self, has_leading_dimension, num_sc_per_device
  ):
    batch_number = 42
    row_pointers_raw, embedding_ids_raw, sample_ids_raw, gains_raw, *_ = (
        pybind_input_preprocessing.preprocess_sparse_dense_matmul_input(
            [self.input_features],
            [self.input_weights],
            [self.feature_spec],
            local_device_count=self.local_device_count,
            global_device_count=self.global_device_count,
            num_sc_per_device=num_sc_per_device,
            sc_simd_width=8,
            hbm_word_size_in_4b=8,
            sharding_strategy=ShardingStrategy.MOD,
            has_leading_dimension=has_leading_dimension,
            allow_id_dropping=False,
            batch_number=batch_number,
        )
    )
    # Construct a feature spec without any col transformation.
    feature_spec_no_col_shift = embedding_spec.FeatureSpec(
        table_spec=self.table_spec,
        input_shape=[8, 4],
        output_shape=[
            8,
            self.table_spec.embedding_dim,
        ],
        name="feature_spec_no_transform",
        _id_transformation=embedding_spec.FeatureIdTransformation(
            row_offset=0,
            col_offset=0,
            col_shift=0,
        ),
    )
    # (col_ids + col_shift) % num_sc_shards +
    #    (col_ids // num_sc_shards * num_sc_shards) + col_offset
    num_sc_shards = int(math.log2(self.global_device_count * num_sc_per_device))
    input_features_shifted = (
        (self.input_features + self.feature_spec.id_transformation.col_shift)
        % num_sc_shards
        + (self.input_features // num_sc_shards * num_sc_shards)
        + self.feature_spec.id_transformation.col_offset
    )
    batch_number = 42
    row_pointers, embedding_ids, sample_ids, gains, *_ = (
        pybind_input_preprocessing.preprocess_sparse_dense_matmul_input(
            [input_features_shifted],
            [self.input_weights],
            [feature_spec_no_col_shift],
            local_device_count=self.local_device_count,
            global_device_count=self.global_device_count,
            num_sc_per_device=num_sc_per_device,
            sc_simd_width=8,
            hbm_word_size_in_4b=8,
            sharding_strategy=ShardingStrategy.MOD,
            has_leading_dimension=has_leading_dimension,
            allow_id_dropping=False,
            batch_number=batch_number,
        )
    )

    np.testing.assert_equal(row_pointers, row_pointers_raw)
    stack_name = "one_table_to_rule_them_all"
    assert_equal_coo_buffer = functools.partial(
        test_utils.assert_equal_coo_buffer,
        self.local_device_count,
        num_sc_per_device,
        row_pointers[stack_name],
    )
    assert_equal_coo_buffer(
        embedding_ids[stack_name], embedding_ids_raw[stack_name]
    )
    assert_equal_coo_buffer(sample_ids[stack_name], sample_ids_raw[stack_name])
    assert_equal_coo_buffer(gains[stack_name], gains_raw[stack_name])


class InputPreprocessingTableStackingTest(parameterized.TestCase):
  table_spec_a = embedding_spec.TableSpec(
      vocabulary_size=32,
      embedding_dim=8,
      initializer=lambda: np.zeros((32, 8), dtype=np.float32),
      optimizer=embedding_spec.SGDOptimizerSpec(
          learning_rate=0.001,
      ),
      combiner="sum",
      name="table_a",
      max_ids_per_partition=8,
      max_unique_ids_per_partition=8,
      _setting_in_stack=embedding_spec.TableSettingInStack(
          stack_name="one_table_to_rule_them_all",
          padded_vocab_size=48,
          padded_embedding_dim=8,
          row_offset_in_shard=0,
          shard_rotation=0,
      ),
      _stacked_table_spec=embedding_spec.StackedTableSpec(
          stack_name="one_table_to_rule_them_all",
          stack_vocab_size=48,
          stack_embedding_dim=8,
          optimizer=embedding_spec.SGDOptimizerSpec(
              learning_rate=0.001,
          ),
          combiner="sum",
          total_sample_count=16,
          max_ids_per_partition=16,
          max_unique_ids_per_partition=16,
      ),
  )
  table_spec_b = embedding_spec.TableSpec(
      vocabulary_size=16,
      embedding_dim=8,
      initializer=lambda: np.zeros((16, 8), dtype=np.float32),
      optimizer=embedding_spec.SGDOptimizerSpec(
          learning_rate=0.001,
      ),
      combiner="sum",
      name="table_b",
      max_ids_per_partition=8,
      max_unique_ids_per_partition=8,
      _setting_in_stack=embedding_spec.TableSettingInStack(
          stack_name="one_table_to_rule_them_all",
          padded_vocab_size=48,
          padded_embedding_dim=8,
          row_offset_in_shard=0,
          shard_rotation=0,
      ),
      _stacked_table_spec=embedding_spec.StackedTableSpec(
          stack_name="one_table_to_rule_them_all",
          stack_vocab_size=48,
          stack_embedding_dim=8,
          optimizer=embedding_spec.SGDOptimizerSpec(
              learning_rate=0.001,
          ),
          combiner="sum",
          total_sample_count=16,
          max_ids_per_partition=16,
          max_unique_ids_per_partition=16,
      ),
  )
  feature_spec_a = embedding_spec.FeatureSpec(
      table_spec=table_spec_a,
      input_shape=[8, 8],
      output_shape=[
          4,
          table_spec_a.embedding_dim,
      ],
      name="feature_spec_a",
      _id_transformation=embedding_spec.FeatureIdTransformation(
          row_offset=0,
          col_offset=0,
          col_shift=0,
      ),
  )
  feature_spec_b = embedding_spec.FeatureSpec(
      table_spec=table_spec_b,
      input_shape=[8, 4],
      output_shape=[
          8,
          table_spec_b.embedding_dim,
      ],
      name="feature_spec_b",
      _id_transformation=embedding_spec.FeatureIdTransformation(
          row_offset=8,
          col_offset=32,
          col_shift=0,
      ),
  )
  input_features_a = np.array(
      [
          [5, 18, 0, 20, 0, 2, 31, 3],
          [18, 0, 20, 6, 1, 28, 5, 8],
          [0, 20, 6, 15, 12, 7, 3, 11],
          [18, 0, 7, 3, 6, 4, 19, 2],
          [18, 0, 20, 6, 1, 28, 5, 8],
          [0, 20, 6, 15, 12, 7, 3, 11],
          [5, 18, 0, 20, 0, 2, 31, 3],
          [18, 0, 20, 6, 1, 28, 5, 8],
      ],
      dtype=np.int32,
  )
  input_weights_a = np.array(
      [
          [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
          [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
          [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
          [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
          [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
          [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
          [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
          [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
      ],
      np.float32,
  )
  input_features_b = np.array(
      [
          [2, 4, 6, 8],
          [10, 12, 14, 14],
          [1, 3, 5, 7],
          [9, 11, 13, 15],
          [3, 4, 5, 6],
          [7, 8, 9, 10],
          [4, 5, 6, 7],
          [8, 9, 10, 11],
      ],
      dtype=np.int32,
  )
  input_weights_b = np.array(
      [
          [1.0, 1.0, 1.0, 1.0],
          [1.0, 1.0, 1.0, 1.0],
          [1.0, 1.0, 1.0, 1.0],
          [1.0, 1.0, 1.0, 1.0],
          [1.0, 1.0, 1.0, 1.0],
          [1.0, 1.0, 1.0, 1.0],
          [1.0, 1.0, 1.0, 1.0],
          [1.0, 1.0, 1.0, 1.0],
      ],
      dtype=np.float32,
  )

  @parameterized.parameters(False, True)
  def test_multi_process_fdo(self, has_leading_dimension):
    feature_spec_1 = embedding_spec.FeatureSpec(
        table_spec=self.table_spec_a,
        input_shape=[16, 8],
        output_shape=[
            4,
            self.table_spec_a.embedding_dim,
        ],
        name="feature_spec_a",
        _id_transformation=embedding_spec.FeatureIdTransformation(
            row_offset=0,
            col_offset=0,
            col_shift=0,
        ),
    )
    feature_spec_2 = embedding_spec.FeatureSpec(
        table_spec=self.table_spec_b,
        input_shape=[16, 4],
        output_shape=[
            8,
            self.table_spec_b.embedding_dim,
        ],
        name="feature_spec_b",
        _id_transformation=embedding_spec.FeatureIdTransformation(
            row_offset=8,
            col_offset=32,
            col_shift=0,
        ),
    )
    out_path = self.create_tempdir().full_path
    fdo_client = file_fdo_client.NPZFileFDOClient(out_path)
    batch_number = 42
    *_, stats = pybind_input_preprocessing.preprocess_sparse_dense_matmul_input(
        [self.input_features_a, self.input_features_b],
        [self.input_weights_a, self.input_weights_b],
        [feature_spec_1, feature_spec_2],
        local_device_count=1,
        global_device_count=2,
        num_sc_per_device=4,
        sc_simd_width=8,
        hbm_word_size_in_4b=8,
        sharding_strategy=ShardingStrategy.MOD,
        has_leading_dimension=has_leading_dimension,
        allow_id_dropping=False,
        batch_number=batch_number,
    )
    stats = embedding.SparseDenseMatmulInputStats.from_cc(stats)
    fdo_client.record(stats)
    fdo_client.publish()
    # Duplicated ids on row 0 and 6 are combined.
    np.testing.assert_equal(
        stats.max_ids_per_partition["one_table_to_rule_them_all"],
        np.array([4, 2, 5, 6, 5, 3, 3, 5], dtype=np.int32),
    )
    np.testing.assert_equal(
        stats.max_unique_ids_per_partition["one_table_to_rule_them_all"],
        np.array([3, 2, 4, 5, 4, 2, 3, 4], dtype=np.int32),
    )


class InputPreprocessingTest(parameterized.TestCase):
  table_spec = embedding_spec.TableSpec(
      vocabulary_size=32,
      embedding_dim=8,
      initializer=lambda: np.zeros((32, 8), dtype=np.float32),
      optimizer=embedding_spec.SGDOptimizerSpec(
          learning_rate=0.001,
      ),
      combiner="sum",
      name="table",
      max_ids_per_partition=32,
      max_unique_ids_per_partition=32,
  )
  ragged_input_table_spec = embedding_spec.TableSpec(
      vocabulary_size=16,
      embedding_dim=8,
      initializer=lambda: np.zeros((16, 8), dtype=np.float32),
      optimizer=embedding_spec.SGDOptimizerSpec(
          learning_rate=0.001,
      ),
      combiner="sum",
      name="ragged_features_table",
      max_ids_per_partition=16,
      max_unique_ids_per_partition=16,
  )
  singleton_input_table_spec = embedding_spec.TableSpec(
      vocabulary_size=16,
      embedding_dim=8,
      initializer=lambda: np.zeros((16, 8), dtype=np.float32),
      optimizer=embedding_spec.SGDOptimizerSpec(
          learning_rate=0.001,
      ),
      combiner="sum",
      name="singleton_features_table",
      max_ids_per_partition=12,
      max_unique_ids_per_partition=12,
  )
  feature_spec = embedding_spec.FeatureSpec(
      table_spec=table_spec,
      input_shape=[4, 4],
      output_shape=[
          4,
          table_spec.embedding_dim,
      ],
      name="feature",
  )
  ragged_input_feature_spec = embedding_spec.FeatureSpec(
      table_spec=ragged_input_table_spec,
      input_shape=[8, 4],
      output_shape=[
          8,
          ragged_input_table_spec.embedding_dim,
      ],
      name="ragged_input_feature",
  )
  singleton_input_feature_spec = embedding_spec.FeatureSpec(
      table_spec=singleton_input_table_spec,
      input_shape=[16, 1],
      output_shape=[
          16,
          singleton_input_table_spec.embedding_dim,
      ],
      name="singleton_input_feature",
  )
  input_features = np.array(
      [
          [5, 18, 0, 20, 0, 2, 31, 3],
          [18, 0, 20, 6, 1, 28, 5, 8],
          [0, 20, 6, 15, 12, 7, 3, 11],
          [18, 0, 7, 3, 6, 4, 19, 2],
      ],
      dtype=np.int32,
  )
  ragged_input_features = np.array(
      [
          np.array([5, 18], dtype=np.int32),
          np.array([0, 2, 31], dtype=np.int32),
          np.array([18, 0, 20, 6], dtype=np.int32),
          np.array([1, 28, 5, 8], dtype=np.int32),
          np.array([0], dtype=np.int32),
          np.array([12, 7, 3, 11], dtype=np.int32),
          np.array([18, 0, 7, 3], dtype=np.int32),
          np.array([6, 4, 19, 2], dtype=np.int32),
      ],
      dtype=object,
  )
  singleton_input_features = np.array(
      [
          [5],
          [18],
          [0],
          [20],
          [6],
          [15],
          [12],
          [7],
          [3],
          [11],
          [8],
          [26],
          [0],
          [18],
          [7],
          [2],
      ],
      dtype=np.int32,
  )
  singleton_input_weights = np.array(
      [
          [1.0],
          [1.0],
          [1.0],
          [1.0],
          [1.0],
          [1.0],
          [1.0],
          [1.0],
          [1.0],
          [1.0],
          [1.0],
          [1.0],
          [1.0],
          [1.0],
          [1.0],
          [1.0],
      ],
      dtype=np.float32,
  )
  input_weights = np.array(
      [
          [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
          [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
          [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
          [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
      ],
      np.float32,
  )
  ragged_input_weights = np.array(
      [
          np.array([1.0, 1.0], dtype=np.float32),
          np.array([1.0, 1.0, 1.0], dtype=np.float32),
          np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
          np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
          np.array([1.0], dtype=np.float32),
          np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
          np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
          np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
      ],
      dtype=object,
  )

  @override
  def setUp(self):
    super().setUp()
    embedding.prepare_feature_specs_for_training(
        self.feature_spec,
        global_device_count=1,
        num_sc_per_device=4,
    )
    embedding.prepare_feature_specs_for_training(
        self.singleton_input_feature_spec,
        global_device_count=1,
        num_sc_per_device=4,
    )
    embedding.prepare_feature_specs_for_training(
        self.ragged_input_feature_spec,
        global_device_count=1,
        num_sc_per_device=4,
    )

  @parameterized.parameters(False, True)
  def test_correct_input_preprocessing_single_column(
      self, has_leading_dimension
  ):
    local_device_count = 1
    num_sc_per_device = 4
    batch_number = 42
    row_pointers, embedding_ids, sample_ids, gains, *_ = (
        pybind_input_preprocessing.preprocess_sparse_dense_matmul_input(
            [self.singleton_input_features],
            [self.singleton_input_weights],
            [self.singleton_input_feature_spec],
            local_device_count=local_device_count,
            global_device_count=1,
            num_sc_per_device=num_sc_per_device,
            sc_simd_width=8,
            hbm_word_size_in_4b=8,
            sharding_strategy=ShardingStrategy.MOD,
            has_leading_dimension=False,
            allow_id_dropping=False,
            batch_number=batch_number,
        )
    )
    # Prepare expected outputs.
    expected_lhs_row_pointers = np.array(
        [
            2,
            9,
            17,
            24,
            24,
            24,
            24,
            24,
            1,
            8,
            9,
            18,
            24,
            24,
            24,
            24,
            1,
            8,
            9,
            18,
            24,
            24,
            24,
            24,
            1,
            8,
            10,
            17,
            24,
            24,
            24,
            24,
        ],
        dtype=np.int32,
    )

    expected_lhs_local_sample_ids = np.full(
        (16 * 4 * 4,),
        constants.PADDING_VALUE,
        dtype=np.int32,
    )
    expected_lhs_local_sample_ids[0] = 2
    expected_lhs_local_sample_ids[1] = 3
    expected_lhs_local_sample_ids[8] = 0
    expected_lhs_local_sample_ids[16] = 1
    expected_lhs_local_sample_ids[64] = 2
    expected_lhs_local_sample_ids[72] = 0
    expected_lhs_local_sample_ids[80] = 3
    expected_lhs_local_sample_ids[81] = 1
    expected_lhs_local_sample_ids[128] = 2
    expected_lhs_local_sample_ids[136] = 3
    expected_lhs_local_sample_ids[144] = 0
    expected_lhs_local_sample_ids[145] = 1
    expected_lhs_local_sample_ids[192] = 0
    expected_lhs_local_sample_ids[200] = 3
    expected_lhs_local_sample_ids[201] = 1
    expected_lhs_local_sample_ids[208] = 2

    expected_lhs_local_embedding_ids = np.full(
        (16 * 4 * 4,),
        constants.PADDING_VALUE,
        dtype=np.int32,
    )
    expected_lhs_local_embedding_ids[0] = 0
    expected_lhs_local_embedding_ids[1] = 5
    expected_lhs_local_embedding_ids[8] = 1
    expected_lhs_local_embedding_ids[16] = 4
    expected_lhs_local_embedding_ids[64] = 3
    expected_lhs_local_embedding_ids[72] = 1
    expected_lhs_local_embedding_ids[80] = 1
    expected_lhs_local_embedding_ids[81] = 3
    expected_lhs_local_embedding_ids[128] = 2
    expected_lhs_local_embedding_ids[136] = 6
    expected_lhs_local_embedding_ids[144] = 0
    expected_lhs_local_embedding_ids[145] = 2
    expected_lhs_local_embedding_ids[192] = 0
    expected_lhs_local_embedding_ids[200] = 0
    expected_lhs_local_embedding_ids[201] = 4
    expected_lhs_local_embedding_ids[208] = 1

    expected_lhs_gains = np.full(
        (16 * 4 * 4,),
        np.nan,
        dtype=np.float32,
    )
    expected_lhs_gains[0] = 1.0
    expected_lhs_gains[1] = 1.0
    expected_lhs_gains[8] = 1.0
    expected_lhs_gains[16] = 1.0
    expected_lhs_gains[64] = 1.0
    expected_lhs_gains[72] = 1.0
    expected_lhs_gains[80] = 1.0
    expected_lhs_gains[81] = 1.0
    expected_lhs_gains[128] = 1.0
    expected_lhs_gains[136] = 1.0
    expected_lhs_gains[144] = 1.0
    expected_lhs_gains[145] = 1.0
    expected_lhs_gains[192] = 1.0
    expected_lhs_gains[200] = 1.0
    expected_lhs_gains[201] = 1.0
    expected_lhs_gains[208] = 1.0

    # Compare the results.
    self.assertLen(row_pointers, 1)
    self.assertLen(embedding_ids, 1)
    self.assertLen(sample_ids, 1)
    self.assertLen(gains, 1)

    # If PMAP, then flatten result for numerical comparisons.
    if has_leading_dimension:
      row_pointers[self.singleton_input_table_spec.name] = row_pointers[
          self.singleton_input_table_spec.name
      ].reshape(-1)
      sample_ids[self.singleton_input_table_spec.name] = sample_ids[
          self.singleton_input_table_spec.name
      ].reshape(-1)
      gains[self.singleton_input_table_spec.name] = gains[
          self.singleton_input_table_spec.name
      ].reshape(-1)
      embedding_ids[self.singleton_input_table_spec.name] = embedding_ids[
          self.singleton_input_table_spec.name
      ].reshape(-1)
    np.testing.assert_equal(
        row_pointers[self.singleton_input_table_spec.name],
        expected_lhs_row_pointers,
    )
    assert_equal_coo_buffer = functools.partial(
        test_utils.assert_equal_coo_buffer,
        local_device_count,
        num_sc_per_device,
        row_pointers[self.singleton_input_table_spec.name],
    )
    assert_equal_coo_buffer(
        sample_ids[self.singleton_input_table_spec.name],
        expected_lhs_local_sample_ids,
    )
    assert_equal_coo_buffer(
        embedding_ids[self.singleton_input_table_spec.name],
        expected_lhs_local_embedding_ids,
    )
    assert_equal_coo_buffer(
        gains[self.singleton_input_table_spec.name],
        expected_lhs_gains,
    )

  @parameterized.parameters(False, True)
  def test_correct_input_preprocessing_multiple_columns(
      self, has_leading_dimension
  ):
    local_device_count = 1
    num_sc_per_device = 4
    batch_number = 42
    row_pointers, embedding_ids, sample_ids, gains, *_ = (
        pybind_input_preprocessing.preprocess_sparse_dense_matmul_input(
            [self.input_features],
            [self.input_weights],
            [self.feature_spec],
            local_device_count=local_device_count,
            global_device_count=1,
            num_sc_per_device=num_sc_per_device,
            sc_simd_width=8,
            hbm_word_size_in_4b=8,
            sharding_strategy=ShardingStrategy.MOD,
            has_leading_dimension=has_leading_dimension,
            allow_id_dropping=False,
            batch_number=batch_number,
        )
    )
    with self.subTest(name="RowPointerEquality"):
      expected_lhs_row_pointers = np.array(
          [
              2,
              9,
              18,
              26,
              32,
              32,
              32,
              32,
              4,
              10,
              18,
              24,
              24,
              24,
              24,
              24,
              3,
              8,
              9,
              20,
              24,
              24,
              24,
              24,
              2,
              8,
              11,
              19,
              24,
              24,
              24,
              24,
          ],
          dtype=np.int32,
      )
      if has_leading_dimension:
        row_pointers[self.table_spec.name] = row_pointers[
            self.table_spec.name
        ].reshape(-1)
      np.testing.assert_equal(
          row_pointers[self.table_spec.name], expected_lhs_row_pointers
      )
    assert_equal_coo_buffer = functools.partial(
        test_utils.assert_equal_coo_buffer,
        local_device_count,
        num_sc_per_device,
        row_pointers[self.table_spec.name],
    )
    coo_buffer_size = 32 * 4 * 4
    with self.subTest(name="EmbeddingIdsEqaulity"):
      coo_buffer_size_per_sc = coo_buffer_size // 4

      expected_lhs_local_embedding_ids = np.full(
          (coo_buffer_size,),
          constants.PADDING_VALUE,
          dtype=np.int32,
      )
      expected_lhs_local_embedding_ids[0] = 0
      expected_lhs_local_embedding_ids[1] = 5
      expected_lhs_local_embedding_ids[8] = 1
      expected_lhs_local_embedding_ids[16] = 0
      expected_lhs_local_embedding_ids[17] = 4
      expected_lhs_local_embedding_ids[24] = 0
      expected_lhs_local_embedding_ids[25] = 7

      sc_1_start = coo_buffer_size_per_sc
      expected_lhs_local_embedding_ids[sc_1_start + 0] = 0
      expected_lhs_local_embedding_ids[sc_1_start + 1] = 2
      expected_lhs_local_embedding_ids[sc_1_start + 2] = 5
      expected_lhs_local_embedding_ids[sc_1_start + 3] = 7
      expected_lhs_local_embedding_ids[sc_1_start + 8] = 0
      expected_lhs_local_embedding_ids[sc_1_start + 9] = 1
      expected_lhs_local_embedding_ids[sc_1_start + 16] = 1
      expected_lhs_local_embedding_ids[sc_1_start + 17] = 4

      sc_2_start = coo_buffer_size_per_sc * 2
      expected_lhs_local_embedding_ids[sc_2_start + 0] = 0
      expected_lhs_local_embedding_ids[sc_2_start + 1] = 3
      expected_lhs_local_embedding_ids[sc_2_start + 2] = 5
      expected_lhs_local_embedding_ids[sc_2_start + 8] = 1
      expected_lhs_local_embedding_ids[sc_2_start + 16] = 0
      expected_lhs_local_embedding_ids[sc_2_start + 17] = 1
      expected_lhs_local_embedding_ids[sc_2_start + 18] = 2
      expected_lhs_local_embedding_ids[sc_2_start + 19] = 3

      sc_3_start = coo_buffer_size_per_sc * 3
      expected_lhs_local_embedding_ids[sc_3_start + 0] = 0
      expected_lhs_local_embedding_ids[sc_3_start + 1] = 1
      expected_lhs_local_embedding_ids[sc_3_start + 8] = 0
      expected_lhs_local_embedding_ids[sc_3_start + 9] = 1
      expected_lhs_local_embedding_ids[sc_3_start + 10] = 4
      expected_lhs_local_embedding_ids[sc_3_start + 16] = 0
      expected_lhs_local_embedding_ids[sc_3_start + 17] = 1
      expected_lhs_local_embedding_ids[sc_3_start + 18] = 4

      if has_leading_dimension:
        embedding_ids[self.table_spec.name] = embedding_ids[
            self.table_spec.name
        ].reshape(-1)
      assert_equal_coo_buffer(
          embedding_ids[self.table_spec.name],
          expected_lhs_local_embedding_ids,
      )

    with self.subTest(name="SampleIdsEqaulity"):
      expected_lhs_local_sample_ids = np.full(
          (coo_buffer_size,),
          constants.PADDING_VALUE,
          dtype=np.int32,
      )
      expected_lhs_local_sample_ids[0] = 0
      expected_lhs_local_sample_ids[1] = 0
      expected_lhs_local_sample_ids[8] = 0
      expected_lhs_local_sample_ids[16] = 0
      expected_lhs_local_sample_ids[17] = 0
      expected_lhs_local_sample_ids[24] = 0
      expected_lhs_local_sample_ids[25] = 0

      sc_1_start = coo_buffer_size_per_sc
      expected_lhs_local_sample_ids[sc_1_start + 0] = 0
      expected_lhs_local_sample_ids[sc_1_start + 1] = 0
      expected_lhs_local_sample_ids[sc_1_start + 2] = 0
      expected_lhs_local_sample_ids[sc_1_start + 3] = 0
      expected_lhs_local_sample_ids[sc_1_start + 8] = 0
      expected_lhs_local_sample_ids[sc_1_start + 9] = 0
      expected_lhs_local_sample_ids[sc_1_start + 16] = 0
      expected_lhs_local_sample_ids[sc_1_start + 17] = 0

      sc_2_start = coo_buffer_size_per_sc * 2
      expected_lhs_local_sample_ids[sc_2_start + 0] = 0
      expected_lhs_local_sample_ids[sc_2_start + 1] = 0
      expected_lhs_local_sample_ids[sc_2_start + 2] = 0
      expected_lhs_local_sample_ids[sc_2_start + 8] = 0
      expected_lhs_local_sample_ids[sc_2_start + 16] = 0
      expected_lhs_local_sample_ids[sc_2_start + 17] = 0
      expected_lhs_local_sample_ids[sc_2_start + 18] = 0
      expected_lhs_local_sample_ids[sc_2_start + 19] = 0

      sc_3_start = coo_buffer_size_per_sc * 3
      expected_lhs_local_sample_ids[sc_3_start + 0] = 0
      expected_lhs_local_sample_ids[sc_3_start + 1] = 0
      expected_lhs_local_sample_ids[sc_3_start + 8] = 0
      expected_lhs_local_sample_ids[sc_3_start + 9] = 0
      expected_lhs_local_sample_ids[sc_3_start + 10] = 0
      expected_lhs_local_sample_ids[sc_3_start + 16] = 0
      expected_lhs_local_sample_ids[sc_3_start + 17] = 0
      expected_lhs_local_sample_ids[sc_3_start + 18] = 0

      if has_leading_dimension:
        sample_ids[self.table_spec.name] = sample_ids[
            self.table_spec.name
        ].reshape(-1)
      assert_equal_coo_buffer(
          sample_ids[self.table_spec.name],
          expected_lhs_local_sample_ids,
      )

    with self.subTest(name="GainsEqualityTest"):
      coo_buffer_size_per_sc = coo_buffer_size // 4

      expected_lhs_gains = np.full(
          (coo_buffer_size,),
          np.nan,
          dtype=np.float32,
      )
      expected_lhs_gains[0] = 2.0
      expected_lhs_gains[1] = 1.0
      expected_lhs_gains[8] = 1.0
      expected_lhs_gains[16] = 1.0
      expected_lhs_gains[17] = 1.0
      expected_lhs_gains[24] = 1.0
      expected_lhs_gains[25] = 1.0

      sc_1_start = coo_buffer_size_per_sc
      expected_lhs_gains[sc_1_start + 0] = 1.0
      expected_lhs_gains[sc_1_start + 1] = 1.0
      expected_lhs_gains[sc_1_start + 2] = 1.0
      expected_lhs_gains[sc_1_start + 3] = 1.0
      expected_lhs_gains[sc_1_start + 8] = 1.0
      expected_lhs_gains[sc_1_start + 9] = 1.0
      expected_lhs_gains[sc_1_start + 16] = 1.0
      expected_lhs_gains[sc_1_start + 17] = 1.0

      sc_2_start = coo_buffer_size_per_sc * 2
      expected_lhs_gains[sc_2_start + 0] = 1.0
      expected_lhs_gains[sc_2_start + 1] = 1.0
      expected_lhs_gains[sc_2_start + 2] = 1.0
      expected_lhs_gains[sc_2_start + 8] = 1.0
      expected_lhs_gains[sc_2_start + 16] = 1.0
      expected_lhs_gains[sc_2_start + 17] = 1.0
      expected_lhs_gains[sc_2_start + 18] = 1.0
      expected_lhs_gains[sc_2_start + 19] = 1.0

      sc_3_start = coo_buffer_size_per_sc * 3
      expected_lhs_gains[sc_3_start + 0] = 1.0
      expected_lhs_gains[sc_3_start + 1] = 1.0
      expected_lhs_gains[sc_3_start + 8] = 1.0
      expected_lhs_gains[sc_3_start + 9] = 1.0
      expected_lhs_gains[sc_3_start + 10] = 1.0
      expected_lhs_gains[sc_3_start + 16] = 1.0
      expected_lhs_gains[sc_3_start + 17] = 1.0
      expected_lhs_gains[sc_3_start + 18] = 1.0

      if has_leading_dimension:
        gains[self.table_spec.name] = gains[self.table_spec.name].reshape(-1)
      assert_equal_coo_buffer(gains[self.table_spec.name], expected_lhs_gains)

  @parameterized.parameters(False, True)
  def test_mean_combiner(self, has_leading_dimension):
    table_spec = embedding_spec.TableSpec(
        vocabulary_size=16,
        embedding_dim=8,
        initializer=lambda: np.zeros((16, 8), dtype=np.float32),
        optimizer=embedding_spec.SGDOptimizerSpec(
            learning_rate=0.001,
        ),
        combiner="mean",
        name="table_b",
        max_ids_per_partition=8,
        max_unique_ids_per_partition=8,
        _setting_in_stack=embedding_spec.TableSettingInStack(
            stack_name="one_table_to_rule_them_all",
            padded_vocab_size=48,
            padded_embedding_dim=8,
            row_offset_in_shard=0,
            shard_rotation=0,
        ),
        _stacked_table_spec=embedding_spec.StackedTableSpec(
            stack_name="one_table_to_rule_them_all",
            stack_vocab_size=48,
            stack_embedding_dim=8,
            optimizer=embedding_spec.SGDOptimizerSpec(
                learning_rate=0.001,
            ),
            combiner="mean",
            total_sample_count=16,
            max_ids_per_partition=32,
            max_unique_ids_per_partition=32,
        ),
    )
    feature_spec = embedding_spec.FeatureSpec(
        table_spec=table_spec,
        input_shape=[8, 4],
        output_shape=[
            8,
            table_spec.embedding_dim,
        ],
        name="feature_spec_b",
        _id_transformation=embedding_spec.FeatureIdTransformation(
            row_offset=0,
            col_offset=32,
            col_shift=4,
        ),
    )
    batch_number = 42
    local_device_count = 1
    num_sc_per_device = 4
    row_pointers, _, _, gains, *_ = (
        pybind_input_preprocessing.preprocess_sparse_dense_matmul_input(
            [self.input_features],
            [self.input_weights],
            [feature_spec],
            local_device_count=local_device_count,
            global_device_count=1,
            num_sc_per_device=num_sc_per_device,
            sc_simd_width=8,
            hbm_word_size_in_4b=8,
            sharding_strategy=ShardingStrategy.MOD,
            has_leading_dimension=has_leading_dimension,
            allow_id_dropping=False,
            batch_number=batch_number,
        )
    )

    coo_buffer_size = 32 * 4 * 4

    assert_equal_coo_buffer = functools.partial(
        test_utils.assert_equal_coo_buffer,
        local_device_count,
        num_sc_per_device,
        row_pointers["one_table_to_rule_them_all"],
    )

    with self.subTest(name="GainsEqualityTest"):
      coo_buffer_size_per_sc = coo_buffer_size // 4

      expected_lhs_gains = np.full(
          (coo_buffer_size,),
          np.nan,
          dtype=np.float32,
      )
      expected_lhs_gains[0] = 2.0 / 8
      expected_lhs_gains[1] = 1.0 / 8
      expected_lhs_gains[8] = 1.0 / 8
      expected_lhs_gains[16] = 1.0 / 8
      expected_lhs_gains[17] = 1.0 / 8
      expected_lhs_gains[24] = 1.0 / 8
      expected_lhs_gains[25] = 1.0 / 8

      sc_1_start = coo_buffer_size_per_sc
      expected_lhs_gains[sc_1_start + 0] = 1.0 / 8
      expected_lhs_gains[sc_1_start + 1] = 1.0 / 8
      expected_lhs_gains[sc_1_start + 2] = 1.0 / 8
      expected_lhs_gains[sc_1_start + 3] = 1.0 / 8
      expected_lhs_gains[sc_1_start + 8] = 1.0 / 8
      expected_lhs_gains[sc_1_start + 9] = 1.0 / 8
      expected_lhs_gains[sc_1_start + 16] = 1.0 / 8
      expected_lhs_gains[sc_1_start + 17] = 1.0 / 8

      sc_2_start = coo_buffer_size_per_sc * 2
      expected_lhs_gains[sc_2_start + 0] = 1.0 / 8
      expected_lhs_gains[sc_2_start + 1] = 1.0 / 8
      expected_lhs_gains[sc_2_start + 2] = 1.0 / 8
      expected_lhs_gains[sc_2_start + 8] = 1.0 / 8
      expected_lhs_gains[sc_2_start + 16] = 1.0 / 8
      expected_lhs_gains[sc_2_start + 17] = 1.0 / 8
      expected_lhs_gains[sc_2_start + 18] = 1.0 / 8
      expected_lhs_gains[sc_2_start + 19] = 1.0 / 8

      sc_3_start = coo_buffer_size_per_sc * 3
      expected_lhs_gains[sc_3_start + 0] = 1.0 / 8
      expected_lhs_gains[sc_3_start + 1] = 1.0 / 8
      expected_lhs_gains[sc_3_start + 8] = 1.0 / 8
      expected_lhs_gains[sc_3_start + 9] = 1.0 / 8
      expected_lhs_gains[sc_3_start + 10] = 1.0 / 8
      expected_lhs_gains[sc_3_start + 16] = 1.0 / 8
      expected_lhs_gains[sc_3_start + 17] = 1.0 / 8
      expected_lhs_gains[sc_3_start + 18] = 1.0 / 8

      if has_leading_dimension:
        gains["one_table_to_rule_them_all"] = gains[
            "one_table_to_rule_them_all"
        ].reshape(-1)
      assert_equal_coo_buffer(
          gains["one_table_to_rule_them_all"], expected_lhs_gains
      )

  def test_correct_input_preprocessing_multiple_features_two_local_four_global_devices(
      self,
  ):
    # Outputs with leading dimension (pmap)
    local_device_count = 2
    num_sc_per_device = 4
    batch_number = 42
    row_pointers, embedding_ids, sample_ids, gains, *_ = (
        pybind_input_preprocessing.preprocess_sparse_dense_matmul_input(
            [
                self.singleton_input_features,
                self.ragged_input_features,
            ],
            [
                self.singleton_input_weights,
                self.ragged_input_weights,
            ],
            [
                self.singleton_input_feature_spec,
                self.ragged_input_feature_spec,
            ],
            local_device_count=local_device_count,
            global_device_count=4,
            num_sc_per_device=num_sc_per_device,
            sc_simd_width=8,
            hbm_word_size_in_4b=8,
            sharding_strategy=ShardingStrategy.MOD,
            has_leading_dimension=True,
            allow_id_dropping=False,
            batch_number=batch_number,
        )
    )
    # outputs without leading dimension (jit)
    batch_number = 42
    (
        row_pointers_flattened,
        embedding_ids_flattened,
        sample_ids_flattened,
        gains_flattened,
        *_,
    ) = pybind_input_preprocessing.preprocess_sparse_dense_matmul_input(
        [
            self.singleton_input_features,
            self.ragged_input_features,
        ],
        [
            self.singleton_input_weights,
            self.ragged_input_weights,
        ],
        [
            self.singleton_input_feature_spec,
            self.ragged_input_feature_spec,
        ],
        local_device_count=2,
        global_device_count=4,
        num_sc_per_device=4,
        sc_simd_width=8,
        hbm_word_size_in_4b=8,
        sharding_strategy=ShardingStrategy.MOD,
        has_leading_dimension=False,
        allow_id_dropping=False,
        batch_number=batch_number,
    )
    with self.subTest(name="RowPointerEquality"):
      self.assertLen(row_pointers, 2)
      expected_singleton_table_row_pointers = np.array([
          [
              0,
              0,
              1,
              8,
              8,
              9,
              16,
              16,
              16,
              16,
              16,
              16,
              16,
              16,
              16,
              16,
              1,
              8,
              8,
              8,
              9,
              16,
              16,
              16,
              16,
              16,
              16,
              16,
              16,
              16,
              16,
              16,
              0,
              0,
              0,
              0,
              0,
              0,
              1,
              8,
              8,
              8,
              8,
              8,
              8,
              8,
              8,
              9,
              0,
              0,
              0,
              0,
              0,
              0,
              0,
              1,
              8,
              8,
              8,
              8,
              9,
              16,
              16,
              16,
          ],
          [
              0,
              0,
              0,
              1,
              8,
              8,
              8,
              8,
              8,
              8,
              8,
              9,
              16,
              16,
              16,
              16,
              0,
              0,
              0,
              0,
              0,
              0,
              0,
              0,
              1,
              8,
              9,
              16,
              16,
              16,
              16,
              16,
              1,
              8,
              9,
              16,
              16,
              16,
              16,
              16,
              16,
              16,
              16,
              16,
              16,
              16,
              16,
              16,
              0,
              0,
              1,
              8,
              8,
              8,
              8,
              9,
              16,
              16,
              16,
              16,
              16,
              16,
              16,
              16,
          ],
      ])
      expected_ragged_table_pow_pointers = np.array(
          [
              [
                  0,
                  0,
                  1,
                  8,
                  8,
                  9,
                  16,
                  16,
                  16,
                  16,
                  16,
                  16,
                  16,
                  16,
                  16,
                  16,
                  1,
                  8,
                  9,
                  16,
                  16,
                  16,
                  16,
                  16,
                  16,
                  16,
                  16,
                  16,
                  16,
                  16,
                  16,
                  17,
                  1,
                  8,
                  9,
                  16,
                  17,
                  24,
                  25,
                  32,
                  32,
                  32,
                  32,
                  32,
                  32,
                  32,
                  32,
                  32,
                  0,
                  1,
                  8,
                  8,
                  8,
                  9,
                  16,
                  16,
                  17,
                  24,
                  24,
                  24,
                  25,
                  32,
                  32,
                  32,
              ],
              [
                  1,
                  8,
                  8,
                  8,
                  8,
                  8,
                  8,
                  8,
                  8,
                  8,
                  8,
                  8,
                  8,
                  8,
                  8,
                  8,
                  0,
                  0,
                  0,
                  1,
                  8,
                  8,
                  8,
                  9,
                  16,
                  16,
                  16,
                  17,
                  25,
                  32,
                  32,
                  32,
                  1,
                  8,
                  9,
                  17,
                  24,
                  24,
                  24,
                  25,
                  32,
                  32,
                  32,
                  32,
                  32,
                  32,
                  32,
                  32,
                  0,
                  0,
                  1,
                  9,
                  17,
                  24,
                  25,
                  32,
                  32,
                  32,
                  32,
                  32,
                  32,
                  32,
                  32,
                  32,
              ],
          ],
          dtype=np.int32,
      )
      np.testing.assert_equal(
          row_pointers[self.singleton_input_table_spec.name],
          expected_singleton_table_row_pointers,
      )
      np.testing.assert_equal(
          row_pointers[self.ragged_input_table_spec.name],
          expected_ragged_table_pow_pointers,
      )
      np.testing.assert_equal(
          row_pointers_flattened[self.singleton_input_table_spec.name],
          np.ravel(expected_singleton_table_row_pointers),
      )
      np.testing.assert_equal(
          row_pointers_flattened[self.ragged_input_table_spec.name],
          np.ravel(expected_ragged_table_pow_pointers),
      )

    with self.subTest(name="EmbeddingIdsEqaulity"):
      expected_ragged_table_embedding_ids = np.full(
          (2, 1024),
          constants.PADDING_VALUE,
          dtype=np.int32,
      )
      expected_ragged_table_embedding_ids[0, 0] = 1
      expected_ragged_table_embedding_ids[0, 8] = 0
      expected_ragged_table_embedding_ids[0, 256] = 0
      expected_ragged_table_embedding_ids[0, 264] = 0
      expected_ragged_table_embedding_ids[0, 272] = 1
      expected_ragged_table_embedding_ids[0, 512] = 0
      expected_ragged_table_embedding_ids[0, 520] = 1
      expected_ragged_table_embedding_ids[0, 528] = 1
      expected_ragged_table_embedding_ids[0, 536] = 0
      expected_ragged_table_embedding_ids[0, 768] = 0
      expected_ragged_table_embedding_ids[0, 776] = 0
      expected_ragged_table_embedding_ids[0, 784] = 0
      expected_ragged_table_embedding_ids[0, 792] = 1

      expected_ragged_table_embedding_ids[1, 0] = 0
      expected_ragged_table_embedding_ids[1, 256] = 0
      expected_ragged_table_embedding_ids[1, 264] = 0
      expected_ragged_table_embedding_ids[1, 272] = 0
      expected_ragged_table_embedding_ids[1, 280] = 0
      expected_ragged_table_embedding_ids[1, 512] = 0
      expected_ragged_table_embedding_ids[1, 520] = 1
      expected_ragged_table_embedding_ids[1, 528] = 0
      expected_ragged_table_embedding_ids[1, 536] = 0
      expected_ragged_table_embedding_ids[1, 768] = 0
      expected_ragged_table_embedding_ids[1, 776] = 1
      expected_ragged_table_embedding_ids[1, 784] = 0
      expected_ragged_table_embedding_ids[1, 792] = 0

      expected_singleton_table_embedding_ids = np.full(
          (2, 1024),
          constants.PADDING_VALUE,
          dtype=np.int32,
      )
      expected_singleton_table_embedding_ids[0, 0] = 1
      expected_singleton_table_embedding_ids[0, 8] = 0
      expected_singleton_table_embedding_ids[0, 256] = 0
      expected_singleton_table_embedding_ids[0, 264] = 1
      expected_singleton_table_embedding_ids[0, 512] = 0
      expected_singleton_table_embedding_ids[0, 520] = 0
      expected_singleton_table_embedding_ids[0, 768] = 0
      expected_singleton_table_embedding_ids[0, 776] = 0

      expected_singleton_table_embedding_ids[1, 0] = 0
      expected_singleton_table_embedding_ids[1, 8] = 0
      expected_singleton_table_embedding_ids[1, 256] = 0
      expected_singleton_table_embedding_ids[1, 264] = 1
      expected_singleton_table_embedding_ids[1, 512] = 0
      expected_singleton_table_embedding_ids[1, 520] = 1
      expected_singleton_table_embedding_ids[1, 768] = 0
      expected_singleton_table_embedding_ids[1, 776] = 0

      assert_equal_coo_buffer = functools.partial(
          test_utils.assert_equal_coo_buffer,
          local_device_count,
          num_sc_per_device,
      )
      assert_equal_coo_buffer(
          row_pointers[self.singleton_input_table_spec.name],
          embedding_ids[self.singleton_input_table_spec.name],
          expected_singleton_table_embedding_ids,
      )
      assert_equal_coo_buffer(
          row_pointers[self.ragged_input_table_spec.name],
          embedding_ids[self.ragged_input_table_spec.name],
          expected_ragged_table_embedding_ids,
      )
      assert_equal_coo_buffer(
          row_pointers_flattened[self.singleton_input_table_spec.name],
          embedding_ids_flattened[self.singleton_input_table_spec.name],
          np.ravel(expected_singleton_table_embedding_ids),
      )
      assert_equal_coo_buffer(
          row_pointers_flattened[self.ragged_input_table_spec.name],
          embedding_ids_flattened[self.ragged_input_table_spec.name],
          np.ravel(expected_ragged_table_embedding_ids),
      )

    with self.subTest(name="SampleIdsEqaulity"):
      self.assertLen(sample_ids, 2)
      expected_ragged_table_sample_ids = np.full(
          (2, 1024),
          constants.PADDING_VALUE,
          dtype=np.int32,
      )
      expected_ragged_table_sample_ids[0, 0] = 0
      expected_ragged_table_sample_ids[0, 8] = 0
      expected_ragged_table_sample_ids[0, 256] = 0
      expected_ragged_table_sample_ids[0, 264] = 0
      expected_ragged_table_sample_ids[0, 272] = 0
      expected_ragged_table_sample_ids[0, 512] = 0
      expected_ragged_table_sample_ids[0, 520] = 0
      expected_ragged_table_sample_ids[0, 528] = 0
      expected_ragged_table_sample_ids[0, 536] = 0
      expected_ragged_table_sample_ids[0, 768] = 0
      expected_ragged_table_sample_ids[0, 776] = 0
      expected_ragged_table_sample_ids[0, 784] = 0
      expected_ragged_table_sample_ids[0, 792] = 0

      expected_ragged_table_sample_ids[1, 0] = 0
      expected_ragged_table_sample_ids[1, 256] = 0
      expected_ragged_table_sample_ids[1, 264] = 0
      expected_ragged_table_sample_ids[1, 272] = 0
      expected_ragged_table_sample_ids[1, 280] = 0
      expected_ragged_table_sample_ids[1, 512] = 0
      expected_ragged_table_sample_ids[1, 520] = 0
      expected_ragged_table_sample_ids[1, 528] = 0
      expected_ragged_table_sample_ids[1, 536] = 0
      expected_ragged_table_sample_ids[1, 768] = 0
      expected_ragged_table_sample_ids[1, 776] = 0
      expected_ragged_table_sample_ids[1, 784] = 0
      expected_ragged_table_sample_ids[1, 792] = 0

      expected_singleton_table_sample_ids = np.full(
          (2, 1024),
          constants.PADDING_VALUE,
          dtype=np.int32,
      )
      expected_singleton_table_sample_ids[0, 0] = 1
      expected_singleton_table_sample_ids[0, 8] = 0
      expected_singleton_table_sample_ids[0, 256] = 0
      expected_singleton_table_sample_ids[0, 264] = 1
      expected_singleton_table_sample_ids[0, 512] = 0
      expected_singleton_table_sample_ids[0, 520] = 1
      expected_singleton_table_sample_ids[0, 768] = 1
      expected_singleton_table_sample_ids[0, 776] = 0

      expected_singleton_table_sample_ids[1, 0] = 0
      expected_singleton_table_sample_ids[1, 8] = 1
      expected_singleton_table_sample_ids[1, 256] = 0
      expected_singleton_table_sample_ids[1, 264] = 1
      expected_singleton_table_sample_ids[1, 512] = 0
      expected_singleton_table_sample_ids[1, 520] = 1
      expected_singleton_table_sample_ids[1, 768] = 1
      expected_singleton_table_sample_ids[1, 776] = 0
      assert_equal_coo_buffer(
          row_pointers[self.singleton_input_table_spec.name],
          sample_ids[self.singleton_input_table_spec.name],
          expected_singleton_table_sample_ids,
      )
      assert_equal_coo_buffer(
          row_pointers[self.ragged_input_table_spec.name],
          sample_ids[self.ragged_input_table_spec.name],
          expected_ragged_table_sample_ids,
      )
      assert_equal_coo_buffer(
          row_pointers_flattened[self.singleton_input_table_spec.name],
          sample_ids_flattened[self.singleton_input_table_spec.name],
          np.ravel(expected_singleton_table_sample_ids),
      )
      assert_equal_coo_buffer(
          row_pointers_flattened[self.ragged_input_table_spec.name],
          sample_ids_flattened[self.ragged_input_table_spec.name],
          np.ravel(expected_ragged_table_sample_ids),
      )

    with self.subTest(name="GainsEqualityTest"):
      self.assertLen(gains, 2)
      expected_ragged_table_gains = np.full(
          (2, 1024),
          np.nan,
          dtype=np.float32,
      )
      expected_ragged_table_gains[0, 0] = 1.0
      expected_ragged_table_gains[0, 8] = 1.0
      expected_ragged_table_gains[0, 256] = 1.0
      expected_ragged_table_gains[0, 264] = 1.0
      expected_ragged_table_gains[0, 272] = 1.0
      expected_ragged_table_gains[0, 512] = 1.0
      expected_ragged_table_gains[0, 520] = 1.0
      expected_ragged_table_gains[0, 528] = 1.0
      expected_ragged_table_gains[0, 536] = 1.0
      expected_ragged_table_gains[0, 768] = 1.0
      expected_ragged_table_gains[0, 776] = 1.0
      expected_ragged_table_gains[0, 784] = 1.0
      expected_ragged_table_gains[0, 792] = 1.0

      expected_ragged_table_gains[1, 0] = 1.0
      expected_ragged_table_gains[1, 256] = 1.0
      expected_ragged_table_gains[1, 264] = 1.0
      expected_ragged_table_gains[1, 272] = 1.0
      expected_ragged_table_gains[1, 280] = 1.0
      expected_ragged_table_gains[1, 512] = 1.0
      expected_ragged_table_gains[1, 520] = 1.0
      expected_ragged_table_gains[1, 528] = 1.0
      expected_ragged_table_gains[1, 536] = 1.0
      expected_ragged_table_gains[1, 768] = 1.0
      expected_ragged_table_gains[1, 776] = 1.0
      expected_ragged_table_gains[1, 784] = 1.0
      expected_ragged_table_gains[1, 792] = 1.0

      expected_singleton_table_gains = np.full(
          (2, 1024),
          np.nan,
          dtype=np.float32,
      )
      expected_singleton_table_gains[0, 0] = 1.0
      expected_singleton_table_gains[0, 8] = 1.0
      expected_singleton_table_gains[0, 256] = 1.0
      expected_singleton_table_gains[0, 264] = 1.0
      expected_singleton_table_gains[0, 512] = 1.0
      expected_singleton_table_gains[0, 520] = 1.0
      expected_singleton_table_gains[0, 768] = 1.0
      expected_singleton_table_gains[0, 776] = 1.0

      expected_singleton_table_gains[1, 0] = 1.0
      expected_singleton_table_gains[1, 8] = 1.0
      expected_singleton_table_gains[1, 256] = 1.0
      expected_singleton_table_gains[1, 264] = 1.0
      expected_singleton_table_gains[1, 512] = 1.0
      expected_singleton_table_gains[1, 520] = 1.0
      expected_singleton_table_gains[1, 768] = 1.0
      expected_singleton_table_gains[1, 776] = 1.0

      assert_equal_coo_buffer(
          row_pointers[self.singleton_input_table_spec.name],
          gains[self.singleton_input_table_spec.name],
          expected_singleton_table_gains,
      )
      assert_equal_coo_buffer(
          row_pointers[self.ragged_input_table_spec.name],
          gains[self.ragged_input_table_spec.name],
          expected_ragged_table_gains,
      )
      assert_equal_coo_buffer(
          row_pointers_flattened[self.singleton_input_table_spec.name],
          gains_flattened[self.singleton_input_table_spec.name],
          np.ravel(expected_singleton_table_gains),
      )
      assert_equal_coo_buffer(
          row_pointers_flattened[self.ragged_input_table_spec.name],
          gains_flattened[self.ragged_input_table_spec.name],
          np.ravel(expected_ragged_table_gains),
      )

  def _compute_gains(self, weights, combiner: str):
    gains = []
    for w in weights:
      if combiner == "mean":
        w = w / np.sum(w)
      elif combiner == "sqrtn":
        w = w / np.sqrt(np.sum(np.square(w)))

      gains.append(w)

    if weights.ndim == 1:
      gains = np.array(gains, dtype=np.ndarray)
    else:
      gains = np.array(gains, dtype=np.float32)

    return gains

  @parameterized.product(combiner=["mean", "sqrtn"], ragged=[True, False])
  def test_combiner(
      self,
      combiner: str,
      ragged: bool,
  ):
    table_spec = embedding_spec.TableSpec(
        vocabulary_size=32,
        embedding_dim=8,
        initializer=lambda: np.zeros((32, 8), dtype=np.float32),
        optimizer=embedding_spec.SGDOptimizerSpec(
            learning_rate=0.001,
        ),
        combiner=combiner,
        name="table",
        max_ids_per_partition=32,
        max_unique_ids_per_partition=32,
    )
    feature_spec = embedding_spec.FeatureSpec(
        table_spec=table_spec,
        input_shape=[4],  # Ragged or dense input.
        output_shape=[
            4,
            table_spec.embedding_dim,
        ],
        name="feature",
    )
    embedding.prepare_feature_specs_for_training(
        feature_spec,
        global_device_count=1,
        num_sc_per_device=4,
    )

    # Generate random samples.
    batch_size = feature_spec.input_shape[0]
    max_ids_per_row = table_spec.max_ids_per_partition // batch_size
    vocab_size = table_spec.vocabulary_size
    rng = np.random.default_rng(12345)
    input_features = []
    input_weights = []
    for _ in range(batch_size):
      n = max_ids_per_row
      if ragged:
        n = rng.integers(low=0, high=max_ids_per_row, size=1)

      input_features.append(
          rng.integers(low=0, high=vocab_size, size=n).astype(np.int32)
      )
      input_weights.append(
          rng.uniform(low=-1.0, high=1.0, size=n).astype(np.float32)
      )

    if ragged:
      input_features = np.array(input_features, dtype=np.ndarray)
      input_weights = np.array(input_weights, dtype=np.ndarray)
    else:
      input_features = np.array(input_features, dtype=np.int32)
      input_weights = np.array(input_weights, dtype=np.float32)

    batch_number = 42
    local_device_count = 1
    global_device_count = 1
    num_sc_per_device = 4
    row_pointers, embedding_ids, sample_ids, gains, *_ = (
        pybind_input_preprocessing.preprocess_sparse_dense_matmul_input(
            [input_features],
            [input_weights],
            [feature_spec],
            local_device_count=local_device_count,
            global_device_count=global_device_count,
            num_sc_per_device=num_sc_per_device,
            sc_simd_width=8,
            hbm_word_size_in_4b=8,
            sharding_strategy=ShardingStrategy.MOD,
            has_leading_dimension=False,
            allow_id_dropping=False,
            batch_number=batch_number,
        )
    )

    # Compute expected by re-adjusting the weights using a "sum" combiner.
    table_spec_for_expectation = dataclasses.replace(table_spec, combiner="sum")
    feature_spec_for_expectation = dataclasses.replace(
        feature_spec, table_spec=table_spec_for_expectation
    )
    embedding.prepare_feature_specs_for_training(
        feature_spec_for_expectation,
        global_device_count=1,
        num_sc_per_device=4,
    )
    input_weights = self._compute_gains(input_weights, combiner)
    batch_number = 42
    (
        expected_row_pointers,
        expected_embedding_ids,
        expected_sample_ids,
        expected_gains,
        *_,
    ) = pybind_input_preprocessing.preprocess_sparse_dense_matmul_input(
        [input_features],
        [input_weights],
        [feature_spec_for_expectation],
        local_device_count=1,
        global_device_count=1,
        num_sc_per_device=4,
        sc_simd_width=8,
        hbm_word_size_in_4b=8,
        sharding_strategy=ShardingStrategy.MOD,
        has_leading_dimension=False,
        allow_id_dropping=False,
        batch_number=batch_number,
    )

    np.testing.assert_array_equal(
        row_pointers["table"], expected_row_pointers["table"]
    )
    assert_equal_coo_buffer = functools.partial(
        test_utils.assert_equal_coo_buffer,
        local_device_count,
        num_sc_per_device,
        row_pointers["table"],
    )
    assert_equal_coo_buffer(
        embedding_ids["table"], expected_embedding_ids["table"]
    )
    assert_equal_coo_buffer(sample_ids["table"], expected_sample_ids["table"])
    assert_equal_coo_buffer(gains["table"], expected_gains["table"])

  @parameterized.product(combiner=["mean", "sqrtn", "sum"])
  def test_unity_weights_same_as_none(self, combiner):
    table_spec = dataclasses.replace(self.table_spec, combiner=combiner)
    feature_spec = dataclasses.replace(self.feature_spec, table_spec=table_spec)
    embedding.prepare_feature_specs_for_training(
        feature_spec,
        global_device_count=1,
        num_sc_per_device=4,
    )
    batch_number = 42
    local_device_count = 1
    num_sc_per_device = 4

    # With explicit unity weights
    row_pointers_w, embedding_ids_w, sample_ids_w, gains_w, *_ = (
        pybind_input_preprocessing.preprocess_sparse_dense_matmul_input(
            features=[self.input_features],
            feature_weights=[self.input_weights],
            feature_specs=[feature_spec],
            local_device_count=local_device_count,
            global_device_count=1,
            num_sc_per_device=num_sc_per_device,
            sc_simd_width=8,
            hbm_word_size_in_4b=8,
            batch_number=batch_number,
        )
    )

    # With feature_weights=None
    row_pointers_n, embedding_ids_n, sample_ids_n, gains_n, *_ = (
        pybind_input_preprocessing.preprocess_sparse_dense_matmul_input(
            features=[self.input_features],
            feature_weights=None,
            feature_specs=[feature_spec],
            local_device_count=local_device_count,
            global_device_count=1,
            num_sc_per_device=num_sc_per_device,
            sc_simd_width=8,
            hbm_word_size_in_4b=8,
            batch_number=batch_number,
        )
    )

    np.testing.assert_equal(row_pointers_w, row_pointers_n)
    stack_name = table_spec.name
    assert_equal_coo_buffer = functools.partial(
        test_utils.assert_equal_coo_buffer,
        local_device_count,
        num_sc_per_device,
        row_pointers_w[stack_name],
    )
    assert_equal_coo_buffer(
        embedding_ids_w[stack_name], embedding_ids_n[stack_name]
    )
    assert_equal_coo_buffer(sample_ids_w[stack_name], sample_ids_n[stack_name])
    assert_equal_coo_buffer(gains_w[stack_name], gains_n[stack_name])

  def test_local_device_count_less_than_or_equal_to_zero_raises_error(self):
    batch_number = 42

    with self.assertRaisesRegex(
        ValueError,
        "local_device_count must be greater than 0",
    ):
      pybind_input_preprocessing.preprocess_sparse_dense_matmul_input(
          [self.singleton_input_features],
          [self.singleton_input_weights],
          [self.singleton_input_feature_spec],
          0,
          1,
          num_sc_per_device=4,
          sc_simd_width=8,
          hbm_word_size_in_4b=8,
          batch_number=batch_number,
      )

  def test_global_device_count_less_than_or_equal_to_zero_raises_error(self):
    batch_number = 42

    with self.assertRaisesRegex(
        ValueError,
        "global_device_count must be greater than 0",
    ):
      pybind_input_preprocessing.preprocess_sparse_dense_matmul_input(
          [self.singleton_input_features],
          [self.singleton_input_weights],
          [self.singleton_input_feature_spec],
          1,
          0,
          num_sc_per_device=4,
          sc_simd_width=8,
          hbm_word_size_in_4b=8,
          batch_number=batch_number,
      )

  def test_global_device_count_less_than_local_device_count_raises_error(self):
    batch_number = 42

    with self.assertRaisesRegex(
        ValueError,
        "global_device_count must be greater than or equal to"
        " local_device_count",
    ):
      pybind_input_preprocessing.preprocess_sparse_dense_matmul_input(
          [self.singleton_input_features],
          [self.singleton_input_weights],
          [self.singleton_input_feature_spec],
          2,
          1,
          num_sc_per_device=4,
          sc_simd_width=8,
          hbm_word_size_in_4b=8,
          batch_number=batch_number,
      )

  def test_invalid_sharding_strategy_raises_error(self):
    batch_number = 42

    with self.assertRaises((ValueError, TypeError)):
      pybind_input_preprocessing.preprocess_sparse_dense_matmul_input(
          [self.singleton_input_features],
          [self.singleton_input_weights],
          [self.singleton_input_feature_spec],
          1,
          1,
          num_sc_per_device=4,
          sc_simd_width=8,
          hbm_word_size_in_4b=8,
          batch_number=batch_number,
          sharding_strategy=typing.cast(
              pybind_input_preprocessing.ShardingStrategy, 0
          ),
      )

  def test_empty_input_batches_raises_error(self):
    batch_number = 42

    with self.assertRaisesRegex(
        ValueError,
        "input_batches cannot be empty",
    ):
      pybind_input_preprocessing.preprocess_sparse_dense_matmul_input(
          [],
          [],
          [],
          1,
          1,
          num_sc_per_device=4,
          sc_simd_width=8,
          hbm_word_size_in_4b=8,
          batch_number=batch_number,
      )

  def test_num_sc_per_device_less_than_or_equal_to_zero_raises_error(self):
    batch_number = 42

    with self.assertRaisesRegex(
        ValueError,
        "num_sc_per_device must be greater than 0",
    ):
      pybind_input_preprocessing.preprocess_sparse_dense_matmul_input(
          [self.singleton_input_features],
          [self.singleton_input_weights],
          [self.singleton_input_feature_spec],
          1,
          1,
          num_sc_per_device=0,
          sc_simd_width=8,
          hbm_word_size_in_4b=8,
          batch_number=batch_number,
      )

  def test_total_num_scs_not_power_of_two_raises_error(self):
    batch_number = 42

    with self.assertRaisesRegex(
        ValueError,
        "must be a power of 2",
    ):
      pybind_input_preprocessing.preprocess_sparse_dense_matmul_input(
          [self.singleton_input_features],
          [self.singleton_input_weights],
          [self.singleton_input_feature_spec],
          1,
          1,
          num_sc_per_device=3,
          sc_simd_width=8,
          hbm_word_size_in_4b=8,
          batch_number=batch_number,
      )


class PybindBufferSizeTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("tpu_v5p", 4, 8, 32),
      ("tpu_v6e", 2, 8, 16),
      ("tpu7x", 2, 16, 32),
  )
  def test_compute_row_pointers_size(
      self, num_sc_per_device, sc_simd_width, expected_size
  ):
    size = pybind_input_preprocessing.compute_row_pointers_size_per_device(
        global_device_count=1,
        num_sc_per_device=num_sc_per_device,
        sc_simd_width=sc_simd_width,
        hbm_word_size_in_4b=8,
        minibatching_mode=pybind_input_preprocessing.MinibatchingMode.DISABLED,
    )
    self.assertEqual(size, expected_size)

  def test_compute_theoretical_max_coo_buffer_size(self):
    res = pybind_input_preprocessing.compute_theoretical_max_coo_buffer_size(
        max_ids_per_partition=12,
        global_device_count=1,
        num_sc_per_device=4,
        hbm_word_size_in_4b=8,
        minibatching_mode=pybind_input_preprocessing.MinibatchingMode.DISABLED,
    )
    self.assertEqual(res, 256)

  def test_compute_coo_buffer_size_per_device(self):
    table_spec = embedding_spec.TableSpec(
        vocabulary_size=32,
        embedding_dim=8,
        initializer=lambda: np.zeros((32, 8), dtype=np.float32),
        optimizer=embedding_spec.SGDOptimizerSpec(learning_rate=0.001),
        combiner="sum",
        name="test_table",
        max_ids_per_partition=12,
        max_unique_ids_per_partition=12,
        _setting_in_stack=embedding_spec.TableSettingInStack(
            stack_name="test_table",
            padded_vocab_size=32,
            padded_embedding_dim=8,
            row_offset_in_shard=0,
            shard_rotation=0,
        ),
        _stacked_table_spec=embedding_spec.StackedTableSpec(
            stack_name="test_table",
            stack_vocab_size=32,
            stack_embedding_dim=8,
            optimizer=embedding_spec.SGDOptimizerSpec(learning_rate=0.001),
            combiner="sum",
            total_sample_count=4,
            max_ids_per_partition=12,
            max_unique_ids_per_partition=12,
            suggested_coo_buffer_size_per_device=64,
        ),
    )
    feature_spec = embedding_spec.FeatureSpec(
        table_spec=table_spec,
        input_shape=[4, 4],
        output_shape=[4, table_spec.embedding_dim],
        name="test_feature",
        _id_transformation=embedding_spec.FeatureIdTransformation(
            row_offset=0,
            col_offset=0,
            col_shift=0,
        ),
    )

    res = pybind_input_preprocessing.compute_coo_buffer_size_per_device(
        [feature_spec],
        global_device_count=1,
        num_sc_per_device=4,
        hbm_word_size_in_4b=8,
        minibatching_mode=pybind_input_preprocessing.MinibatchingMode.DISABLED,
    )
    self.assertEqual(res["test_table"], 64)


class MinibatchingNodeTest(absltest.TestCase):

  def test_minibatching_node_creation(self):
    num_hosts = 8
    ports = [portpicker.pick_unused_port() for _ in range(num_hosts)]
    for host_id in range(num_hosts):
      minibatching_node = pybind_input_preprocessing.MinibatchingNode(
          host_id,
          num_hosts,
          [f"localhost:{port}" for i, port in enumerate(ports) if i != host_id],
          ports[host_id],
      )
      all_reduce_interface = minibatching_node.get_all_reduce_interface()
      self.assertIsNotNone(all_reduce_interface)


def _make_single_feature_spec(
    vocab_size: int,
    batch_size: int = 4,
    combiner: str = "sum",
    max_ids_per_partition: int = 16,
) -> embedding_spec.FeatureSpec:
  table_spec = embedding_spec.TableSpec(
      vocabulary_size=vocab_size,
      embedding_dim=8,
      initializer=lambda: np.zeros((1, 8), dtype=np.float32),
      optimizer=embedding_spec.SGDOptimizerSpec(learning_rate=0.001),
      combiner=combiner,
      name="large_table",
      max_ids_per_partition=max_ids_per_partition,
      max_unique_ids_per_partition=max_ids_per_partition,
      _setting_in_stack=embedding_spec.TableSettingInStack(
          stack_name="large_table",
          padded_vocab_size=vocab_size,
          padded_embedding_dim=8,
          row_offset_in_shard=0,
          shard_rotation=0,
      ),
      _stacked_table_spec=embedding_spec.StackedTableSpec(
          stack_name="large_table",
          stack_vocab_size=vocab_size,
          stack_embedding_dim=8,
          optimizer=embedding_spec.SGDOptimizerSpec(learning_rate=0.001),
          combiner=combiner,
          total_sample_count=batch_size,
          max_ids_per_partition=max_ids_per_partition,
          max_unique_ids_per_partition=max_ids_per_partition,
          suggested_coo_buffer_size_per_device=128,
      ),
  )
  return embedding_spec.FeatureSpec(
      table_spec=table_spec,
      input_shape=[batch_size, 2],
      output_shape=[batch_size, 8],
      name="large_feature",
      _id_transformation=embedding_spec.FeatureIdTransformation(
          row_offset=0,
          col_offset=0,
          col_shift=0,
      ),
  )


class PybindInt64LargeVocabTest(parameterized.TestCase):

  def test_dense_and_ragged_int64_on_5b_table(self):
    feature_spec = _make_single_feature_spec(vocab_size=5_000_000_000)

    dense_features = np.array(
        [
            [0, 4_999_999_999],
            [4_999_999_999, 1 << 32],
            [3_000_000_001, 3_000_000_001],
            [2, 6],
        ],
        dtype=np.int64,
    )
    dense_weights = np.array(
        [[1.0, 2.5], [1.5, 1.0], [3.0, 4.0], [1.0, 1.0]],
        dtype=np.float32,
    )
    row_pointers, embedding_ids, sample_ids, gains, *_ = (
        pybind_input_preprocessing.preprocess_sparse_dense_matmul_input(
            [dense_features],
            [dense_weights],
            [feature_spec],
            local_device_count=1,
            global_device_count=1,
            num_sc_per_device=4,
            sc_simd_width=8,
            hbm_word_size_in_4b=8,
            sharding_strategy=ShardingStrategy.MOD,
            has_leading_dimension=False,
            allow_id_dropping=False,
            batch_number=1,
        )
    )
    self.assertEqual(embedding_ids["large_table"].dtype, np.int32)
    # SC 0 (offset 0): 0 -> part 0 emb 0 (gain 1.0); 4,999,999,999 -> part 3
    # emb 1,249,999,999 (gain 2.5).
    self.assertEqual(row_pointers["large_table"][0], 1)
    self.assertEqual(row_pointers["large_table"][3], 9)
    self.assertEqual(embedding_ids["large_table"][0], 0)
    self.assertEqual(embedding_ids["large_table"][8], 1_249_999_999)
    self.assertAlmostEqual(gains["large_table"][8], 2.5)
    # SC 1 (offset 32): (1 << 32) -> part 0 emb (1 << 30) (gain 1.0);
    # 4,999,999,999 -> part 3 emb 1,249,999,999 (gain 1.5).
    self.assertEqual(embedding_ids["large_table"][32], 1 << 30)
    self.assertEqual(embedding_ids["large_table"][40], 1_249_999_999)
    self.assertAlmostEqual(gains["large_table"][40], 1.5)
    # SC 2 (offset 64): 3,000,000,001 (twice) -> part 1 emb 750,000,000
    # (gain 7.0).
    self.assertEqual(embedding_ids["large_table"][64], 750_000_000)
    self.assertEqual(sample_ids["large_table"][64], 0)
    self.assertAlmostEqual(gains["large_table"][64], 7.0)

    # Ragged int64 with a leading empty row.
    ragged_features = np.array(
        [
            np.array([], dtype=np.int64),
            np.array([4_999_999_999, 4_999_999_999], dtype=np.int64),
            np.array([1 << 32], dtype=np.int64),
            np.array([0], dtype=np.int64),
        ],
        dtype=object,
    )
    rp_r, eid_r, sid_r, g_r, *_ = (
        pybind_input_preprocessing.preprocess_sparse_dense_matmul_input(
            [ragged_features],
            None,
            [feature_spec],
            local_device_count=1,
            global_device_count=1,
            num_sc_per_device=4,
            sc_simd_width=8,
            hbm_word_size_in_4b=8,
            sharding_strategy=ShardingStrategy.MOD,
            has_leading_dimension=False,
            allow_id_dropping=False,
            batch_number=2,
        )
    )
    self.assertEqual(rp_r["large_table"][0], 0)
    # SC 1 (offset 32): 4,999,999,999 (twice) -> part 3 (first non-empty
    # partition in SC 1) emb 1,249,999,999, gain 2.0.
    self.assertEqual(rp_r["large_table"][11], 1)
    self.assertEqual(eid_r["large_table"][32], 1_249_999_999)
    self.assertEqual(sid_r["large_table"][32], 0)
    self.assertAlmostEqual(g_r["large_table"][32], 2.0)
    # SC 2 (offset 64): (1 << 32) -> part 0 emb (1 << 30).
    self.assertEqual(eid_r["large_table"][64], 1 << 30)

  def test_int64_inputs_on_small_table_match_int32(self):
    feature_spec = _make_single_feature_spec(vocab_size=64)
    features_i32 = np.array(
        [[5, 18], [18, 0], [0, 20], [31, 3]], dtype=np.int32
    )
    features_i64 = features_i32.astype(np.int64)

    rp_32, eid_32, sid_32, g_32, *_ = (
        pybind_input_preprocessing.preprocess_sparse_dense_matmul_input(
            [features_i32],
            None,
            [feature_spec],
            local_device_count=1,
            global_device_count=1,
            num_sc_per_device=4,
            sc_simd_width=8,
            hbm_word_size_in_4b=8,
            sharding_strategy=ShardingStrategy.MOD,
            has_leading_dimension=False,
            allow_id_dropping=False,
        )
    )
    rp_64, eid_64, sid_64, g_64, *_ = (
        pybind_input_preprocessing.preprocess_sparse_dense_matmul_input(
            [features_i64],
            None,
            [feature_spec],
            local_device_count=1,
            global_device_count=1,
            num_sc_per_device=4,
            sc_simd_width=8,
            hbm_word_size_in_4b=8,
            sharding_strategy=ShardingStrategy.MOD,
            has_leading_dimension=False,
            allow_id_dropping=False,
        )
    )
    np.testing.assert_array_equal(rp_64["large_table"], rp_32["large_table"])
    test_utils.assert_equal_coo_buffer(
        1, 4, rp_32["large_table"], eid_64["large_table"], eid_32["large_table"]
    )
    test_utils.assert_equal_coo_buffer(
        1, 4, rp_32["large_table"], sid_64["large_table"], sid_32["large_table"]
    )
    test_utils.assert_equal_coo_buffer(
        1, 4, rp_32["large_table"], g_64["large_table"], g_32["large_table"]
    )

  @parameterized.parameters(4 * (1 << 31), 9_000_000_000)
  def test_per_sc_vocab_exceeding_int32_raises_value_error(self, vocab_size):
    # On 4 SCs, 4 * 2**31 gives rows_per_sc == 2**31 (max_col_id == INT32_MAX),
    # which collides with PADDING_VALUE (2**31 - 1) and must be rejected.
    feature_spec = _make_single_feature_spec(vocab_size=vocab_size)
    features = np.zeros((4, 2), dtype=np.int64)
    with self.assertRaisesRegex(
        ValueError, "Per-SparseCore shard vocabulary size"
    ):
      pybind_input_preprocessing.preprocess_sparse_dense_matmul_input(
          [features],
          None,
          [feature_spec],
          local_device_count=1,
          global_device_count=1,
          num_sc_per_device=4,
          sc_simd_width=8,
          hbm_word_size_in_4b=8,
          sharding_strategy=ShardingStrategy.MOD,
      )


def _with_layout(array: np.ndarray, layout: str) -> np.ndarray:
  """Returns an array equal to `array` that is stored with the given layout."""
  match layout:
    case "fortran_order":
      return np.asfortranarray(array)
    case "column_strided":
      padded = np.zeros((array.shape[0], 2 * array.shape[1]), array.dtype)
      padded[:, ::2] = array
      return padded[:, ::2]
    case "row_strided":
      padded = np.zeros((2 * array.shape[0], array.shape[1]), array.dtype)
      padded[::2] = array
      return padded[::2]
    case "column_prefix":
      padded = np.zeros((array.shape[0], array.shape[1] + 2), array.dtype)
      padded[:, : array.shape[1]] = array
      return padded[:, : array.shape[1]]
    case "columns_reversed":
      return np.ascontiguousarray(array[:, ::-1])[:, ::-1]
    case _:
      raise ValueError(f"Unknown layout: {layout}")


class PybindDenseInputLayoutTest(parameterized.TestCase):
  _UNSUPPORTED_LAYOUTS = (
      "fortran_order",
      "column_strided",
      "columns_reversed",
  )
  _SUPPORTED_LAYOUTS = (
      "row_strided",
      "column_prefix",
  )

  def _preprocess(
      self, features: np.ndarray, weights: np.ndarray | None
  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    row_pointers, embedding_ids, sample_ids, gains, *_ = (
        pybind_input_preprocessing.preprocess_sparse_dense_matmul_input(
            [features],
            None if weights is None else [weights],
            [_make_single_feature_spec(vocab_size=64)],
            local_device_count=1,
            global_device_count=1,
            num_sc_per_device=4,
            sc_simd_width=8,
            hbm_word_size_in_4b=8,
            sharding_strategy=ShardingStrategy.MOD,
            has_leading_dimension=False,
            allow_id_dropping=False,
        )
    )
    return (
        row_pointers["large_table"],
        embedding_ids["large_table"],
        sample_ids["large_table"],
        gains["large_table"],
    )

  def _assert_same_output(
      self,
      actual: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
      expected: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
  ) -> None:
    row_pointers, embedding_ids, sample_ids, gains = actual
    expected_row_pointers, expected_ids, expected_sample_ids, expected_gains = (
        expected
    )
    np.testing.assert_array_equal(row_pointers, expected_row_pointers)
    test_utils.assert_equal_coo_buffer(
        1, 4, expected_row_pointers, embedding_ids, expected_ids
    )
    test_utils.assert_equal_coo_buffer(
        1, 4, expected_row_pointers, sample_ids, expected_sample_ids
    )
    test_utils.assert_equal_coo_buffer(
        1, 4, expected_row_pointers, gains, expected_gains
    )

  @parameterized.product(
      layout=_UNSUPPORTED_LAYOUTS,
      dtype=(np.int16, np.int32, np.int64),
  )
  def test_non_contiguous_feature_rows_raise_value_error(
      self, layout: str, dtype: type[np.integer]
  ):
    features = np.array([[5, 18], [23, 40], [9, 20], [31, 3]], dtype=dtype)

    with self.assertRaisesRegex(ValueError, "contiguous rows"):
      self._preprocess(_with_layout(features, layout), None)

  @parameterized.product(
      layout=_UNSUPPORTED_LAYOUTS,
      dtype=(np.float32, np.float64),
  )
  def test_non_contiguous_weight_rows_raise_value_error(
      self, layout: str, dtype: type[np.floating]
  ):
    features = np.array([[5, 18], [23, 40], [9, 20], [31, 3]], dtype=np.int32)
    weights = np.array(
        [[1.0, 2.5], [1.5, 3.5], [3.0, 4.0], [0.5, 2.0]], dtype=dtype
    )

    with self.assertRaisesRegex(ValueError, "contiguous rows"):
      self._preprocess(features, _with_layout(weights, layout))

  @parameterized.product(
      layout=_SUPPORTED_LAYOUTS,
      dtype=(np.int16, np.int32, np.int64),
  )
  def test_contiguous_row_feature_slice_matches_c_order(
      self, layout: str, dtype: type[np.integer]
  ):
    features = np.array([[5, 18], [23, 40], [9, 20], [31, 3]], dtype=dtype)

    expected = self._preprocess(features, None)
    actual = self._preprocess(_with_layout(features, layout), None)

    self._assert_same_output(actual, expected)

  @parameterized.product(
      layout=_SUPPORTED_LAYOUTS,
      dtype=(np.float32, np.float64),
  )
  def test_contiguous_row_weight_slice_matches_c_order(
      self, layout: str, dtype: type[np.floating]
  ):
    features = np.array([[5, 18], [23, 40], [9, 20], [31, 3]], dtype=np.int32)
    weights = np.array(
        [[1.0, 2.5], [1.5, 3.5], [3.0, 4.0], [0.5, 2.0]], dtype=dtype
    )

    expected = self._preprocess(features, weights)
    actual = self._preprocess(features, _with_layout(weights, layout))

    self._assert_same_output(actual, expected)

  def test_single_column_strided_input_is_accepted(self):
    features = np.array([[5], [23], [9], [31]], dtype=np.int32)
    weights = np.array([[1.0], [1.5], [3.0], [0.5]], dtype=np.float32)

    expected = self._preprocess(features, weights)
    actual = self._preprocess(
        _with_layout(features, "column_strided"),
        _with_layout(weights, "column_strided"),
    )

    self._assert_same_output(actual, expected)


class PybindFreeThreadingTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("int32_no_weights", np.int32, False),
      ("int32_with_weights", np.int32, True),
      ("int64_no_weights", np.int64, False),
      ("int64_with_weights", np.int64, True),
      ("int16_cast_with_weights", np.int16, True),
  )
  def test_concurrent_dense_preprocessing(
      self, dtype: np.dtype, with_weights: bool
  ):
    feature_spec = _make_single_feature_spec(vocab_size=64, batch_size=8)
    features = np.array(
        [
            [0, 5],
            [18, 20],
            [3, 31],
            [7, 11],
            [2, 14],
            [9, 27],
            [1, 15],
            [6, 22],
        ],
        dtype=dtype,
    )
    weights = [np.full((8, 2), 1.5, dtype=np.float32)] if with_weights else None

    def _run_once(batch_number: int):
      return pybind_input_preprocessing.preprocess_sparse_dense_matmul_input(
          [features],
          weights,
          [feature_spec],
          local_device_count=1,
          global_device_count=1,
          num_sc_per_device=4,
          sc_simd_width=8,
          hbm_word_size_in_4b=8,
          sharding_strategy=ShardingStrategy.MOD,
          has_leading_dimension=False,
          allow_id_dropping=False,
          batch_number=batch_number,
      )

    ref_rp, ref_eid, ref_sid, ref_gains, *_ = _run_once(0)

    num_threads = 4
    iters_per_thread = 4
    barrier = threading.Barrier(num_threads)

    def _worker(thread_id: int):
      barrier.wait()
      outputs = []
      for step in range(iters_per_thread):
        outputs.append(_run_once(thread_id * iters_per_thread + step + 1))
      return outputs

    with futures.ThreadPoolExecutor(max_workers=num_threads) as pool:
      all_results = list(pool.map(_worker, range(num_threads)))

    for thread_outputs in all_results:
      for rp, eid, sid, gains, *_ in thread_outputs:
        np.testing.assert_array_equal(rp["large_table"], ref_rp["large_table"])
        test_utils.assert_equal_coo_buffer(
            1,
            4,
            ref_rp["large_table"],
            eid["large_table"],
            ref_eid["large_table"],
        )
        test_utils.assert_equal_coo_buffer(
            1,
            4,
            ref_rp["large_table"],
            sid["large_table"],
            ref_sid["large_table"],
        )
        test_utils.assert_equal_coo_buffer(
            1,
            4,
            ref_rp["large_table"],
            gains["large_table"],
            ref_gains["large_table"],
        )

  @parameterized.named_parameters(
      ("int32_no_weights", np.int32, False),
      ("int32_with_weights", np.int32, True),
      ("int64_no_weights", np.int64, False),
      ("int64_with_weights", np.int64, True),
  )
  def test_concurrent_ragged_preprocessing(
      self, dtype: np.dtype, with_weights: bool
  ):
    feature_spec = _make_single_feature_spec(vocab_size=64, batch_size=4)
    features = np.array(
        [
            np.array([1, 5, 9], dtype=dtype),
            np.array([], dtype=dtype),
            np.array([12, 24], dtype=dtype),
            np.array([31], dtype=dtype),
        ],
        dtype=object,
    )
    if with_weights:
      weights = [
          np.array(
              [
                  np.array([1.0, 2.0, 0.5], dtype=np.float32),
                  np.array([], dtype=np.float32),
                  np.array([1.5, 1.5], dtype=np.float32),
                  np.array([3.0], dtype=np.float32),
              ],
              dtype=object,
          )
      ]
    else:
      weights = None

    def _run_once(batch_number: int):
      return pybind_input_preprocessing.preprocess_sparse_dense_matmul_input(
          [features],
          weights,
          [feature_spec],
          local_device_count=1,
          global_device_count=1,
          num_sc_per_device=4,
          sc_simd_width=8,
          hbm_word_size_in_4b=8,
          sharding_strategy=ShardingStrategy.MOD,
          has_leading_dimension=False,
          allow_id_dropping=False,
          batch_number=batch_number,
      )

    ref_rp, ref_eid, ref_sid, ref_gains, *_ = _run_once(0)

    num_threads = 4
    iters_per_thread = 4
    barrier = threading.Barrier(num_threads)

    def _worker(thread_id: int):
      barrier.wait()
      outputs = []
      for step in range(iters_per_thread):
        outputs.append(_run_once(thread_id * iters_per_thread + step + 1))
      return outputs

    with futures.ThreadPoolExecutor(max_workers=num_threads) as pool:
      all_results = list(pool.map(_worker, range(num_threads)))

    for thread_outputs in all_results:
      for rp, eid, sid, gains, *_ in thread_outputs:
        np.testing.assert_array_equal(rp["large_table"], ref_rp["large_table"])
        test_utils.assert_equal_coo_buffer(
            1,
            4,
            ref_rp["large_table"],
            eid["large_table"],
            ref_eid["large_table"],
        )
        test_utils.assert_equal_coo_buffer(
            1,
            4,
            ref_rp["large_table"],
            sid["large_table"],
            ref_sid["large_table"],
        )
        test_utils.assert_equal_coo_buffer(
            1,
            4,
            ref_rp["large_table"],
            gains["large_table"],
            ref_gains["large_table"],
        )

  @parameterized.named_parameters(
      ("int32", np.int32),
      ("int64", np.int64),
  )
  def test_concurrent_sparse_coo_preprocessing(self, dtype: np.dtype):
    feature_spec = _make_single_feature_spec(vocab_size=64, batch_size=4)
    indices = np.array(
        [[0, 0], [0, 1], [1, 0], [2, 0], [2, 1], [3, 0]], dtype=np.int64
    )
    values = np.array([5, 18, 20, 0, 31, 3], dtype=dtype)
    dense_shape = np.array([4, 64], dtype=np.int64)

    def _run_once(batch_number: int):
      return pybind_input_preprocessing.preprocess_sparse_dense_matmul_sparse_coo_input(
          [indices],
          [values],
          [dense_shape],
          [feature_spec],
          local_device_count=1,
          global_device_count=1,
          num_sc_per_device=4,
          sc_simd_width=8,
          hbm_word_size_in_4b=8,
          sharding_strategy=ShardingStrategy.MOD,
          has_leading_dimension=False,
          allow_id_dropping=False,
          batch_number=batch_number,
      )

    ref_rp, ref_eid, ref_sid, ref_gains, *_ = _run_once(0)

    num_threads = 4
    iters_per_thread = 4
    barrier = threading.Barrier(num_threads)

    def _worker(thread_id: int):
      barrier.wait()
      outputs = []
      for step in range(iters_per_thread):
        outputs.append(_run_once(thread_id * iters_per_thread + step + 1))
      return outputs

    with futures.ThreadPoolExecutor(max_workers=num_threads) as pool:
      all_results = list(pool.map(_worker, range(num_threads)))

    for thread_outputs in all_results:
      for rp, eid, sid, gains, *_ in thread_outputs:
        np.testing.assert_array_equal(rp["large_table"], ref_rp["large_table"])
        test_utils.assert_equal_coo_buffer(
            1,
            4,
            ref_rp["large_table"],
            eid["large_table"],
            ref_eid["large_table"],
        )
        test_utils.assert_equal_coo_buffer(
            1,
            4,
            ref_rp["large_table"],
            sid["large_table"],
            ref_sid["large_table"],
        )
        test_utils.assert_equal_coo_buffer(
            1,
            4,
            ref_rp["large_table"],
            gains["large_table"],
            ref_gains["large_table"],
        )

  def test_concurrent_buffer_size_helpers(self):
    feature_spec = _make_single_feature_spec(vocab_size=64, batch_size=4)
    num_threads = 4
    barrier = threading.Barrier(num_threads)

    def _worker(_: int) -> tuple[int, int, int]:
      barrier.wait()
      rp_size = pybind_input_preprocessing.compute_row_pointers_size_per_device(
          global_device_count=1,
          num_sc_per_device=4,
          sc_simd_width=8,
          hbm_word_size_in_4b=8,
          minibatching_mode=(
              pybind_input_preprocessing.MinibatchingMode.DISABLED
          ),
      )
      max_coo = (
          pybind_input_preprocessing.compute_theoretical_max_coo_buffer_size(
              max_ids_per_partition=12,
              global_device_count=1,
              num_sc_per_device=4,
              hbm_word_size_in_4b=8,
              minibatching_mode=(
                  pybind_input_preprocessing.MinibatchingMode.DISABLED
              ),
          )
      )
      coo_sizes = pybind_input_preprocessing.compute_coo_buffer_size_per_device(
          [feature_spec],
          global_device_count=1,
          num_sc_per_device=4,
          hbm_word_size_in_4b=8,
          minibatching_mode=(
              pybind_input_preprocessing.MinibatchingMode.DISABLED
          ),
      )
      return rp_size, max_coo, coo_sizes["large_table"]

    with futures.ThreadPoolExecutor(max_workers=num_threads) as pool:
      results = list(pool.map(_worker, range(num_threads)))

    for rp_size, max_coo, coo_size in results:
      self.assertEqual(rp_size, 32)
      self.assertEqual(max_coo, 256)
      self.assertEqual(coo_size, 128)

  @parameterized.named_parameters(
      ("host_minibatching", pybind_input_preprocessing.MinibatchingMode.HOST),
      (
          "device_minibatching",
          pybind_input_preprocessing.MinibatchingMode.DEVICE,
      ),
  )
  def test_concurrent_minibatching_node_and_modes(
      self,
      minibatching_mode: pybind_input_preprocessing.MinibatchingMode,
  ) -> None:
    # Use a low max_ids_per_partition so HOST mode exercises both sort passes,
    # minibatching split synchronization through AllReduceInterface, and bucket
    # merging, while DEVICE mode exercises per-SC aligned limits.
    feature_spec = _make_single_feature_spec(
        vocab_size=64, batch_size=8, max_ids_per_partition=2
    )
    features = np.array(
        [
            [0, 4, 8, 12],
            [1, 5, 9, 13],
            [2, 6, 10, 14],
            [3, 7, 11, 15],
            [16, 20, 24, 28],
            [17, 21, 25, 29],
            [18, 22, 26, 30],
            [19, 23, 27, 31],
        ],
        dtype=np.int32,
    )
    node = pybind_input_preprocessing.MinibatchingNode(
        0, 1, [], portpicker.pick_unused_port()
    )

    def _run_once(
        batch_number: int,
        all_reduce_interface: (
            pybind_input_preprocessing.AllReduceInterface | None
        ),
    ) -> "pybind_input_preprocessing.PreprocessOutput":
      return pybind_input_preprocessing.preprocess_sparse_dense_matmul_input(
          [features],
          None,
          [feature_spec],
          local_device_count=1,
          global_device_count=1,
          num_sc_per_device=4,
          sc_simd_width=8,
          hbm_word_size_in_4b=8,
          sharding_strategy=ShardingStrategy.MOD,
          has_leading_dimension=False,
          allow_id_dropping=True,
          batch_number=batch_number,
          minibatching_mode=minibatching_mode,
          all_reduce_interface=all_reduce_interface,
      )

    use_all_reduce = (
        minibatching_mode == pybind_input_preprocessing.MinibatchingMode.HOST
    )
    ref_rp, ref_eid, ref_sid, ref_gains, ref_num_mb, ref_stats = _run_once(
        0, node.get_all_reduce_interface() if use_all_reduce else None
    )
    if use_all_reduce:
      self.assertGreater(ref_num_mb, 1)

    num_threads = 4
    iters_per_thread = 4
    barrier = threading.Barrier(num_threads)

    def _worker(
        thread_id: int,
    ) -> list["pybind_input_preprocessing.PreprocessOutput"]:
      barrier.wait()
      outputs = []
      for step in range(iters_per_thread):
        iface = node.get_all_reduce_interface() if use_all_reduce else None
        outputs.append(
            _run_once(thread_id * iters_per_thread + step + 1, iface)
        )
      return outputs

    with futures.ThreadPoolExecutor(max_workers=num_threads) as pool:
      all_results = list(pool.map(_worker, range(num_threads)))

    row_pointers_size_per_bucket = 8
    active_rp_len = row_pointers_size_per_bucket * ref_num_mb * 4
    ref_active_rp = ref_rp["large_table"][:active_rp_len]
    active_coo_len = int(ref_active_rp[-1])

    for thread_outputs in all_results:
      for rp, eid, sid, gains, num_mb, stats in thread_outputs:
        self.assertEqual(num_mb, ref_num_mb)
        np.testing.assert_array_equal(
            rp["large_table"][:active_rp_len], ref_active_rp
        )
        np.testing.assert_array_equal(
            eid["large_table"][:active_coo_len],
            ref_eid["large_table"][:active_coo_len],
        )
        np.testing.assert_array_equal(
            sid["large_table"][:active_coo_len],
            ref_sid["large_table"][:active_coo_len],
        )
        np.testing.assert_array_equal(
            gains["large_table"][:active_coo_len],
            ref_gains["large_table"][:active_coo_len],
        )
        np.testing.assert_array_equal(
            stats.max_ids_per_partition["large_table"],
            ref_stats.max_ids_per_partition["large_table"],
        )
        np.testing.assert_array_equal(
            stats.max_unique_ids_per_partition["large_table"],
            ref_stats.max_unique_ids_per_partition["large_table"],
        )
        np.testing.assert_array_equal(
            stats.required_buffer_sizes["large_table"],
            ref_stats.required_buffer_sizes["large_table"],
        )
        self.assertEqual(
            stats.dropped_id_count["large_table"],
            ref_stats.dropped_id_count["large_table"],
        )

  def test_concurrent_stats_access(self) -> None:
    feature_spec = _make_single_feature_spec(vocab_size=64, batch_size=8)
    features = np.arange(16, dtype=np.int32).reshape(8, 2)
    *_, shared_stats = (
        pybind_input_preprocessing.preprocess_sparse_dense_matmul_input(
            [features],
            None,
            [feature_spec],
            local_device_count=1,
            global_device_count=1,
            num_sc_per_device=4,
            sc_simd_width=8,
            hbm_word_size_in_4b=8,
            sharding_strategy=ShardingStrategy.MOD,
            has_leading_dimension=False,
            allow_id_dropping=False,
            batch_number=0,
        )
    )
    expected_max_ids = shared_stats.max_ids_per_partition["large_table"].copy()
    expected_max_unique = shared_stats.max_unique_ids_per_partition[
        "large_table"
    ].copy()
    expected_buf_sizes = shared_stats.required_buffer_sizes[
        "large_table"
    ].copy()
    expected_dropped = shared_stats.dropped_id_count["large_table"]

    num_threads = 4
    iters_per_thread = 8
    barrier = threading.Barrier(num_threads)

    def _worker(_: int) -> None:
      barrier.wait()
      for _ in range(iters_per_thread):
        np.testing.assert_array_equal(
            shared_stats.max_ids_per_partition["large_table"],
            expected_max_ids,
        )
        np.testing.assert_array_equal(
            shared_stats.max_unique_ids_per_partition["large_table"],
            expected_max_unique,
        )
        np.testing.assert_array_equal(
            shared_stats.required_buffer_sizes["large_table"],
            expected_buf_sizes,
        )
        self.assertEqual(
            shared_stats.dropped_id_count["large_table"], expected_dropped
        )

    with futures.ThreadPoolExecutor(max_workers=num_threads) as pool:
      list(pool.map(_worker, range(num_threads)))


if __name__ == "__main__":
  absltest.main()
