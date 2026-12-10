// Copyright 2024 The JAX SC Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
#include "jax_tpu_embedding/sparsecore/lib/core/input_preprocessing.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "fuzztest/fuzztest.h"
#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/log/check.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/synchronization/blocking_counter.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "Eigen/Core"  // from @eigen_archive
#include "jax_tpu_embedding/sparsecore/lib/core/abstract_input_batch.h"
#include "jax_tpu_embedding/sparsecore/lib/core/all_reduce_interface.h"
#include "jax_tpu_embedding/sparsecore/lib/core/coo_format.h"
#include "jax_tpu_embedding/sparsecore/lib/core/grpc/minibatching_node.h"
#include "jax_tpu_embedding/sparsecore/lib/core/input_preprocessing_util.h"
#include "jax_tpu_embedding/sparsecore/lib/core/minibatching_test_utils.h"
#include "jax_tpu_embedding/sparsecore/lib/core/ragged_tensor_input_batch.h"
#include "xla/tsl/concurrency/async_value_ref.h"  // from @xla
#include "tsl/platform/env.h"  // from @tsl
#include "tsl/platform/statusor.h"  // from @tsl  // IWYU pragma: keep
#include "tsl/platform/threadpool.h"  // from @tsl
#include "xla/util.h"  // from @xla

namespace jax_sc_embedding {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::jax_sc_embedding::testing_utils::SetUpMinibatchingNodes;
using ::testing::_;
using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::Eq;
using ::testing::Gt;
using ::testing::HasSubstr;
using ::testing::SizeIs;

using InputBatch =
    ::jax_sc_embedding::RaggedTensorInputBatchWithOwnedData<int64_t, int32_t>;

std::unique_ptr<AbstractInputBatch> CreateInputBatchFromSamples(
    absl::Span<const std::vector<int64_t>> samples) {
  std::vector<int64_t> values;
  std::vector<int32_t> row_splits;
  row_splits.push_back(0);
  for (const auto& sample_ids : samples) {
    for (const auto& id : sample_ids) {
      values.push_back(id);
    }
    row_splits.push_back(values.size());
  }
  return std::make_unique<InputBatch>(std::move(values), std::move(row_splits));
}

class TableStackingTest : public ::testing::Test {
 protected:
  InputBatch input_a_{{5, 18,  //
                       18, 0,  //
                       0, 20,  //
                       18, 0,  //
                       18, 0,  //
                       0, 20,  //
                       5, 18,  //
                       18, 0},
                      {0, 2, 4, 6, 8, 10, 12, 14, 16}};
  InputBatch input_b_{{2,   //
                       10,  //
                       1,   //
                       9,   //
                       3,   //
                       7,   //
                       4,   //
                       8},
                      {0, 1, 2, 3, 4, 5, 6, 7, 8}};
  InputBatch input_c_{{1,                    //
                       2, 2,                 //
                       3, 3, 3,              //
                       4, 4, 4, 4,           //
                       5, 5, 5, 5, 5,        //
                       6, 6, 6, 6, 6, 6,     //
                       7, 7, 7, 7, 7, 7, 7,  //
                       8, 8, 8, 8, 8, 8, 8, 8},
                      {0, 1, 3, 6, 10, 15, 21, 28, 36}};
  InputBatch input_d_{
      {9,  9,  9,  9,  9,  9,  9,  9,  9,                           //
       10, 10, 10, 10, 10, 10, 10, 10, 10, 10,                      //
       11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11,                  //
       12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12,              //
       13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13,          //
       14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,      //
       15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,  //
       16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16},
      {0, 9, 19, 30, 42, 55, 69, 84, 100}};

  std::vector<FeatureMetadataInStack> stacked_table_metadata_multi_{
      FeatureMetadataInStack(
          /*name=*/"feature_0",
          /*feature_index=*/0, /*max_ids_per_partition=*/16,
          /*max_unique_ids_per_partition=*/16, /*row_offset=*/0,
          /*col_offset=*/0, /*col_shift=*/0, /*batch_size=*/16),
      FeatureMetadataInStack(
          /*name=*/"feature_1",
          /*feature_index=*/1, /*max_ids_per_partition=*/16,
          /*max_unique_ids_per_partition=*/16, /*row_offset=*/16,
          /*col_offset=*/32, /*col_shift=*/0, /*batch_size=*/16)};

  std::vector<FeatureMetadataInStack> stacked_table_metadata_single_{
      FeatureMetadataInStack(
          /*name=*/"feature_0",
          /*feature_index=*/0, /*max_ids_per_partition=*/16,
          /*max_unique_ids_per_partition=*/16, /*row_offset=*/0,
          /*col_offset=*/0, /*col_shift=*/0, /*batch_size=*/8),
      FeatureMetadataInStack(
          /*name=*/"feature_1",
          /*feature_index=*/1, /*max_ids_per_partition=*/16,
          /*max_unique_ids_per_partition=*/16, /*row_offset=*/8,
          /*col_offset=*/32, /*col_shift=*/0, /*batch_size=*/8)};

  std::vector<std::unique_ptr<AbstractInputBatch>> input_batches_multi_,
      input_batches_single_;

  void SetUp() override {
    input_batches_multi_.push_back(std::make_unique<InputBatch>(input_a_));
    input_batches_multi_.push_back(std::make_unique<InputBatch>(input_b_));

    input_batches_single_.push_back(std::make_unique<InputBatch>(input_c_));
    input_batches_single_.push_back(std::make_unique<InputBatch>(input_d_));
  }
};

namespace testing_utils {

// Wrapper around an AllReduceInterface that causes a test failure if
// BlockingAllReduce is called with an odd sync_key for uint64_t values.
class AllReduceNoMinibatchingRequired : public AllReduceInterface {
 public:
  explicit AllReduceNoMinibatchingRequired(AllReduceInterface* wrapped)
      : wrapped_(wrapped) {}

  tsl::AsyncValueRef<bool> AsyncAllReduce(int sync_key,
                                          bool minibatching_required) override {
    return wrapped_->AsyncAllReduce(sync_key, minibatching_required);
  }

  tsl::AsyncValueRef<uint64_t> AsyncAllReduce(
      int sync_key, uint64_t minibatching_split) override {
    if (sync_key % 2 == 1) {  // Odd keys are for splits.
      ADD_FAILURE() << "SyncMinibatchingSplit should not be called when no "
                       "host requires minibatching. Called with split: "
                    << minibatching_split;
    }
    return wrapped_->AsyncAllReduce(sync_key, minibatching_split);
  }

 private:
  AllReduceInterface* wrapped_;
};

// Wrapper around an AllReduceInterface that records all sync_key values used in
// calls to BlockingAllReduce.
class AllReduceSyncKeyCollector : public AllReduceInterface {
 public:
  explicit AllReduceSyncKeyCollector(AllReduceInterface* wrapped)
      : wrapped_(wrapped) {}

  tsl::AsyncValueRef<bool> AsyncAllReduce(int sync_key,
                                          bool minibatching_required) override {
    {
      absl::MutexLock lock(mutex_);
      sync_keys_.push_back(sync_key);
    }
    return wrapped_->AsyncAllReduce(sync_key, minibatching_required);
  }

  tsl::AsyncValueRef<uint64_t> AsyncAllReduce(
      int sync_key, uint64_t minibatching_split) override {
    {
      absl::MutexLock lock(mutex_);
      sync_keys_.push_back(sync_key);
    }
    return wrapped_->AsyncAllReduce(sync_key, minibatching_split);
  }

  std::vector<int> GetSyncKeys() {
    absl::MutexLock lock(mutex_);
    return std::vector<int>(sync_keys_);
  }

 private:
  AllReduceInterface* wrapped_;
  absl::Mutex mutex_;
  std::vector<int> sync_keys_ ABSL_GUARDED_BY(mutex_);
};

}  // namespace testing_utils

TEST_F(TableStackingTest, MultiProcessStackingSplitThenStack) {
  PreprocessSparseDenseMatmulInputOptions options{
      .local_device_count = 1,
      .global_device_count = 2,
      .num_sc_per_device = 4,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
  };

  ExtractedCooTensors extracted_coo_tensors =
      internal::ExtractCooTensorsForAllFeaturesPerLocalDevice(
          stacked_table_metadata_multi_, absl::MakeSpan(input_batches_multi_),
          /*local_device_id=*/0, options);
  extracted_coo_tensors.BlockUntilReady();

  EXPECT_EQ(extracted_coo_tensors.batch_size_for_device, 16);
  ASSERT_THAT(extracted_coo_tensors.size(), Eq(24));
  // This results in a more even distribution (actually ideal) - 6,6,6,6

  std::vector<CooFormat> expected_coo_tensors;

  // SC 0 (4 rows, 6 ids)
  // Feature 0, slice 0
  expected_coo_tensors.push_back(CooFormat(0, 5, 1));
  expected_coo_tensors.push_back(CooFormat(0, 18, 1));
  expected_coo_tensors.push_back(CooFormat(1, 18, 1));
  expected_coo_tensors.push_back(CooFormat(1, 0, 1));

  // Feature 1, slice 0
  expected_coo_tensors.push_back(CooFormat(2, 34, 1));
  expected_coo_tensors.push_back(CooFormat(3, 42, 1));

  // SC 1 (4 rows, 6 ids)
  // Feature 0, slice 1
  expected_coo_tensors.push_back(CooFormat(4, 0, 1));
  expected_coo_tensors.push_back(CooFormat(4, 20, 1));
  expected_coo_tensors.push_back(CooFormat(5, 18, 1));
  expected_coo_tensors.push_back(CooFormat(5, 0, 1));

  // Feature 1, slice 1
  expected_coo_tensors.push_back(CooFormat(6, 33, 1));
  expected_coo_tensors.push_back(CooFormat(7, 41, 1));

  // SC 2 (4 rows, 6 ids)
  // Feature 0, slice 2
  expected_coo_tensors.push_back(CooFormat(8, 18, 1));
  expected_coo_tensors.push_back(CooFormat(8, 0, 1));
  expected_coo_tensors.push_back(CooFormat(9, 0, 1));
  expected_coo_tensors.push_back(CooFormat(9, 20, 1));

  // Feature 1, slice 2
  expected_coo_tensors.push_back(CooFormat(10, 35, 1));
  expected_coo_tensors.push_back(CooFormat(11, 39, 1));
  // SC 3 (4 rows, 6 ids)
  // Feature 0, slice 3
  expected_coo_tensors.push_back(CooFormat(12, 5, 1));
  expected_coo_tensors.push_back(CooFormat(12, 18, 1));
  expected_coo_tensors.push_back(CooFormat(13, 18, 1));
  expected_coo_tensors.push_back(CooFormat(13, 0, 1));

  // Feature 1, slice 3
  expected_coo_tensors.push_back(CooFormat(14, 36, 1));
  expected_coo_tensors.push_back(CooFormat(15, 40, 1));

  EXPECT_THAT(extracted_coo_tensors.ToCooVector(),
              ElementsAreArray(expected_coo_tensors));
}

TEST_F(TableStackingTest, SingleProcessSingleDeviceSplitThenStack) {
  PreprocessSparseDenseMatmulInputOptions options{
      .local_device_count = 1,
      .global_device_count = 1,
      .num_sc_per_device = 4,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
  };

  ExtractedCooTensors extracted_coo_tensors =
      internal::ExtractCooTensorsForAllFeaturesPerLocalDevice(
          stacked_table_metadata_single_, absl::MakeSpan(input_batches_single_),
          /*local_device_id=*/0, options);
  extracted_coo_tensors.BlockUntilReady();

  EXPECT_EQ(extracted_coo_tensors.batch_size_for_device, 16);
  ASSERT_THAT(extracted_coo_tensors.size(), Eq(16 * 17 / 2));

  std::vector<int> ids_per_sc(options.num_sc_per_device, 0);
  for (int sc_id = 0; sc_id < options.num_sc_per_device; ++sc_id) {
    ids_per_sc[sc_id] = extracted_coo_tensors.GetScSize(sc_id);
  }

  std::vector<int> expected_ids_per_sc = {1 + 2 + 9 + 10, 3 + 4 + 11 + 12,
                                          5 + 6 + 13 + 14, 7 + 8 + 15 + 16};

  EXPECT_EQ(ids_per_sc, expected_ids_per_sc);
}

TEST_F(TableStackingTest, MultiChipSplitThenStack) {
  PreprocessSparseDenseMatmulInputOptions options{
      .local_device_count = 2,
      .global_device_count = 2,
      .num_sc_per_device = 4,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
  };

  std::vector<int> expected_ids_per_sc[] = {{1 + 9, 2 + 10, 3 + 11, 4 + 12},
                                            {5 + 13, 6 + 14, 7 + 15, 8 + 16}};

  for (int local_device_id = 0; local_device_id < options.local_device_count;
       ++local_device_id) {
    ExtractedCooTensors extracted_coo_tensors =
        internal::ExtractCooTensorsForAllFeaturesPerLocalDevice(
            stacked_table_metadata_single_,
            absl::MakeSpan(input_batches_single_), local_device_id, options);
    EXPECT_EQ(extracted_coo_tensors.batch_size_for_device, 8);

    std::vector<int> ids_per_sc(options.num_sc_per_device, 0);
    for (int sc_id = 0; sc_id < options.num_sc_per_device; ++sc_id) {
      ids_per_sc[sc_id] = extracted_coo_tensors.GetScSize(sc_id);
    }

    EXPECT_EQ(ids_per_sc, expected_ids_per_sc[local_device_id])
        << "local_device_id: " << local_device_id;
  }
}

TEST_F(TableStackingTest, PreprocessInputWritesToProvidedOutputBuffers) {
  const int local_device_count = 1;
  const int global_device_count = 1;
  const int num_sc_per_device = 4;

  std::vector<std::unique_ptr<AbstractInputBatch>> input_batches;
  input_batches.push_back(std::make_unique<InputBatch>(input_a_));

  OutputCsrArrays output_csr_arrays;
  PreprocessSparseDenseMatmulInputOptions options{
      .local_device_count = local_device_count,
      .global_device_count = global_device_count,
      .num_sc_per_device = num_sc_per_device,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
  };

  const int row_pointers_size_per_device =
      options.GetRowPointersSizePerDevice();

  absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>>
      stacked_tables;

  stacked_tables[stacked_table_metadata_multi_[0].name].push_back(
      stacked_table_metadata_multi_[0]);

  StackedTableMap<MatrixXi> row_pointers_store;
  StackedTableMap<MatrixXi> embedding_ids_store;
  StackedTableMap<MatrixXi> sample_ids_store;
  StackedTableMap<MatrixXf> gains_store;

  for (const auto& [table_name, metadata_list] : stacked_tables) {
    int coo_buffer_size = ComputeCooBufferSizePerDevice(options, metadata_list);

    row_pointers_store[table_name] =
        MatrixXi(local_device_count, row_pointers_size_per_device);
    MatrixXi& row_pointers = row_pointers_store[table_name];
    output_csr_arrays.lhs_row_pointers.insert(
        {table_name,
         Eigen::Map<MatrixXi>(row_pointers.data(), row_pointers.rows(),
                              row_pointers.cols())});

    embedding_ids_store[table_name] =
        MatrixXi(local_device_count, coo_buffer_size);
    MatrixXi& embedding_ids = embedding_ids_store[table_name];
    output_csr_arrays.lhs_embedding_ids.insert(
        {table_name,
         Eigen::Map<MatrixXi>(embedding_ids.data(), embedding_ids.rows(),
                              embedding_ids.cols())});

    sample_ids_store[table_name] =
        MatrixXi(local_device_count, coo_buffer_size);
    MatrixXi& sample_ids = sample_ids_store[table_name];
    output_csr_arrays.lhs_sample_ids.insert(
        {table_name, Eigen::Map<MatrixXi>(sample_ids.data(), sample_ids.rows(),
                                          sample_ids.cols())});

    gains_store[table_name] = MatrixXf(local_device_count, coo_buffer_size);
    MatrixXf& gains = gains_store[table_name];
    output_csr_arrays.lhs_gains.insert(
        {table_name,
         Eigen::Map<MatrixXf>(gains.data(), gains.rows(), gains.cols())});
  }

  TF_ASSERT_OK_AND_ASSIGN(PreprocessSparseDenseMatmulOutput output,
                       PreprocessSparseDenseMatmulInput(
                           absl::MakeSpan(input_batches), stacked_tables,
                           options, &output_csr_arrays));

  for (const auto& [table_name, _] : stacked_tables) {
    // Verify that the returned output structure has empty matrices for this
    // table because we provided the buffers.
    EXPECT_EQ(output.lhs_row_pointers[table_name].size(), 0);
    EXPECT_EQ(output.lhs_embedding_ids[table_name].size(), 0);
    EXPECT_EQ(output.lhs_sample_ids[table_name].size(), 0);
    EXPECT_EQ(output.lhs_gains[table_name].size(), 0);
  }
}

TEST(InputPreprocessingUtilTest, MergeStats) {
  SparseDenseMatmulInputStats stats1;
  SparseDenseMatmulInputStats stats2;

  // Populate stats1
  stats1.max_ids_per_partition["table_0"].resize(4);
  stats1.max_ids_per_partition["table_0"] << 10, 20, 30, 40;
  stats1.max_ids_per_partition["table_1"].resize(4);
  stats1.max_ids_per_partition["table_1"] << 1, 2, 3, 4;
  stats1.max_unique_ids_per_partition["table_0"].resize(4);
  stats1.max_unique_ids_per_partition["table_0"] << 5, 6, 7, 8;
  stats1.max_unique_ids_per_partition["table_1"].resize(4);
  stats1.max_unique_ids_per_partition["table_1"] << 10, 11, 12, 13;
  stats1.required_buffer_sizes["table_0"].resize(4);
  stats1.required_buffer_sizes["table_0"] << 100, 101, 102, 103;
  stats1.required_buffer_sizes["table_1"].resize(4);
  stats1.required_buffer_sizes["table_1"] << 200, 201, 202, 203;

  // Populate stats2
  stats2.max_ids_per_partition["table_0"].resize(4);
  stats2.max_ids_per_partition["table_0"] << 12, 13, 14, 15;
  stats2.max_ids_per_partition["table_2"].resize(4);
  stats2.max_ids_per_partition["table_2"] << 30, 31, 32, 33;
  stats2.max_unique_ids_per_partition["table_0"].resize(4);
  stats2.max_unique_ids_per_partition["table_0"] << 6, 7, 8, 9;
  stats2.max_unique_ids_per_partition["table_2"].resize(4);
  stats2.max_unique_ids_per_partition["table_2"] << 12, 13, 14, 15;
  stats2.required_buffer_sizes["table_0"].resize(4);
  stats2.required_buffer_sizes["table_0"] << 120, 121, 122, 123;
  stats2.required_buffer_sizes["table_2"].resize(4);
  stats2.required_buffer_sizes["table_2"] << 300, 301, 302, 303;

  stats1.merge(stats2);

  // The merged stats should contain the element-wise maximum of the
  // corresponding stats.
  EXPECT_THAT(stats1.max_ids_per_partition["table_0"],
              ElementsAreArray({12, 20, 30, 40}));
  EXPECT_THAT(stats1.max_ids_per_partition["table_1"],
              ElementsAreArray({1, 2, 3, 4}));
  EXPECT_THAT(stats1.max_ids_per_partition["table_2"],
              ElementsAreArray({30, 31, 32, 33}));

  EXPECT_THAT(stats1.max_unique_ids_per_partition["table_0"],
              ElementsAreArray({6, 7, 8, 9}));
  EXPECT_THAT(stats1.max_unique_ids_per_partition["table_1"],
              ElementsAreArray({10, 11, 12, 13}));
  EXPECT_THAT(stats1.max_unique_ids_per_partition["table_2"],
              ElementsAreArray({12, 13, 14, 15}));

  EXPECT_THAT(stats1.required_buffer_sizes["table_0"],
              ElementsAreArray({120, 121, 122, 123}));
  EXPECT_THAT(stats1.required_buffer_sizes["table_1"],
              ElementsAreArray({200, 201, 202, 203}));
  EXPECT_THAT(stats1.required_buffer_sizes["table_2"],
              ElementsAreArray({300, 301, 302, 303}));
}

TEST_F(TableStackingTest, CooTensorsPerScCalculation) {
  PreprocessSparseDenseMatmulInputOptions options{
      .local_device_count = 1,
      .global_device_count = 1,
      .num_sc_per_device = 4,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
  };

  ExtractedCooTensors extracted_coo_tensors =
      internal::ExtractCooTensorsForAllFeaturesPerLocalDevice(
          stacked_table_metadata_single_, absl::MakeSpan(input_batches_single_),
          /*local_device_id=*/0, options);
  extracted_coo_tensors.BlockUntilReady();

  EXPECT_EQ(extracted_coo_tensors.batch_size_for_device, 16);
  ASSERT_THAT(extracted_coo_tensors.size(), Eq(16 * 17 / 2));

  std::vector<int> ids_per_sc(options.num_sc_per_device, 0);
  for (int sc_id = 0; sc_id < options.num_sc_per_device; ++sc_id) {
    ids_per_sc[sc_id] = extracted_coo_tensors.GetScSize(sc_id);
  }
  std::vector<int> expected_ids_per_sc = {1 + 2 + 9 + 10, 3 + 4 + 11 + 12,
                                          5 + 6 + 13 + 14, 7 + 8 + 15 + 16};
  EXPECT_EQ(ids_per_sc, expected_ids_per_sc);
}

class MinibatchingTest : public testing::TestWithParam<bool> {
 protected:
  bool IsMinibatchingEnabled() const { return GetParam(); }

  std::vector<int> GetBucketIds() {
    return IsMinibatchingEnabled() ? std::vector<int>{0, 1, 2}
                                   : std::vector<int>{0};
  }

  // Helper to generate keys in the expected order
  std::vector<uint64_t> GenerateGroupingKeys() {
    const int num_scs = 4;
    const int num_scs_bit = std::log2(num_scs);
    std::vector<uint64_t> keys;
    int index = 0;

    for (int bucket_id : GetBucketIds()) {
      for (int global_sc_id : {0, 1, 2}) {
        for (int local_embedding_id : {5, 13, 17}) {
          const int col_shift = global_sc_id;
          const int col_offset = local_embedding_id * num_scs;
          CooFormat coo_format(
              /*sample_id=*/0,
              /*embedding_id=*/local_embedding_id,  // Use local_embedding_id
              /*gain=*/1.0,
              /*col_shift=*/col_shift,
              /*col_offset=*/col_offset,
              /*num_scs_mod=*/3);

          const auto hash_fn = [=](int col_id) { return bucket_id; };

          keys.push_back(KeyLayout<int32_t>::Make(num_scs_bit)
                             .GetGroupingKey(coo_format.col_id, index,
                                             IsMinibatchingEnabled(), hash_fn));
          ++index;
        }
      }
    }
    return keys;
  }
};

TEST(CooFormatTest, BucketIdCalculationIsCorrect) {
  CooFormat coo_format(/*sample_id=*/1, /*embedding_id=*/70, /*gain=*/1.0,
                       /*col_shift=*/0, /*col_offset=*/0, /*num_scs_mod=*/3);
  EXPECT_EQ(coo_format.col_id, 70);
  EXPECT_EQ(coo_format.GetBucketId(),
            HighwayHash(70) % CooFormat::kMaxMinibatchingBuckets);

  CooFormat coo_format_2(/*sample_id=*/2, /*embedding_id=*/127, /*gain=*/0.5,
                         /*col_shift=*/1, /*col_offset=*/32, /*num_scs_mod=*/3);

  // 128%4 + 127//4*4 + 32 = 156
  EXPECT_EQ(coo_format_2.col_id, 156);
  EXPECT_EQ(coo_format_2.GetBucketId(),
            HighwayHash(156) % CooFormat::kMaxMinibatchingBuckets);
}

TEST(CooFormatTest, CooFormat64ComputesColIdAndBucketId) {
  const int64_t col_offset = 4'000'000'000LL;
  const int64_t emb_id = 999'999'999LL;
  // 4 SparseCores (num_scs_mod = 3, num_scs_bit = 2):
  // (emb_id + 1) % 4 = 0, (emb_id // 4) * 4 = 999'999'996 => col_id =
  // 4'999'999'996.
  CooFormatT<int64_t> coo(/*row_id=*/7, /*embedding_id=*/emb_id,
                          /*gain=*/0.25f, /*col_shift=*/1,
                          /*col_offset=*/col_offset, /*num_scs_mod=*/3);
  EXPECT_EQ(coo.row_id, 7);
  EXPECT_EQ(coo.col_id, 4'999'999'996LL);
  EXPECT_FLOAT_EQ(coo.gain, 0.25f);
  EXPECT_EQ(coo.GetBucketId(),
            HighwayHash<int64_t>(4'999'999'996LL) %
                CooFormatT<int64_t>::kMaxMinibatchingBuckets);
}

TEST(CooFormatTest, KeyLayout64EncodesAndDecodesUnbucketedKey) {
  const uint64_t col_id = 4'999'999'996ULL;
  const KeyLayout<int64_t> layout = KeyLayout<int64_t>::Make(
      /*num_scs_bit=*/2, /*max_local_emb_id=*/1'249'999'999LL);
  const uint64_t key = layout.GetGroupingKey(col_id, /*data=*/42,
                                             /*create_buckets=*/false);
  EXPECT_EQ(KeyLayout<int64_t>::GetBucketIdFromKey(key), 0);
  EXPECT_EQ(layout.GetColIdFromKey(key), col_id);
  EXPECT_EQ(layout.GetDataFromKey(key), 42);
}

TEST(CooFormatTest, KeyLayout64UpdatesBucketIdInPlace) {
  const uint64_t col_id = 4'999'999'996ULL;
  const KeyLayout<int64_t> layout = KeyLayout<int64_t>::Make(
      /*num_scs_bit=*/2, /*max_local_emb_id=*/1'249'999'999LL);
  const uint64_t unbucketed = layout.GetGroupingKey(
      col_id, /*data=*/42, /*create_buckets=*/false);
  const uint64_t rebucketed =
      KeyLayout<int64_t>::SetBucketIdInKey(unbucketed, 19);
  EXPECT_EQ(KeyLayout<int64_t>::GetBucketIdFromKey(rebucketed), 19);
  EXPECT_EQ(layout.GetColIdFromKey(rebucketed), col_id);
  EXPECT_EQ(layout.GetDataFromKey(rebucketed), 42);
}

TEST(CooFormatTest, KeyLayout64PreservesBucketScColAndDataSortOrder) {
  const KeyLayout<int64_t> layout = KeyLayout<int64_t>::Make(
      /*num_scs_bit=*/2, /*max_local_emb_id=*/1'249'999'999LL);
  // Ordering: bucket_id -> global_sc_id -> local_embedding_id -> data.
  std::vector<uint64_t> ordered_keys;
  uint64_t idx = 0;
  for (uint32_t bucket_id : {0u, 5u, 63u}) {
    const auto fixed_bucket_hash = [=](int64_t) { return bucket_id; };
    for (uint64_t sc_id = 0; sc_id < 4; ++sc_id) {
      for (uint64_t local_id : {0ULL, 100ULL, 1'249'999'999ULL}) {
        const uint64_t col_id = (local_id << 2) | sc_id;
        ordered_keys.push_back(layout.GetGroupingKey(
            col_id, idx++, /*create_buckets=*/true, fixed_bucket_hash));
      }
    }
  }
  for (size_t i = 0; i + 1 < ordered_keys.size(); ++i) {
    EXPECT_LT(ordered_keys[i], ordered_keys[i + 1]) << i;
  }
}

// NOTE: We do not want to test for exact key value, since we only care about
// the ordering.
TEST_P(MinibatchingTest, KeysAreSorted) {
  std::vector<uint64_t> keys = GenerateGroupingKeys();

  for (int i = 0; i + 1 < keys.size(); ++i) {
    EXPECT_LT(keys[i], keys[i + 1]) << i;
  }
}

TEST_P(MinibatchingTest, IndexFromKeyIsCorrect) {
  std::vector<uint64_t> keys = GenerateGroupingKeys();
  for (int i = 0; i < keys.size(); ++i) {
    EXPECT_EQ(KeyLayout<int32_t>::GetDataFromKey(keys[i]), i);
  }
}

INSTANTIATE_TEST_SUITE_P(
    MinibatchingTestGroup, MinibatchingTest, testing::Bool(),
    [](const testing::TestParamInfo<MinibatchingTest::ParamType>& info) {
      return info.param ? "MinibatchingEnabled" : "MinibatchingDisabled";
    });

class MinibatchingCountTest : public ::testing::Test {
 protected:
  std::vector<FeatureMetadataInStack> stacked_table_metadata_{
      FeatureMetadataInStack(
          /*name=*/"table_0",
          /*feature_index=*/0, /*max_ids_per_partition=*/16,
          /*max_unique_ids_per_partition=*/16, /*row_offset=*/0,
          /*col_offset=*/0, /*col_shift=*/0, /*batch_size=*/16),
      FeatureMetadataInStack(
          /*name=*/"table_1",
          /*feature_index=*/1, /*max_ids_per_partition=*/16,
          /*max_unique_ids_per_partition=*/16, /*row_offset=*/16,
          /*col_offset=*/32, /*col_shift=*/0, /*batch_size=*/16)};

  // Helper function to create input batches for testing.
  // It generates a sequence of ids based on `max_ids_per_partitions` and
  // `max_unique_ids_per_partitions` for each table.
  std::vector<std::unique_ptr<AbstractInputBatch>> CreateInputBatches(
      absl::Span<const int> max_ids_per_partitions,
      absl::Span<const int> max_unique_ids_per_partitions, int global_sc_count,
      int local_sc_count) {
    std::vector<std::unique_ptr<AbstractInputBatch>> input_batches;
    CHECK_EQ(max_ids_per_partitions.size(),
             max_unique_ids_per_partitions.size());
    CHECK_EQ(max_ids_per_partitions.size(), stacked_table_metadata_.size());
    for (int table_id = 0; table_id < max_ids_per_partitions.size();
         ++table_id) {
      const int batch_size = stacked_table_metadata_[table_id].batch_size;
      const int batch_size_per_sc = batch_size / local_sc_count;
      std::vector<int64_t> ids;
      std::vector<int32_t> row_offsets;
      row_offsets.push_back(0);
      int curr_row_offset = 0;
      for (int local_sc_id = 0; local_sc_id < local_sc_count; ++local_sc_id) {
        CHECK_GE(max_ids_per_partitions[table_id],
                 max_unique_ids_per_partitions[table_id]);
        // Example: max ids = 5, max unique ids = 3 => {0,0,0,1,2}
        // 0 is non-unique (0,0).
        for (int i = 0; i < max_ids_per_partitions[table_id] -
                                max_unique_ids_per_partitions[table_id];
             ++i) {
          ids.push_back(i *
                        global_sc_count);  // embedding id = i, global id = 0.
        }
        // others are unique (0,1,2).
        for (int j = 0; j < max_unique_ids_per_partitions[table_id]; ++j) {
          ids.push_back(j);
        }
      }
      const int ids_per_sc = ids.size() / local_sc_count;
      const int ids_per_row = ids_per_sc / batch_size_per_sc;
      CHECK_GT(ids_per_row, 0);
      for (int local_sc_id = 0; local_sc_id < local_sc_count; ++local_sc_id) {
        for (int row_id = 0; row_id < batch_size_per_sc - 1; ++row_id) {
          curr_row_offset += ids_per_row;
          row_offsets.push_back(curr_row_offset);
        }
        curr_row_offset = (local_sc_id + 1) * ids_per_sc;
        row_offsets.push_back(curr_row_offset);
      }
      CHECK_EQ(row_offsets.back(), ids.size());

      input_batches.push_back(
          std::make_unique<InputBatch>(std::move(ids), std::move(row_offsets)));
    }
    return input_batches;
  }

  static constexpr int kHosts = 2;

  // Helper to get a static thread pool shared across tests that simulates
  // a multi-host environment.
  static tsl::thread::ThreadPool* MultiHostPool() {
    static tsl::thread::ThreadPool* pool = new tsl::thread::ThreadPool(
        tsl::Env::Default(), "MultiHostPool", /*num_threads=*/kHosts);
    return pool;
  }
};

TEST_F(MinibatchingCountTest,
       SingleHostMinibatchCountIsCorrectWhenNotRequired) {
  // Arrange
  PreprocessSparseDenseMatmulInputOptions options{
      .local_device_count = 1,
      .global_device_count = 1,
      .num_sc_per_device = 4,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
      .minibatching_mode = MinibatchingMode::kHost};

  std::vector<std::unique_ptr<AbstractInputBatch>> input_batches =
      CreateInputBatches(/*max_ids_per_partitions=*/{4, 6},
                         /*max_unique_ids_per_partitions=*/{4, 6},
                         /*global_sc_count=*/4,
                         /*local_sc_count=*/4);

  absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>>
      stacked_tables({{"table_0", stacked_table_metadata_}});

  // Act
  TF_ASSERT_OK_AND_ASSIGN(
      PreprocessSparseDenseMatmulOutput output,
      PreprocessSparseDenseMatmulInput(absl::MakeSpan(input_batches),
                                       stacked_tables, options));

  // Assert
  EXPECT_EQ(output.num_minibatches, 1);
}

TEST_F(MinibatchingCountTest, SingleHostMinibatchCountIsCorrectWhenRequired) {
  // Arrange
  PreprocessSparseDenseMatmulInputOptions options{
      .local_device_count = 1,
      .global_device_count = 1,
      .num_sc_per_device = 4,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
      .minibatching_mode = MinibatchingMode::kHost};

  // Reduce max ids and max unique ids to trigger minibatching.
  // Also increase buffer size.
  stacked_table_metadata_[0].max_ids_per_partition = 5;
  stacked_table_metadata_[0].max_unique_ids_per_partition = 2;

  stacked_table_metadata_[1].max_ids_per_partition = 5;
  stacked_table_metadata_[1].max_unique_ids_per_partition = 6;

  auto input_batches =
      CreateInputBatches(/*max_ids_per_partitions=*/{10, 20},
                         /*max_unique_ids_per_partitions=*/{5, 10},
                         /*global_sc_count=*/4,
                         /*local_sc_count=*/4);

  absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>>
      stacked_tables({{"table_0", stacked_table_metadata_}});

  // Act
  TF_ASSERT_OK_AND_ASSIGN(
      PreprocessSparseDenseMatmulOutput output,
      PreprocessSparseDenseMatmulInput(absl::MakeSpan(input_batches),
                                       stacked_tables, options));

  // Assert
  EXPECT_GT(output.num_minibatches, 1);
}

TEST_F(MinibatchingCountTest, MultiHostMinibatchCountIsCorrectWhenNotRequired) {
  // Arrange
  absl::BlockingCounter counter(kHosts);

  absl::Mutex mutex;
  std::vector<int> minibatches_per_host(kHosts, -1);

  absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>>
      stacked_tables({{"table_0", stacked_table_metadata_}});

  auto nodes = SetUpMinibatchingNodes(kHosts);
  std::vector<testing_utils::AllReduceNoMinibatchingRequired> all_reducers;
  for (int i = 0; i < kHosts; ++i) {
    all_reducers.emplace_back(nodes[i]->GetAllReduceInterface());
  }

  auto input_batch_host0 =
      CreateInputBatches(/*max_ids_per_partitions=*/{4, 6},
                         /*max_unique_ids_per_partitions=*/{4, 6},
                         /*global_sc_count=*/8, /*local_sc_count=*/4);
  auto input_batch_host1 =
      CreateInputBatches(/*max_ids_per_partitions=*/{8, 12},
                         /*max_unique_ids_per_partitions=*/{8, 12},
                         /*global_sc_count=*/8, /*local_sc_count=*/4);
  std::vector<std::vector<std::unique_ptr<AbstractInputBatch>>*> input_batches =
      {&input_batch_host0, &input_batch_host1};

  // Act
  for (int host_id = 0; host_id < kHosts; ++host_id) {
    MultiHostPool()->Schedule([&, host_id]() {
      PreprocessSparseDenseMatmulInputOptions options{
          .local_device_count = 1,
          .global_device_count = 2,
          .num_sc_per_device = 4,
          .sc_simd_width = 8,
          .hbm_word_size_in_4b = 8,
          .minibatching_mode = MinibatchingMode::kHost,
          .batch_number = 100,
          .all_reduce_interface = &all_reducers[host_id]};
      TF_ASSERT_OK_AND_ASSIGN(PreprocessSparseDenseMatmulOutput output,
                           PreprocessSparseDenseMatmulInput(
                               absl::MakeSpan(*input_batches[host_id]),
                               stacked_tables, options));
      {
        absl::MutexLock lock(mutex);
        minibatches_per_host[host_id] = output.num_minibatches;
      }
      counter.DecrementCount();
    });
  }
  counter.Wait();

  // Assert
  EXPECT_THAT(minibatches_per_host, Each(Eq(1)));
}

TEST_F(MinibatchingCountTest, MultiHostMinibatchCountIsCorrectWhenRequired) {
  // Arrange
  absl::BlockingCounter counter(kHosts);

  absl::Mutex mutex;
  std::vector<int> minibatches_per_host(kHosts, -1);

  absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>>
      stacked_tables({{"table_0", stacked_table_metadata_}});

  auto input_batch_host0 =
      CreateInputBatches(/*max_ids_per_partitions=*/{80, 120},
                         /*max_unique_ids_per_partitions=*/{48, 50},
                         /*global_sc_count=*/8, /*local_sc_count=*/4);
  auto input_batch_host1 =
      CreateInputBatches(/*max_ids_per_partitions=*/{40, 200},
                         /*max_unique_ids_per_partitions=*/{30, 64},
                         /*global_sc_count=*/8, /*local_sc_count=*/4);
  std::vector<std::vector<std::unique_ptr<AbstractInputBatch>>*> input_batches =
      {&input_batch_host0, &input_batch_host1};

  auto nodes = SetUpMinibatchingNodes(kHosts);

  // Act
  for (int host_id = 0; host_id < kHosts; ++host_id) {
    MultiHostPool()->Schedule([&, host_id]() {
      PreprocessSparseDenseMatmulInputOptions options{
          .local_device_count = 1,
          .global_device_count = 2,
          .num_sc_per_device = 4,
          .sc_simd_width = 8,
          .hbm_word_size_in_4b = 8,
          .minibatching_mode = MinibatchingMode::kHost,
          .all_reduce_interface = nodes[host_id]->GetAllReduceInterface()};
      TF_ASSERT_OK_AND_ASSIGN(PreprocessSparseDenseMatmulOutput output,
                           PreprocessSparseDenseMatmulInput(
                               absl::MakeSpan(*input_batches[host_id]),
                               stacked_tables, options));
      {
        absl::MutexLock lock(mutex);
        minibatches_per_host[host_id] = output.num_minibatches;
      }
      counter.DecrementCount();
    });
  }
  counter.Wait();

  // Assert
  EXPECT_THAT(minibatches_per_host, Each(Gt(1)));
}

TEST_F(MinibatchingCountTest, MultiHostMinibatchCountIsCorrectWhenOneRequires) {
  // Arrange
  absl::BlockingCounter counter(kHosts);

  absl::Mutex mutex;
  std::vector<int> minibatches_per_host(kHosts, -1);

  absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>>
      stacked_tables({{"table_0", stacked_table_metadata_}});

  // Host 0: Requires minibatching
  auto input_batch_host0 =
      CreateInputBatches(/*max_ids_per_partitions=*/{80, 120},
                         /*max_unique_ids_per_partitions=*/{48, 50},
                         /*global_sc_count=*/8, /*local_sc_count=*/4);
  // Host 1: Does not require minibatching
  auto input_batch_host1 =
      CreateInputBatches(/*max_ids_per_partitions=*/{4, 6},
                         /*max_unique_ids_per_partitions=*/{4, 6},
                         /*global_sc_count=*/8, /*local_sc_count=*/4);
  std::vector<std::vector<std::unique_ptr<AbstractInputBatch>>*> input_batches =
      {&input_batch_host0, &input_batch_host1};

  auto nodes = SetUpMinibatchingNodes(kHosts);

  // Act
  for (int host_id = 0; host_id < kHosts; ++host_id) {
    MultiHostPool()->Schedule([&, host_id]() {
      PreprocessSparseDenseMatmulInputOptions options{
          .local_device_count = 1,
          .global_device_count = 2,
          .num_sc_per_device = 4,
          .sc_simd_width = 8,
          .hbm_word_size_in_4b = 8,
          .minibatching_mode = MinibatchingMode::kHost,
          .all_reduce_interface = nodes[host_id]->GetAllReduceInterface()};
      TF_ASSERT_OK_AND_ASSIGN(PreprocessSparseDenseMatmulOutput output,
                           PreprocessSparseDenseMatmulInput(
                               absl::MakeSpan(*input_batches[host_id]),
                               stacked_tables, options));
      {
        absl::MutexLock lock(mutex);
        minibatches_per_host[host_id] = output.num_minibatches;
      }
      counter.DecrementCount();
    });
  }
  counter.Wait();

  // Assert
  // Both hosts should agree on the number of minibatches, which should be > 1
  // because host 0 required it.
  EXPECT_THAT(minibatches_per_host, Each(Gt(1)));
  EXPECT_THAT(minibatches_per_host, Each(Eq(minibatches_per_host[0])));
}

TEST_F(MinibatchingCountTest, MinibatchSyncKeysAreDisjoint) {
  // Arrange
  absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>>
      stacked_tables({{"table_0", stacked_table_metadata_}});

  auto nodes = SetUpMinibatchingNodes(1);
  auto all_reduce = std::make_unique<testing_utils::AllReduceSyncKeyCollector>(
      nodes[0]->GetAllReduceInterface());
  const int kBatchCount = 10;

  // Act
  for (int batch_num = 0; batch_num < kBatchCount; ++batch_num) {
    PreprocessSparseDenseMatmulInputOptions options{
        .local_device_count = 1,
        .global_device_count = 1,
        .num_sc_per_device = 4,
        .sc_simd_width = 8,
        .hbm_word_size_in_4b = 8,
        .minibatching_mode = MinibatchingMode::kHost,
        .batch_number = batch_num,
        .all_reduce_interface = all_reduce.get()};
    auto input_batches =
        CreateInputBatches(/*max_ids_per_partitions=*/{80, 90},
                           /*max_unique_ids_per_partitions=*/{80, 90},
                           /*global_sc_count=*/4,
                           /*local_sc_count=*/4);
    ASSERT_THAT(PreprocessSparseDenseMatmulInput(absl::MakeSpan(input_batches),
                                                 stacked_tables, options),
                IsOk());
  }

  // Assert
  auto sync_keys = all_reduce->GetSyncKeys();
  auto sync_keys_set =
      absl::flat_hash_set<int>(sync_keys.begin(), sync_keys.end());
  EXPECT_THAT(sync_keys_set, SizeIs(kBatchCount * 2));
}

TEST_F(MinibatchingCountTest,
       DeviceMinibatchingIgnoresMaxIdsAndProducesOneMinibatch) {
  // Arrange: reduce per-partition max_ids and max_unique_ids below individual
  // partition counts while keeping the aligned per-SparseCore budget
  // (RoundUpTo(9, 8) * 4 = 64) above the observed aligned sum across
  // partitions (24 + 8 + 8 + 8 = 48 IDs, 16 + 8 + 8 + 8 = 40 unique IDs).
  // Host minibatching produces >1 minibatches and disabled mode with
  // allow_id_dropping=false dies, whereas device minibatching produces 1
  // minibatch with 0 dropped IDs.
  PreprocessSparseDenseMatmulInputOptions options{
      .local_device_count = 1,
      .global_device_count = 1,
      .num_sc_per_device = 4,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
      .allow_id_dropping = false,
      .minibatching_mode = MinibatchingMode::kDevice,
  };

  stacked_table_metadata_[0].max_ids_per_partition = 9;
  stacked_table_metadata_[0].max_unique_ids_per_partition = 9;
  stacked_table_metadata_[1].max_ids_per_partition = 9;
  stacked_table_metadata_[1].max_unique_ids_per_partition = 9;

  auto input_batches =
      CreateInputBatches(/*max_ids_per_partitions=*/{10, 20},
                         /*max_unique_ids_per_partitions=*/{5, 10},
                         /*global_sc_count=*/4,
                         /*local_sc_count=*/4);

  absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>>
      stacked_tables({{"table_0", stacked_table_metadata_}});

  // Act
  TF_ASSERT_OK_AND_ASSIGN(
      PreprocessSparseDenseMatmulOutput output,
      PreprocessSparseDenseMatmulInput(absl::MakeSpan(input_batches),
                                       stacked_tables, options));

  // Assert
  EXPECT_EQ(output.num_minibatches, 1);
  EXPECT_EQ(output.stats.dropped_id_count.at("table_0"), 0);
  EXPECT_GT(output.stats.max_ids_per_partition.at("table_0").maxCoeff(), 9);
  EXPECT_GT(output.stats.max_unique_ids_per_partition.at("table_0").maxCoeff(),
            9);
}

TEST_F(MinibatchingCountTest,
       DeviceMinibatchingDropsIdsWhenAlignedIdSumExceeded) {
  // 2 SparseCores (num_scs = 2), hbm_word_size_in_4b = 8.
  // max_ids_per_partition = 8 => max_aligned_ids_per_sc = 8 * 2 = 16.
  // SC 0 (sample 0..1): 9 IDs in partition 0 and 5 IDs in partition 1.
  //   Raw sum = 14 <= 16, but aligned sum = RoundUpTo(9, 8) + RoundUpTo(5, 8)
  //   = 16 + 8 = 24 > 16!
  //   Partition 0 keeps all 9 IDs (consuming all 16 aligned slots); partition 1
  //   drops all 5 IDs.
  // SC 1 (sample 2..3): 3 IDs in partition 0 and 2 IDs in partition 1
  //   (aligned sum = 8 + 8 = 16 <= 16, 0 dropped).
  PreprocessSparseDenseMatmulInputOptions options{
      .local_device_count = 1,
      .global_device_count = 1,
      .num_sc_per_device = 2,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
      .allow_id_dropping = true,
      .minibatching_mode = MinibatchingMode::kDevice,
  };

  std::vector<std::unique_ptr<AbstractInputBatch>> input_batches;
  input_batches.push_back(CreateInputBatchFromSamples({
      {0, 2, 4, 6, 8, 10, 12, 14, 16},  // SC 0, sample 0: 9 IDs on partition 0
      {1, 3, 5, 7, 9},                  // SC 0, sample 1: 5 IDs on partition 1
      {0, 2, 4},                        // SC 1, sample 0: 3 IDs on partition 0
      {1, 3},                           // SC 1, sample 1: 2 IDs on partition 1
  }));

  const std::vector<FeatureMetadataInStack> metadata = {FeatureMetadataInStack(
      /*name=*/"feature_0", /*feature_index=*/0,
      /*max_ids_per_partition=*/8,
      /*max_unique_ids_per_partition=*/16,
      /*row_offset=*/0, /*col_offset=*/0, /*col_shift=*/0, /*batch_size=*/4,
      /*suggested_coo_buffer_size_per_device=*/64)};
  absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>>
      stacked_tables({{"table_0", metadata}});

  // Pre-populate output buffers with sentinel values to ensure SC 1 packs
  // directly at SC 0's post-drop aligned end (16) rather than its pre-drop
  // required buffer size (24).
  MatrixXi row_pointers = MatrixXi::Constant(
      1, ComputeRowPointersSizePerDevice(options, metadata), 777);
  const int coo_size = ComputeCooBufferSizePerDevice(options, metadata);
  MatrixXi embedding_ids = MatrixXi::Constant(1, coo_size, 777);
  MatrixXi sample_ids = MatrixXi::Constant(1, coo_size, 777);
  MatrixXf gains = MatrixXf::Constant(1, coo_size, 777.0f);
  OutputCsrArrays output_csr_arrays;
  output_csr_arrays.lhs_row_pointers.insert(
      {"table_0",
       Eigen::Map<MatrixXi>(row_pointers.data(), 1, row_pointers.cols())});
  output_csr_arrays.lhs_embedding_ids.insert(
      {"table_0", Eigen::Map<MatrixXi>(embedding_ids.data(), 1, coo_size)});
  output_csr_arrays.lhs_sample_ids.insert(
      {"table_0", Eigen::Map<MatrixXi>(sample_ids.data(), 1, coo_size)});
  output_csr_arrays.lhs_gains.insert(
      {"table_0", Eigen::Map<MatrixXf>(gains.data(), 1, coo_size)});

  TF_ASSERT_OK_AND_ASSIGN(
      PreprocessSparseDenseMatmulOutput output,
      PreprocessSparseDenseMatmulInput(absl::MakeSpan(input_batches),
                                       stacked_tables, options,
                                       &output_csr_arrays));

  EXPECT_EQ(output.num_minibatches, 1);
  EXPECT_EQ(output.stats.dropped_id_count.at("table_0"), 5);
  // Pre-drop required buffer sizes are preserved for FDO reporting.
  EXPECT_THAT(
      absl::MakeConstSpan(output.stats.required_buffer_sizes.at("table_0")),
      ElementsAre(24, 16));

  // Active row_pointers (2 SCs * 8 per bucket = 16):
  // SC 0: P0=[0, 9), P1=[16, 16), padded=[16..16]
  // SC 1: P0=[16, 19), P1=[24, 26), padded=[32..32]
  EXPECT_THAT(absl::MakeConstSpan(row_pointers.data(), 16),
              ElementsAre(9, 16, 16, 16, 16, 16, 16, 16,  // SC 0
                          19, 26, 32, 32, 32, 32, 32, 32  // SC 1
                          ));
  EXPECT_THAT(absl::MakeConstSpan(embedding_ids.data(), 32),
              ElementsAre(0, 1, 2, 3, 4, 5, 6, 7,  // SC 0 P0 [0..8)
                          8, INT_MAX, INT_MAX, INT_MAX, INT_MAX, INT_MAX,
                          INT_MAX, INT_MAX,  // SC 0 P0 [8..16)
                          0, 1, 2, INT_MAX, INT_MAX, INT_MAX, INT_MAX,
                          INT_MAX,  // SC 1 P0 [16..24)
                          0, 1, INT_MAX, INT_MAX, INT_MAX, INT_MAX, INT_MAX,
                          INT_MAX  // SC 1 P1 [24..32)
                          ));
  for (int idx : {9, 10, 11, 12, 13, 14, 15, 19, 20, 21, 22, 23, 26, 27, 28, 29,
                  30, 31}) {
    EXPECT_EQ(sample_ids(0, idx), INT_MAX) << idx;
    EXPECT_TRUE(std::isnan(gains(0, idx))) << idx;
  }
}

TEST_F(MinibatchingCountTest,
       DeviceMinibatchingDropsIdsWhenAlignedUniqueIdSumExceeded) {
  // 2 SparseCores (num_scs = 2), hbm_word_size_in_4b = 8.
  // max_ids_per_partition = 32 (max_aligned_ids_per_sc = 64).
  // max_unique_ids_per_partition = 8 (max_aligned_unique_ids_per_sc = 16).
  // SC 0 (samples 0..2):
  //   Partition 0 has 17 unique col_ids {0, 2, ..., 32}:
  //   - col_ids 0..28 (15 unique IDs) appear once in sample 0.
  //   - 16th unique col_id (30) appears twice in sample 0 (gain=2) and once in
  //     samples 1 and 2 -> all kept (aligned unique IDs = 16).
  //   - 17th unique col_id (32) appears twice in sample 0 and once in sample 1
  //     -> all 3 input occurrences dropped!
  //   Partition 1 has col_id 1 in sample 2 -> dropped (16 + 1 > 16)!
  // SC 1 (samples 3..5): col_id 0 in sample 3, col_id 1 in sample 4 (kept).
  PreprocessSparseDenseMatmulInputOptions options{
      .local_device_count = 1,
      .global_device_count = 1,
      .num_sc_per_device = 2,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
      .allow_id_dropping = true,
      .minibatching_mode = MinibatchingMode::kDevice,
  };

  std::vector<int64_t> sc0_row0;
  for (int i = 0; i < 15; ++i) {
    sc0_row0.push_back(i * 2);
  }
  sc0_row0.insert(sc0_row0.end(), {30, 30, 32, 32});

  std::vector<std::unique_ptr<AbstractInputBatch>> input_batches;
  input_batches.push_back(CreateInputBatchFromSamples({
      sc0_row0,  // SC 0, local row 0
      {30, 32},  // SC 0, local row 1
      {30, 1},   // SC 0, local row 2
      {0},       // SC 1, local row 0
      {1},       // SC 1, local row 1
      {},        // SC 1, local row 2
  }));

  absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>>
      stacked_tables({{"table_0",
                       {FeatureMetadataInStack(
                           /*name=*/"feature_0", /*feature_index=*/0,
                           /*max_ids_per_partition=*/32,
                           /*max_unique_ids_per_partition=*/8,
                           /*row_offset=*/0, /*col_offset=*/0, /*col_shift=*/0,
                           /*batch_size=*/6,
                           /*suggested_coo_buffer_size_per_device=*/128)}}});

  TF_ASSERT_OK_AND_ASSIGN(
      PreprocessSparseDenseMatmulOutput output,
      PreprocessSparseDenseMatmulInput(absl::MakeSpan(input_batches),
                                       stacked_tables, options));

  EXPECT_EQ(output.num_minibatches, 1);
  // Dropped: 3 occurrences of col_id 32 + 1 occurrence of col_id 1 = 4.
  EXPECT_EQ(output.stats.dropped_id_count.at("table_0"), 4);

  const MatrixXi& row_pointers = output.lhs_row_pointers.at("table_0");
  const MatrixXi& embedding_ids = output.lhs_embedding_ids.at("table_0");
  const MatrixXi& sample_ids = output.lhs_sample_ids.at("table_0");
  const MatrixXf& gains = output.lhs_gains.at("table_0");

  // SC 0 P0 kept 15 + 3 = 18 COO entries ([0..18), aligned to 24), P1 empty
  // (whereas pre-drop required_buffer_size[0] is 24 + 8 = 32).
  // SC 1 P0 kept 1 entry ([24..25), aligned to 32), P1 kept 1 entry ([32..33)).
  EXPECT_THAT(absl::MakeConstSpan(row_pointers.data(), 16),
              ElementsAre(18, 24, 24, 24, 24, 24, 24, 24,  // SC 0
                          25, 33, 40, 40, 40, 40, 40, 40   // SC 1
                          ));
  // Verify the 3 retained entries for the 16th unique col_id (emb_id = 15).
  EXPECT_THAT(absl::MakeConstSpan(embedding_ids.data() + 15, 3),
              ElementsAre(15, 15, 15));
  EXPECT_THAT(absl::MakeConstSpan(sample_ids.data() + 15, 3),
              ElementsAre(0, 1, 2));
  EXPECT_FLOAT_EQ(gains(0, 15), 2.0f);
  EXPECT_FLOAT_EQ(gains(0, 16), 1.0f);
  EXPECT_FLOAT_EQ(gains(0, 17), 1.0f);
  // Verify SC 1 entries at indices 24 and 32.
  EXPECT_EQ(embedding_ids(0, 24), 0);
  EXPECT_EQ(sample_ids(0, 24), 0);
  EXPECT_EQ(embedding_ids(0, 32), 0);
  EXPECT_EQ(sample_ids(0, 32), 1);
}

TEST_F(MinibatchingCountTest,
       DeviceMinibatchingDiesWhenAllowIdDroppingFalseAndSumExceeded) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  PreprocessSparseDenseMatmulInputOptions options{
      .local_device_count = 1,
      .global_device_count = 1,
      .num_sc_per_device = 2,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
      .allow_id_dropping = false,
      .minibatching_mode = MinibatchingMode::kDevice,
  };

  // Case 1: Aligned ID sum (16 + 8 = 24) exceeds max_aligned_ids_per_sc (16).
  std::vector<std::unique_ptr<AbstractInputBatch>> id_overflow_batches;
  id_overflow_batches.push_back(CreateInputBatchFromSamples({
      {0, 2, 4, 6, 8, 10, 12, 14, 16},
      {1},
      {},
      {},
  }));
  absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>>
      id_overflow_tables(
          {{"table_0",
            {FeatureMetadataInStack("feature_0", 0,
                                    /*max_ids_per_partition=*/8,
                                    /*max_unique_ids_per_partition=*/16, 0, 0,
                                    0, 4, 64)}}});
  EXPECT_DEATH(
      PreprocessSparseDenseMatmulInput(absl::MakeSpan(id_overflow_batches),
                                       id_overflow_tables, options)
          .IgnoreError(),
      "Observed aligned ids per SparseCore: 24.*is greater than the max "
      "aligned ids per SparseCore: 16");

  // Case 2: Aligned unique-ID sum (24) exceeds max_aligned_unique_ids_per_sc
  // (16) while aligned ID sum (24) fits within max_aligned_ids_per_sc (32).
  absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>>
      unique_overflow_tables(
          {{"table_0",
            {FeatureMetadataInStack("feature_0", 0,
                                    /*max_ids_per_partition=*/16,
                                    /*max_unique_ids_per_partition=*/8, 0, 0, 0,
                                    4, 64)}}});
  EXPECT_DEATH(
      PreprocessSparseDenseMatmulInput(absl::MakeSpan(id_overflow_batches),
                                       unique_overflow_tables, options)
          .IgnoreError(),
      "Observed aligned unique ids per SparseCore: 24.*is greater than the max "
      "aligned unique ids per SparseCore: 16");
}

TEST_F(MinibatchingCountTest,
       DeviceMinibatchingDropsIdsWhenBufferSizeExceeded) {
  // Arrange: minibatching_mode=MinibatchingMode::kDevice,
  // allow_id_dropping=false, but set suggested_coo_buffer_size_per_device
  // smaller than the number of IDs. Buffer size exceeding should still cause ID
  // dropping and produce a well-formed CSR-wrapped COO!
  const int kNumScPerDevice = 4;
  const int kHbmWordSizeIn4b = 8;
  const int kAlignment = kHbmWordSizeIn4b * kNumScPerDevice;
  PreprocessSparseDenseMatmulInputOptions options{
      .local_device_count = 1,
      .global_device_count = 1,
      .num_sc_per_device = kNumScPerDevice,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = kHbmWordSizeIn4b,
      .allow_id_dropping = false,
      .minibatching_mode = MinibatchingMode::kDevice,
  };

  stacked_table_metadata_[0].max_ids_per_partition = 256;
  stacked_table_metadata_[0].max_unique_ids_per_partition = 256;
  // Restrict COO buffer size to minimum aligned size (32).
  stacked_table_metadata_[0].suggested_coo_buffer_size_per_device = kAlignment;
  stacked_table_metadata_[1].max_ids_per_partition = 256;
  stacked_table_metadata_[1].max_unique_ids_per_partition = 256;
  stacked_table_metadata_[1].suggested_coo_buffer_size_per_device = kAlignment;

  // Create inputs with 80 and 90 IDs per SC, exceeding the 32 buffer capacity.
  auto input_batches =
      CreateInputBatches(/*max_ids_per_partitions=*/{80, 90},
                         /*max_unique_ids_per_partitions=*/{80, 90},
                         /*global_sc_count=*/4,
                         /*local_sc_count=*/4);
  int64_t total_input_ids = 0;
  for (const auto& batch : input_batches) {
    total_input_ids += batch->id_count();
  }

  absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>>
      stacked_tables({{"table_0", stacked_table_metadata_}});

  // Act
  TF_ASSERT_OK_AND_ASSIGN(
      PreprocessSparseDenseMatmulOutput output,
      PreprocessSparseDenseMatmulInput(absl::MakeSpan(input_batches),
                                       stacked_tables, options));

  // Assert
  ASSERT_EQ(output.num_minibatches, 1);
  EXPECT_GT(output.stats.dropped_id_count.at("table_0"), 0);

  const MatrixXi& row_pointers = output.lhs_row_pointers.at("table_0");
  const MatrixXi& embedding_ids = output.lhs_embedding_ids.at("table_0");
  const MatrixXi& sample_ids = output.lhs_sample_ids.at("table_0");
  const MatrixXf& gains = output.lhs_gains.at("table_0");
  ASSERT_EQ(embedding_ids.cols(), kAlignment);

  const int active_row_pointers =
      GetActualRowPointersSizePerDevice(options, output.num_minibatches);
  int start_index = 0;
  int64_t total_present_ids = 0;
  for (int i = 0; i < active_row_pointers; ++i) {
    const int end_index = row_pointers(0, i);
    ASSERT_GE(end_index, start_index) << "row_pointer " << i;
    ASSERT_LE(end_index, embedding_ids.cols()) << "row_pointer " << i;
    for (int j = start_index; j < end_index; ++j) {
      EXPECT_GE(embedding_ids(0, j), 0);
      EXPECT_NE(embedding_ids(0, j), INT_MAX);
      EXPECT_GE(sample_ids(0, j), 0);
      EXPECT_LT(sample_ids(0, j), 8);
      EXPECT_FALSE(std::isnan(gains(0, j)));
      total_present_ids += static_cast<int64_t>(gains(0, j));
    }
    const int next_start = xla::RoundUpTo(end_index, kHbmWordSizeIn4b);
    ASSERT_LE(next_start, embedding_ids.cols());
    for (int j = end_index; j < next_start; ++j) {
      EXPECT_EQ(embedding_ids(0, j), INT_MAX);
      EXPECT_EQ(sample_ids(0, j), INT_MAX);
      EXPECT_TRUE(std::isnan(gains(0, j)));
    }
    start_index = next_start;
  }
  EXPECT_EQ(total_present_ids + output.stats.dropped_id_count.at("table_0"),
            total_input_ids);
}

TEST_F(MinibatchingCountTest, InvalidMinibatchingModeReturnsError) {
  PreprocessSparseDenseMatmulInputOptions options{
      .local_device_count = 1,
      .global_device_count = 1,
      .num_sc_per_device = 4,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
      .minibatching_mode = static_cast<MinibatchingMode>(99),
  };

  auto input_batches =
      CreateInputBatches(/*max_ids_per_partitions=*/{4, 6},
                         /*max_unique_ids_per_partitions=*/{4, 6},
                         /*global_sc_count=*/4,
                         /*local_sc_count=*/4);

  absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>>
      stacked_tables({{"table_0", stacked_table_metadata_}});

  EXPECT_THAT(PreprocessSparseDenseMatmulInput(absl::MakeSpan(input_batches),
                                               stacked_tables, options),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Invalid minibatching_mode: 99")));
}

TEST_F(MinibatchingCountTest,
       DeviceMinibatchingMultiHostDoesNotRequireAllReduce) {
  PreprocessSparseDenseMatmulInputOptions options{
      .local_device_count = 1,
      .global_device_count = 2,
      .num_sc_per_device = 4,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
      .minibatching_mode = MinibatchingMode::kDevice,
      .all_reduce_interface = nullptr,
  };

  auto input_batches =
      CreateInputBatches(/*max_ids_per_partitions=*/{4, 6},
                         /*max_unique_ids_per_partitions=*/{4, 6},
                         /*global_sc_count=*/8,
                         /*local_sc_count=*/4);

  absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>>
      stacked_tables({{"table_0", stacked_table_metadata_}});

  TF_ASSERT_OK_AND_ASSIGN(
      PreprocessSparseDenseMatmulOutput output,
      PreprocessSparseDenseMatmulInput(absl::MakeSpan(input_batches),
                                       stacked_tables, options));

  EXPECT_EQ(output.num_minibatches, 1);
}

void ValidateCooId(int embedding_id, int sample_id, int64_t total_padded_vocab,
                   int batch_size_per_sc) {
  EXPECT_GE(embedding_id, 0);
  EXPECT_LT(embedding_id, total_padded_vocab);
  EXPECT_GE(sample_id, 0);
  EXPECT_LT(sample_id, batch_size_per_sc);
}

// Validates a slice of COO buffer data described by a sequence of row
// pointers.
// `row_pointers_slice`: A slice of row pointers for this validation.
// `embedding_ids_slice`: Slice of embedding_ids corresponding to this
// partition.
// `sample_ids_slice`: Slice of sample_ids corresponding to this partition.
void ValidateMinibatchOrSparseCoreSlice(
    const Eigen::Ref<const RowVectorXi>& row_pointers_slice,
    const Eigen::Ref<const RowVectorXi>& embedding_ids_slice,
    const Eigen::Ref<const RowVectorXi>& sample_ids_slice,
    const Eigen::Ref<const RowVectorXf>& gains_slice,
    int64_t total_padded_vocab, int batch_size_per_sc,
    int max_ids_per_partition, int max_unique_ids_per_partition,
    int64_t& total_ids_in_slice, int hbm_word_size_in_4b,
    MinibatchingMode minibatching_mode = MinibatchingMode::kDisabled,
    int row_pointers_size_per_bucket = 0, int num_scs = 0) {
  const int64_t max_aligned_ids_per_sc =
      xla::RoundUpTo<int64_t>(max_ids_per_partition, hbm_word_size_in_4b) *
      num_scs;
  const int64_t max_aligned_unique_ids_per_sc =
      xla::RoundUpTo<int64_t>(max_unique_ids_per_partition,
                              hbm_word_size_in_4b) *
      num_scs;
  int64_t aligned_ids_in_sc = 0;
  int64_t aligned_unique_ids_in_sc = 0;

  int32_t start_index = 0;
  for (int i = 0; i < row_pointers_slice.size(); ++i) {
    int end_index = row_pointers_slice(i);
    ASSERT_GE(end_index, start_index);
    ASSERT_LE(end_index, embedding_ids_slice.size());
    int ids_count = 0;
    absl::flat_hash_set<int> unique_ids;
    absl::flat_hash_set<std::pair<int, int>> seen_ids;
    for (int j = start_index; j < end_index; ++j) {
      const int sample_id = sample_ids_slice(j);
      const int embedding_id = embedding_ids_slice(j);
      const float gain = gains_slice(j);
      ASSERT_NE(embedding_id, INT_MAX);
      ValidateCooId(embedding_id, sample_id, total_padded_vocab,
                    batch_size_per_sc);
      EXPECT_TRUE(seen_ids.insert({sample_id, embedding_id}).second)
          << "Duplicate (row_id, col_id) found: (" << sample_id << ", "
          << embedding_id << ")";
      ids_count++;
      // Since each ID has gain 1, with deduping, we can use this as proxy for
      // total ids.
      total_ids_in_slice += static_cast<int64_t>(gain);
      unique_ids.insert(embedding_id);
      if (minibatching_mode != MinibatchingMode::kDevice) {
        ASSERT_LE(ids_count, max_ids_per_partition);
        ASSERT_LE(unique_ids.size(), max_unique_ids_per_partition);
      }
    }
    const int32_t next_start_index =
        xla::RoundUpTo(end_index, hbm_word_size_in_4b);
    ASSERT_LE(next_start_index, embedding_ids_slice.size());
    for (int j = end_index; j < next_start_index; ++j) {
      EXPECT_EQ(embedding_ids_slice(j), INT_MAX);
      EXPECT_EQ(sample_ids_slice(j), INT_MAX);
      EXPECT_TRUE(std::isnan(gains_slice(j)));
    }
    if (minibatching_mode == MinibatchingMode::kDevice) {
      const int bucket_row = i % row_pointers_size_per_bucket;
      if (bucket_row >= num_scs) {
        EXPECT_EQ(ids_count, 0);
      }
      aligned_ids_in_sc +=
          xla::RoundUpTo<int64_t>(ids_count, hbm_word_size_in_4b);
      aligned_unique_ids_in_sc +=
          xla::RoundUpTo<int64_t>(unique_ids.size(), hbm_word_size_in_4b);
      if (bucket_row + 1 == row_pointers_size_per_bucket) {
        ASSERT_LE(aligned_ids_in_sc, max_aligned_ids_per_sc);
        ASSERT_LE(aligned_unique_ids_in_sc, max_aligned_unique_ids_per_sc);
        aligned_ids_in_sc = 0;
        aligned_unique_ids_in_sc = 0;
      }
    }
    start_index = next_start_index;
  }
}

void RunPreprocessingOutputIsValidTest(
    absl::Span<const std::vector<std::vector<int64_t>>> samples_per_table,
    absl::Span<const int> table_vocabs, int num_sc_per_device,
    int sc_simd_width, int global_device_count, int max_ids_per_partition,
    int max_unique_ids_per_partition, MinibatchingMode minibatching_mode) {
  // Max unique ids should be less than or equal to max ids.
  max_unique_ids_per_partition =
      std::min(max_unique_ids_per_partition, max_ids_per_partition);
  ASSERT_GT(samples_per_table.size(), 0);
  ASSERT_GT(samples_per_table[0].size(), 0);
  std::vector<std::unique_ptr<AbstractInputBatch>> input_batches;
  int64_t total_input_ids = 0;
  for (const auto& table_samples : samples_per_table) {
    for (const auto& sample : table_samples) {
      total_input_ids += sample.size();
    }
    input_batches.push_back(CreateInputBatchFromSamples(table_samples));
  }

  const int kGlobalDeviceCount = global_device_count;
  const int kBatchSize = input_batches[0]->size();
  const int kNumScs = num_sc_per_device * kGlobalDeviceCount;

  CHECK_EQ(samples_per_table.size(), table_vocabs.size());

  PreprocessSparseDenseMatmulInputOptions options{
      .local_device_count = 1,
      .global_device_count = kGlobalDeviceCount,
      .num_sc_per_device = num_sc_per_device,
      .sc_simd_width = sc_simd_width,
      .hbm_word_size_in_4b = 8,
      .allow_id_dropping = true,
      .minibatching_mode = minibatching_mode,
      .batch_number = 42};

  int64_t total_padded_vocab = 0;
  for (const int vocab : table_vocabs) {
    total_padded_vocab +=
        xla::RoundUpTo<int64_t>(vocab, options.sc_simd_width * kNumScs);
  }
  const int64_t table_shard_size = total_padded_vocab / kNumScs;

  std::vector<FeatureMetadataInStack> stacked_table_metadata;
  int64_t current_col_offset = 0;
  for (int i = 0; i < table_vocabs.size(); ++i) {
    stacked_table_metadata.push_back(FeatureMetadataInStack(
        /*name=*/absl::StrCat("table_", i),
        /*feature_index=*/i, max_ids_per_partition,
        max_unique_ids_per_partition,
        /*row_offset=*/i * kBatchSize * kGlobalDeviceCount,
        /*col_offset=*/current_col_offset,
        /*col_shift=*/i % 4, kBatchSize,
        /*suggested_coo_buffer_size_per_device=*/std::nullopt,
        RowCombiner::kSum, table_shard_size - 1));
    current_col_offset += xla::RoundUpTo<int64_t>(
        table_vocabs[i], options.sc_simd_width * kNumScs);
  }

  absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>>
      stacked_tables({{"stacked_table", stacked_table_metadata}});

  TF_ASSERT_OK_AND_ASSIGN(
      PreprocessSparseDenseMatmulOutput output,
      PreprocessSparseDenseMatmulInput(absl::MakeSpan(input_batches),
                                       stacked_tables, options));

  const MatrixXi& row_pointers = output.lhs_row_pointers.at("stacked_table");
  const MatrixXi& embedding_ids = output.lhs_embedding_ids.at("stacked_table");
  const MatrixXi& sample_ids = output.lhs_sample_ids.at("stacked_table");
  const MatrixXf& gains = output.lhs_gains.at("stacked_table");

  const int32_t num_minibatches = output.num_minibatches;

  const int batch_size_per_sc = xla::CeilOfRatio<int>(
      kBatchSize * table_vocabs.size(), num_sc_per_device);

  int64_t total_present_ids = 0;
  if (options.IsMinibatchingEnabled()) {
    const int row_pointers_size_per_bucket =
        options.GetRowPointersSizePerBucket();
    const int32_t row_pointers_size =
        num_minibatches * row_pointers_size_per_bucket * num_sc_per_device;
    ValidateMinibatchOrSparseCoreSlice(
        row_pointers.row(0).head(row_pointers_size), embedding_ids.row(0),
        sample_ids.row(0), gains.row(0), table_shard_size, batch_size_per_sc,
        max_ids_per_partition, max_unique_ids_per_partition, total_present_ids,
        options.hbm_word_size_in_4b, options.minibatching_mode,
        row_pointers_size_per_bucket, kNumScs);
  } else {
    const int coo_buffer_size_per_sc = embedding_ids.cols() / num_sc_per_device;
    const int row_pointers_size_per_bucket =
        row_pointers.cols() / num_sc_per_device;
    for (int sc_id = 0; sc_id < num_sc_per_device; ++sc_id) {
      const int row_pointers_offset = sc_id * row_pointers_size_per_bucket;
      const int coo_buffer_offset = sc_id * coo_buffer_size_per_sc;
      ValidateMinibatchOrSparseCoreSlice(
          row_pointers.row(0).segment(row_pointers_offset,
                                      row_pointers_size_per_bucket),
          embedding_ids.row(0).segment(coo_buffer_offset,
                                       coo_buffer_size_per_sc),
          sample_ids.row(0).segment(coo_buffer_offset, coo_buffer_size_per_sc),
          gains.row(0).segment(coo_buffer_offset, coo_buffer_size_per_sc),
          table_shard_size, batch_size_per_sc, max_ids_per_partition,
          max_unique_ids_per_partition, total_present_ids,
          options.hbm_word_size_in_4b);
    }
  }
  EXPECT_EQ(total_present_ids + output.stats.TotalDroppedIdCount(),
            total_input_ids)
      << "Dropped ID count: " << output.stats.TotalDroppedIdCount();
}

void PreprocessingOutputIsValidComplex(
    std::tuple<
        std::vector<std::vector<int64_t>>, std::vector<std::vector<int64_t>>,
        std::vector<std::vector<int64_t>>, std::vector<std::vector<int64_t>>,
        std::vector<std::vector<int64_t>>>
        samples_tuple,
    absl::Span<const int> table_vocabs, int num_sc_per_device,
    int sc_simd_width, int global_device_count, int max_ids_per_partition,
    int max_unique_ids_per_partition, MinibatchingMode minibatching_mode) {
  std::vector<std::vector<std::vector<int64_t>>> samples_vector;
  std::apply(
      [&](const auto&... table_samples) {
        (samples_vector.push_back(table_samples), ...);
      },
      samples_tuple);
  RunPreprocessingOutputIsValidTest(
      samples_vector, table_vocabs, num_sc_per_device, sc_simd_width,
      global_device_count, max_ids_per_partition, max_unique_ids_per_partition,
      minibatching_mode);
}

FUZZ_TEST(InputPreprocessingFuzzTest, PreprocessingOutputIsValidComplex)
    .WithDomains(
        // Domain for samples_tuple
        fuzztest::TupleOf(
            /*samples[0]=*/
            fuzztest::VectorOf(
                fuzztest::VectorOf(fuzztest::InRange<int64_t>(0, 399999999))
                    .WithMaxSize(1000))
                .WithSize(128),
            /*samples[1]=*/
            fuzztest::VectorOf(
                fuzztest::VectorOf(fuzztest::InRange<int64_t>(0, 399999999))
                    .WithMaxSize(1000))
                .WithSize(128),
            /*samples[2]=*/
            fuzztest::VectorOf(
                fuzztest::VectorOf(fuzztest::InRange<int64_t>(0, 399999999))
                    .WithMaxSize(1000))
                .WithSize(128),
            /*samples[3]=*/
            fuzztest::VectorOf(
                fuzztest::VectorOf(fuzztest::InRange<int64_t>(0, 399999999))
                    .WithMaxSize(1000))
                .WithSize(128),
            /*samples[4]=*/
            fuzztest::VectorOf(
                fuzztest::VectorOf(fuzztest::InRange<int64_t>(0, 99999999))
                    .WithMaxSize(1000))
                .WithSize(128)),
        // Domain for table_vocabs
        fuzztest::Just(std::vector<int>{400000000, 400000000, 400000000,
                                        400000000, 100000000}),
        // Domain for num_sc_per_device
        fuzztest::ElementOf<int>({1, 2, 4}),
        // Domain for sc_simd_width
        fuzztest::ElementOf<int>({8, 16}),
        // Domain for global_device_count
        fuzztest::ElementOf<int>({1, 2, 4, 8, 16, 32, 64, 128}),
        // Domain for max_ids_per_partition
        fuzztest::InRange(1, 1024),
        // Domain for max_unique_ids_per_partition
        fuzztest::InRange(1, 1024),
        // Domain for minibatching_mode
        fuzztest::ElementOf({
            MinibatchingMode::kDisabled,
            MinibatchingMode::kHost,
            MinibatchingMode::kDevice,
        }));

void PreprocessingOutputIsValidSimple(std::vector<std::vector<int64_t>> samples,
                                      absl::Span<const int> table_vocabs,
                                      int num_sc_per_device, int sc_simd_width,
                                      int global_device_count,
                                      int max_ids_per_partition,
                                      int max_unique_ids_per_partition,
                                      MinibatchingMode minibatching_mode) {
  RunPreprocessingOutputIsValidTest(
      {samples}, table_vocabs, num_sc_per_device, sc_simd_width,
      global_device_count, max_ids_per_partition, max_unique_ids_per_partition,
      minibatching_mode);
}

FUZZ_TEST(InputPreprocessingFuzzTest, PreprocessingOutputIsValidSimple)
    .WithDomains(
        // Domain for samples
        fuzztest::VectorOf(fuzztest::VectorOf(fuzztest::InRange<int64_t>(0,
                                                                         10000))
                               .WithMaxSize(100))
            .WithSize(32),
        // Domain for table_vocabs
        fuzztest::Just(std::vector<int>{10001}),
        // Domain for num_sc_per_device
        fuzztest::ElementOf<int>({1, 2, 4}),
        // Domain for sc_simd_width
        fuzztest::ElementOf<int>({8, 16}),
        // Domain for global_device_count
        fuzztest::ElementOf<int>({1, 2, 4}),
        // Domain for max_ids_per_partition
        fuzztest::InRange(1, 128),
        // Domain for max_unique_ids_per_partition
        fuzztest::InRange(1, 128),
        // Domain for minibatching_mode
        fuzztest::ElementOf({
            MinibatchingMode::kDisabled,
            MinibatchingMode::kHost,
            MinibatchingMode::kDevice,
        }));

void StatsValidationTest(std::vector<std::vector<int64_t>> samples,
                         int num_sc_per_device, int global_device_count) {
  std::vector<std::unique_ptr<AbstractInputBatch>> input_batches;
  input_batches.push_back(CreateInputBatchFromSamples(samples));

  absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>>
      stacked_tables;

  int observed_max_ids;
  int observed_max_unique_ids;
  int required_buffer_size_per_device;
  constexpr int kInitialMaxIds = 4096;

  PreprocessSparseDenseMatmulInputOptions options_allow_dropping{
      .local_device_count = 1,
      .global_device_count = global_device_count,
      .num_sc_per_device = num_sc_per_device,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
      .allow_id_dropping = true,
      .minibatching_mode = MinibatchingMode::kDisabled,
      .batch_number = 1};
  PreprocessSparseDenseMatmulInputOptions options_no_dropping{
      .local_device_count = 1,
      .global_device_count = global_device_count,
      .num_sc_per_device = num_sc_per_device,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
      .allow_id_dropping = false,
      .minibatching_mode = MinibatchingMode::kDisabled,
      .batch_number = 1};

  // Run with large max_ids to get stats.
  {
    std::vector<FeatureMetadataInStack> stacked_table_metadata;
    stacked_table_metadata.push_back(FeatureMetadataInStack(
        /*name=*/"table_0",
        /*feature_index=*/0, /*max_ids_per_partition=*/kInitialMaxIds,
        /*max_unique_ids_per_partition=*/kInitialMaxIds, /*row_offset=*/0,
        /*col_offset=*/0, /*col_shift=*/0, input_batches[0]->size()));
    stacked_tables["stacked_table"] = stacked_table_metadata;

    absl::StatusOr<PreprocessSparseDenseMatmulOutput> result =
        PreprocessSparseDenseMatmulInput(absl::MakeSpan(input_batches),
                                         stacked_tables,
                                         options_allow_dropping);
    ASSERT_TRUE(result.ok());

    const SparseDenseMatmulInputStats& stats = result->stats;
    observed_max_ids =
        stats.max_ids_per_partition.at("stacked_table").maxCoeff();
    observed_max_unique_ids =
        stats.max_unique_ids_per_partition.at("stacked_table").maxCoeff();
    required_buffer_size_per_device =
        stats.required_buffer_sizes.at("stacked_table").maxCoeff() *
        num_sc_per_device;
  }

  // Run with exact stats, expect no id dropping.
  {
    FeatureMetadataInStack& table_metadata =
        stacked_tables.at("stacked_table")[0];
    table_metadata.max_ids_per_partition = std::max(1, observed_max_ids);
    table_metadata.max_unique_ids_per_partition =
        std::max(1, observed_max_unique_ids);
    table_metadata.suggested_coo_buffer_size_per_device = std::nullopt;
    absl::StatusOr<PreprocessSparseDenseMatmulOutput> result =
        PreprocessSparseDenseMatmulInput(absl::MakeSpan(input_batches),
                                         stacked_tables, options_no_dropping);
    ASSERT_TRUE(result.ok());
    EXPECT_EQ(result->stats.dropped_id_count.at("stacked_table"), 0);
  }

  // Run with reduced max_ids, expect id dropping if there were any ids.
  if (observed_max_ids > 1) {
    FeatureMetadataInStack& table_metadata =
        stacked_tables.at("stacked_table")[0];
    table_metadata.max_ids_per_partition = std::max(1, observed_max_ids - 1);
    table_metadata.max_unique_ids_per_partition =
        std::max(1, observed_max_unique_ids);
    table_metadata.suggested_coo_buffer_size_per_device = std::nullopt;
    absl::StatusOr<PreprocessSparseDenseMatmulOutput> result =
        PreprocessSparseDenseMatmulInput(absl::MakeSpan(input_batches),
                                         stacked_tables,
                                         options_allow_dropping);
    ASSERT_TRUE(result.ok());
    EXPECT_GT(result->stats.dropped_id_count.at("stacked_table"), 0);
    EXPECT_EQ(
        result->stats.max_ids_per_partition.at("stacked_table").maxCoeff(),
        observed_max_ids);
    EXPECT_EQ(result->stats.max_unique_ids_per_partition.at("stacked_table")
                  .maxCoeff(),
              observed_max_unique_ids);
  }

  // Run with reduced max_unique_ids, expect id dropping if there were any ids.
  if (observed_max_unique_ids > 1) {
    FeatureMetadataInStack& table_metadata =
        stacked_tables.at("stacked_table")[0];
    table_metadata.max_ids_per_partition = std::max(1, observed_max_ids);
    table_metadata.max_unique_ids_per_partition =
        std::max(1, observed_max_unique_ids - 1);
    table_metadata.suggested_coo_buffer_size_per_device = std::nullopt;
    absl::StatusOr<PreprocessSparseDenseMatmulOutput> result =
        PreprocessSparseDenseMatmulInput(absl::MakeSpan(input_batches),
                                         stacked_tables,
                                         options_allow_dropping);
    ASSERT_TRUE(result.ok());
    EXPECT_GT(result->stats.dropped_id_count.at("stacked_table"), 0);
    EXPECT_EQ(
        result->stats.max_ids_per_partition.at("stacked_table").maxCoeff(),
        observed_max_ids);
    EXPECT_EQ(result->stats.max_unique_ids_per_partition.at("stacked_table")
                  .maxCoeff(),
              observed_max_unique_ids);
  }

  // Run with suggested_coo_buffer_size_per_device = observed buffer size.
  // Expect no id dropping.
  {
    FeatureMetadataInStack& table_metadata =
        stacked_tables.at("stacked_table")[0];
    table_metadata.max_ids_per_partition = kInitialMaxIds;
    table_metadata.max_unique_ids_per_partition = kInitialMaxIds;
    table_metadata.suggested_coo_buffer_size_per_device =
        std::max(1, required_buffer_size_per_device);
    absl::StatusOr<PreprocessSparseDenseMatmulOutput> result =
        PreprocessSparseDenseMatmulInput(absl::MakeSpan(input_batches),
                                         stacked_tables, options_no_dropping);
    ASSERT_TRUE(result.ok());
    EXPECT_EQ(result->stats.dropped_id_count.at("stacked_table"), 0);
  }

  // Run with suggested_coo_buffer_size_per_device less than observed buffer
  // size. Expect id dropping if buffer size is reduced enough to be less than
  // required amount due to alignment.
  const int kDeviceCooBufferAlignment =
      options_allow_dropping.hbm_word_size_in_4b * num_sc_per_device;
  if (required_buffer_size_per_device > kDeviceCooBufferAlignment) {
    FeatureMetadataInStack& table_metadata =
        stacked_tables.at("stacked_table")[0];
    table_metadata.max_ids_per_partition = kInitialMaxIds;
    table_metadata.max_unique_ids_per_partition = kInitialMaxIds;
    // Set suggested size so that after alignment it's guaranteed to be less
    // than observed_required_buffer_size for at least one SC.
    table_metadata.suggested_coo_buffer_size_per_device =
        required_buffer_size_per_device - kDeviceCooBufferAlignment;
    absl::StatusOr<PreprocessSparseDenseMatmulOutput> result =
        PreprocessSparseDenseMatmulInput(absl::MakeSpan(input_batches),
                                         stacked_tables,
                                         options_allow_dropping);
    ASSERT_TRUE(result.ok());
    EXPECT_GT(result->stats.dropped_id_count.at("stacked_table"), 0);
  }
}

TEST_F(TableStackingTest,
       LocalDeviceCountLessThanOrEqualToZeroReturnsInvalidArgument) {
  // Arrange
  absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>>
      stacked_tables;
  stacked_tables[stacked_table_metadata_multi_[0].name] =
      stacked_table_metadata_multi_;
  PreprocessSparseDenseMatmulInputOptions options{
      .local_device_count = 0,
      .global_device_count = 1,
      .num_sc_per_device = 4,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
  };

  // Act
  auto result = PreprocessSparseDenseMatmulInput(
      absl::MakeSpan(input_batches_multi_), stacked_tables, options);

  // Assert
  EXPECT_THAT(result,
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("local_device_count must be greater than 0")));
}

TEST_F(TableStackingTest,
       GlobalDeviceCountLessThanOrEqualToZeroReturnsInvalidArgument) {
  // Arrange
  absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>>
      stacked_tables;
  stacked_tables[stacked_table_metadata_multi_[0].name] =
      stacked_table_metadata_multi_;
  PreprocessSparseDenseMatmulInputOptions options{
      .local_device_count = 1,
      .global_device_count = 0,
      .num_sc_per_device = 4,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
  };

  // Act
  auto result = PreprocessSparseDenseMatmulInput(
      absl::MakeSpan(input_batches_multi_), stacked_tables, options);

  // Assert
  EXPECT_THAT(
      result,
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("global_device_count must be greater than 0")));
}

TEST_F(TableStackingTest,
       GlobalDeviceCountLessThanLocalDeviceCountReturnsInvalidArgument) {
  // Arrange
  absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>>
      stacked_tables;
  stacked_tables[stacked_table_metadata_multi_[0].name] =
      stacked_table_metadata_multi_;
  PreprocessSparseDenseMatmulInputOptions options{
      .local_device_count = 2,
      .global_device_count = 1,
      .num_sc_per_device = 4,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
  };

  // Act
  auto result = PreprocessSparseDenseMatmulInput(
      absl::MakeSpan(input_batches_multi_), stacked_tables, options);

  // Assert
  EXPECT_THAT(
      result,
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("global_device_count must be greater than or equal to "
                         "local_device_count")));
}

TEST_F(TableStackingTest, InvalidShardingStrategyReturnsInvalidArgument) {
  // Arrange
  absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>>
      stacked_tables;
  stacked_tables[stacked_table_metadata_multi_[0].name] =
      stacked_table_metadata_multi_;
  PreprocessSparseDenseMatmulInputOptions options{
      .local_device_count = 1,
      .global_device_count = 1,
      .num_sc_per_device = 4,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
      .sharding_strategy = static_cast<ShardingStrategy>(0),
  };

  // Act
  auto result = PreprocessSparseDenseMatmulInput(
      absl::MakeSpan(input_batches_multi_), stacked_tables, options);

  // Assert
  EXPECT_THAT(result, StatusIs(absl::StatusCode::kInvalidArgument,
                               HasSubstr("Only mod sharding is supported")));
}

TEST_F(TableStackingTest, EmptyInputBatchesReturnsInvalidArgument) {
  // Arrange
  absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>>
      stacked_tables;
  stacked_tables[stacked_table_metadata_multi_[0].name] =
      stacked_table_metadata_multi_;
  PreprocessSparseDenseMatmulInputOptions options{
      .local_device_count = 1,
      .global_device_count = 1,
      .num_sc_per_device = 4,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
  };
  std::vector<std::unique_ptr<AbstractInputBatch>> empty_input_batches;

  // Act
  auto result = PreprocessSparseDenseMatmulInput(
      absl::MakeSpan(empty_input_batches), stacked_tables, options);

  // Assert
  EXPECT_THAT(result, StatusIs(absl::StatusCode::kInvalidArgument,
                               HasSubstr("input_batches cannot be empty")));
}

TEST_F(TableStackingTest,
       NumScPerDeviceLessThanOrEqualToZeroReturnsInvalidArgument) {
  // Arrange
  absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>>
      stacked_tables;
  stacked_tables[stacked_table_metadata_multi_[0].name] =
      stacked_table_metadata_multi_;
  PreprocessSparseDenseMatmulInputOptions options{
      .local_device_count = 1,
      .global_device_count = 1,
      .num_sc_per_device = 0,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
  };

  // Act
  auto result = PreprocessSparseDenseMatmulInput(
      absl::MakeSpan(input_batches_multi_), stacked_tables, options);

  // Assert
  EXPECT_THAT(result,
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("num_sc_per_device must be greater than 0")));
}

TEST_F(TableStackingTest, TotalNumScsIsNotPowerOfTwoReturnsInvalidArgument) {
  // Arrange
  absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>>
      stacked_tables;
  stacked_tables[stacked_table_metadata_multi_[0].name] =
      stacked_table_metadata_multi_;
  PreprocessSparseDenseMatmulInputOptions options{
      .local_device_count = 1,
      .global_device_count = 1,
      .num_sc_per_device = 3,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
  };

  // Act
  auto result = PreprocessSparseDenseMatmulInput(
      absl::MakeSpan(input_batches_multi_), stacked_tables, options);

  // Assert
  EXPECT_THAT(result, StatusIs(absl::StatusCode::kInvalidArgument,
                               HasSubstr("must be a power of 2")));
}

FUZZ_TEST(InputPreprocessingFuzzTest, StatsValidationTest)
    .WithDomains(
        // Domain for samples
        fuzztest::VectorOf(fuzztest::VectorOf(fuzztest::InRange<int64_t>(0,
                                                                         10000))
                               .WithMaxSize(100))
            .WithSize(32),
        // Domain for num_sc_per_device
        fuzztest::ElementOf<int>({1, 2, 4}),
        // Domain for global_device_count
        fuzztest::ElementOf<int>({1, 2, 4}));

FeatureMetadataInStack CreateBufferSizeTestMetadata(
    bool enable_megacore_csr, int max_ids_per_partition = 464,
    std::optional<int> suggested_coo_buffer_size_per_device = 6560) {
  return FeatureMetadataInStack(
      /*name=*/"table_0", /*feature_index=*/0, max_ids_per_partition,
      /*max_unique_ids_per_partition=*/216, /*row_offset=*/0,
      /*col_offset=*/0, /*col_shift=*/0, /*batch_size=*/128,
      suggested_coo_buffer_size_per_device, RowCombiner::kSum,
      /*max_col_id=*/631, enable_megacore_csr);
}

TEST(MegacoreCsrTest, RowPointersSizeIsOnePerDeviceAligned) {
  // Arrange
  PreprocessSparseDenseMatmulInputOptions options{
      .local_device_count = 1,
      .global_device_count = 4,
      .num_sc_per_device = 4,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
      .minibatching_mode = MinibatchingMode::kDevice,
  };
  std::vector<FeatureMetadataInStack> per_sc_metadata = {
      CreateBufferSizeTestMetadata(/*enable_megacore_csr=*/false)};
  std::vector<FeatureMetadataInStack> megacore_metadata = {
      CreateBufferSizeTestMetadata(/*enable_megacore_csr=*/true)};

  // Act
  const int per_sc_size =
      ComputeRowPointersSizePerDevice(options, per_sc_metadata);
  const int megacore_size =
      ComputeRowPointersSizePerDevice(options, megacore_metadata);

  // Assert
  // Per-SC: 16 global SCs x 64 buckets x 4 local SCs = 4096.
  EXPECT_EQ(per_sc_size, 4096);
  // Megacore: RoundUpTo(4 devices, 8) = 8.
  EXPECT_EQ(megacore_size, 8);
}

TEST(MegacoreCsrTest, RowPointersSizeIgnoresMinibatchingMode) {
  // Arrange
  PreprocessSparseDenseMatmulInputOptions options{
      .local_device_count = 1,
      .global_device_count = 4,
      .num_sc_per_device = 4,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
      .minibatching_mode = MinibatchingMode::kDisabled,
  };
  std::vector<FeatureMetadataInStack> megacore_metadata = {
      CreateBufferSizeTestMetadata(/*enable_megacore_csr=*/true)};

  // Act
  const int size = ComputeRowPointersSizePerDevice(options, megacore_metadata);

  // Assert
  EXPECT_EQ(size, 8);
}

TEST(MegacoreCsrTest, CooBufferSizeAddsAlignmentPaddingPerDevice) {
  // Arrange
  PreprocessSparseDenseMatmulInputOptions options{
      .local_device_count = 1,
      .global_device_count = 4,
      .num_sc_per_device = 4,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
      .minibatching_mode = MinibatchingMode::kDevice,
  };
  std::vector<FeatureMetadataInStack> per_sc_metadata = {
      CreateBufferSizeTestMetadata(/*enable_megacore_csr=*/false)};
  std::vector<FeatureMetadataInStack> megacore_metadata = {
      CreateBufferSizeTestMetadata(/*enable_megacore_csr=*/true)};

  // Act
  const int per_sc_size =
      ComputeCooBufferSizePerDevice(options, per_sc_metadata);
  const int megacore_size =
      ComputeCooBufferSizePerDevice(options, megacore_metadata);

  // Assert
  EXPECT_EQ(per_sc_size, 6560);
  // RoundUpTo(RoundUpTo(6560, 8) + 4 * 8, 128) = 6656.
  EXPECT_EQ(megacore_size, 6656);
}

TEST(MegacoreCsrTest, DefaultCooBufferSizeIgnoresMinibatchingBuckets) {
  // Arrange
  PreprocessSparseDenseMatmulInputOptions options{
      .local_device_count = 1,
      .global_device_count = 4,
      .num_sc_per_device = 4,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
      .minibatching_mode = MinibatchingMode::kDevice,
  };
  std::vector<FeatureMetadataInStack> metadata = {
      CreateBufferSizeTestMetadata(
          /*enable_megacore_csr=*/true, /*max_ids_per_partition=*/64,
          /*suggested_coo_buffer_size_per_device=*/std::nullopt),
  };

  // Act & Assert
  EXPECT_EQ(ComputeCooBufferSizePerDevice(options, metadata), 4224);
}

TEST(MegacoreCsrTest, SuggestedCooBufferSizeAboveTheoreticalMaxIsKept) {
  // Arrange
  PreprocessSparseDenseMatmulInputOptions options{
      .local_device_count = 1,
      .global_device_count = 4,
      .num_sc_per_device = 4,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
      .minibatching_mode = MinibatchingMode::kDevice,
  };
  std::vector<FeatureMetadataInStack> metadata = {
      CreateBufferSizeTestMetadata(
          /*enable_megacore_csr=*/true, /*max_ids_per_partition=*/64,
          /*suggested_coo_buffer_size_per_device=*/8192),
  };

  // Act & Assert
  EXPECT_EQ(ComputeCooBufferSizePerDevice(options, metadata), 8320);
}

TEST(MegacoreCsrTest, AllowsCooBufferSizeExceedingTileSpmem) {
  PreprocessSparseDenseMatmulInputOptions options{
      .local_device_count = 1,
      .global_device_count = 4,
      .num_sc_per_device = 4,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
      .minibatching_mode = MinibatchingMode::kDevice,
  };
  std::vector<FeatureMetadataInStack> oversized_metadata = {
      CreateBufferSizeTestMetadata(
          /*enable_megacore_csr=*/true, /*max_ids_per_partition=*/4096,
          /*suggested_coo_buffer_size_per_device=*/std::nullopt)};

  const int coo_buffer_size =
      ComputeCooBufferSizePerDevice(options, oversized_metadata);
  constexpr int kCooElementBytes = sizeof(int) + sizeof(int) + sizeof(float);
  constexpr int kMaxTileSpmemBytes = 512 * 1024;
  EXPECT_GT(coo_buffer_size * kCooElementBytes, kMaxTileSpmemBytes);
}

TEST(MegacoreCsrTest, PreprocessesIntoMegacoreCsrFormat) {
  // Arrange
  PreprocessSparseDenseMatmulInputOptions options{
      .local_device_count = 1,
      .global_device_count = 2,
      .num_sc_per_device = 2,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
      .minibatching_mode = MinibatchingMode::kDisabled,
  };
  // Sample 0 (SC 0, sample_id 0): {0, 5}
  // Sample 1 (SC 0, sample_id 1): {2}
  // Sample 2 (SC 1, sample_id 2): {4, 4} (deduped to gain 2.0)
  // Sample 3 (SC 1, sample_id 3): {7}
  std::vector<std::unique_ptr<AbstractInputBatch>> input_batches;
  input_batches.push_back(
      CreateInputBatchFromSamples({{0, 5}, {2}, {4, 4}, {7}}));

  absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>>
      stacked_tables(
          {{"megacore_table",
            {FeatureMetadataInStack(
                /*name=*/"feature_0", /*feature_index=*/0,
                /*max_ids_per_partition=*/16,
                /*max_unique_ids_per_partition=*/16,
                /*row_offset=*/0, /*col_offset=*/0, /*col_shift=*/0,
                /*batch_size=*/4,
                /*suggested_coo_buffer_size_per_device=*/std::nullopt,
                RowCombiner::kSum, /*max_col_id=*/9,
                /*enable_megacore_csr=*/true)}}});

  // Act
  TF_ASSERT_OK_AND_ASSIGN(
      PreprocessSparseDenseMatmulOutput output,
      PreprocessSparseDenseMatmulInput(absl::MakeSpan(input_batches),
                                       stacked_tables, options));

  // Assert
  const MatrixXi& row_pointers = output.lhs_row_pointers.at("megacore_table");
  const MatrixXi& embedding_ids = output.lhs_embedding_ids.at("megacore_table");
  const MatrixXi& sample_ids = output.lhs_sample_ids.at("megacore_table");
  const MatrixXf& gains = output.lhs_gains.at("megacore_table");

  ASSERT_EQ(row_pointers.rows(), 1);
  ASSERT_EQ(row_pointers.cols(), 8);
  EXPECT_THAT(absl::MakeConstSpan(row_pointers.data(), row_pointers.size()),
              ElementsAreArray({3, 10, 16, 16, 16, 16, 16, 16}));

  ASSERT_EQ(embedding_ids.cols(), 256);
  EXPECT_THAT(absl::MakeConstSpan(embedding_ids.data(), 16),
              ElementsAre(0, 1, 11, _, _, _, _, _, 0, 11, _, _, _, _, _, _));
  EXPECT_THAT(absl::MakeConstSpan(sample_ids.data(), 16),
              ElementsAre(0, 2, 0, _, _, _, _, _, 1, 3, _, _, _, _, _, _));
  EXPECT_THAT(absl::MakeConstSpan(gains.data(), 16),
              ElementsAre(1.0f, 2.0f, 1.0f, _, _, _, _, _, 1.0f, 1.0f, _, _, _,
                          _, _, _));
}

TEST(MegacoreCsrTest, PadsReusedOutputBuffers) {
  // Arrange
  PreprocessSparseDenseMatmulInputOptions options{
      .local_device_count = 1,
      .global_device_count = 2,
      .num_sc_per_device = 2,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
      .minibatching_mode = MinibatchingMode::kDisabled,
  };
  std::vector<std::unique_ptr<AbstractInputBatch>> input_batches;
  input_batches.push_back(
      CreateInputBatchFromSamples({{0, 5}, {2}, {4, 4}, {7}}));
  const std::vector<FeatureMetadataInStack> metadata = {FeatureMetadataInStack(
      /*name=*/"feature_0", /*feature_index=*/0,
      /*max_ids_per_partition=*/16,
      /*max_unique_ids_per_partition=*/16,
      /*row_offset=*/0, /*col_offset=*/0, /*col_shift=*/0,
      /*batch_size=*/4,
      /*suggested_coo_buffer_size_per_device=*/std::nullopt, RowCombiner::kSum,
      /*max_col_id=*/9,
      /*enable_megacore_csr=*/true)};
  absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>>
      stacked_tables({{"megacore_table", metadata}});
  const int coo_buffer_size = ComputeCooBufferSizePerDevice(options, metadata);
  // Leftovers from a previous batch in buffers that are reused.
  MatrixXi row_pointers(1, ComputeRowPointersSizePerDevice(options, metadata));
  MatrixXi embedding_ids = MatrixXi::Constant(1, coo_buffer_size, 3);
  MatrixXi sample_ids = MatrixXi::Constant(1, coo_buffer_size, 1);
  MatrixXf gains = MatrixXf::Constant(1, coo_buffer_size, 5.0f);
  OutputCsrArrays output_csr_arrays;
  output_csr_arrays.lhs_row_pointers.insert(
      {"megacore_table",
       Eigen::Map<MatrixXi>(row_pointers.data(), 1, row_pointers.cols())});
  output_csr_arrays.lhs_embedding_ids.insert(
      {"megacore_table",
       Eigen::Map<MatrixXi>(embedding_ids.data(), 1, coo_buffer_size)});
  output_csr_arrays.lhs_sample_ids.insert(
      {"megacore_table",
       Eigen::Map<MatrixXi>(sample_ids.data(), 1, coo_buffer_size)});
  output_csr_arrays.lhs_gains.insert(
      {"megacore_table",
       Eigen::Map<MatrixXf>(gains.data(), 1, coo_buffer_size)});

  // Act
  ASSERT_THAT(PreprocessSparseDenseMatmulInput(absl::MakeSpan(input_batches),
                                               stacked_tables, options,
                                               &output_csr_arrays),
              IsOk());

  // Assert
  // Rows end at 3 and 10, so everything from 10 on, including the alignment
  // gaps and the tail past the last aligned row (16), is padding.
  EXPECT_THAT(absl::MakeConstSpan(row_pointers.data(), row_pointers.size()),
              ElementsAreArray({3, 10, 16, 16, 16, 16, 16, 16}));
  ASSERT_EQ(coo_buffer_size, 256);
  constexpr int kPad = std::numeric_limits<int32_t>::max();
  EXPECT_THAT(absl::MakeConstSpan(embedding_ids.data(), 16),
              ElementsAre(0, 1, 11, kPad, kPad, kPad, kPad, kPad, 0, 11, kPad,
                          kPad, kPad, kPad, kPad, kPad));
  EXPECT_THAT(absl::MakeConstSpan(sample_ids.data(), 16),
              ElementsAre(0, 2, 0, kPad, kPad, kPad, kPad, kPad, 1, 3, kPad,
                          kPad, kPad, kPad, kPad, kPad));
  EXPECT_THAT(absl::MakeConstSpan(gains.data(), 16),
              ElementsAre(1.0f, 2.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f,
                          1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f));
  EXPECT_THAT(absl::MakeConstSpan(embedding_ids.data() + 16, 240), Each(kPad));
  EXPECT_THAT(absl::MakeConstSpan(sample_ids.data() + 16, 240), Each(kPad));
  EXPECT_THAT(absl::MakeConstSpan(gains.data() + 16, 240), Each(0.0f));
}

TEST(MegacoreCsrTest, SupportsDeviceMinibatching) {
  // Arrange
  PreprocessSparseDenseMatmulInputOptions options{
      .local_device_count = 1,
      .global_device_count = 2,
      .num_sc_per_device = 2,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
      .allow_id_dropping = false,
      .minibatching_mode = MinibatchingMode::kDevice,
  };
  // Same input as `PreprocessesIntoMegacoreCsrFormat`, but with
  // max_ids_per_partition = 1: device minibatching does not enforce the
  // per-partition limits on the host, so all IDs land in a single minibatch.
  std::vector<std::unique_ptr<AbstractInputBatch>> input_batches;
  input_batches.push_back(
      CreateInputBatchFromSamples({{0, 5}, {2}, {4, 4}, {7}}));

  absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>>
      stacked_tables(
          {{"megacore_table",
            {FeatureMetadataInStack(
                /*name=*/"feature_0", /*feature_index=*/0,
                /*max_ids_per_partition=*/1,
                /*max_unique_ids_per_partition=*/1,
                /*row_offset=*/0, /*col_offset=*/0, /*col_shift=*/0,
                /*batch_size=*/4,
                /*suggested_coo_buffer_size_per_device=*/std::nullopt,
                RowCombiner::kSum, /*max_col_id=*/9,
                /*enable_megacore_csr=*/true)}}});

  // Act
  TF_ASSERT_OK_AND_ASSIGN(
      PreprocessSparseDenseMatmulOutput output,
      PreprocessSparseDenseMatmulInput(absl::MakeSpan(input_batches),
                                       stacked_tables, options));

  // Assert
  EXPECT_EQ(output.num_minibatches, 1);
  const MatrixXi& row_pointers = output.lhs_row_pointers.at("megacore_table");
  const MatrixXi& embedding_ids = output.lhs_embedding_ids.at("megacore_table");
  const MatrixXi& sample_ids = output.lhs_sample_ids.at("megacore_table");
  const MatrixXf& gains = output.lhs_gains.at("megacore_table");

  ASSERT_EQ(row_pointers.rows(), 1);
  ASSERT_EQ(row_pointers.cols(), 8);
  EXPECT_THAT(absl::MakeConstSpan(row_pointers.data(), row_pointers.size()),
              ElementsAreArray({3, 10, 16, 16, 16, 16, 16, 16}));
  EXPECT_THAT(absl::MakeConstSpan(embedding_ids.data(), 16),
              ElementsAre(0, 1, 11, _, _, _, _, _, 0, 11, _, _, _, _, _, _));
  EXPECT_THAT(absl::MakeConstSpan(sample_ids.data(), 16),
              ElementsAre(0, 2, 0, _, _, _, _, _, 1, 3, _, _, _, _, _, _));
  EXPECT_THAT(absl::MakeConstSpan(gains.data(), 16),
              ElementsAre(1.0f, 2.0f, 1.0f, _, _, _, _, _, 1.0f, 1.0f, _, _, _,
                          _, _, _));
}

TEST(MegacoreCsrTest, DeviceMinibatchingExemptsFromPerScAlignedIdLimits) {
  // 4 global SparseCores (2 devices * 2 SCs/device), hbm_word_size_in_4b = 8.
  // With max_ids_per_partition = 8 and max_unique_ids_per_partition = 8, a
  // non-Megacore table caps each SparseCore at RoundUpTo(8, 8) * 4 = 32 aligned
  // slots, whereas Megacore CSR in kDevice mode caps the local device total at
  // 2 * RoundUpTo(8 * 4, 8) = 64 aligned IDs and 64 aligned unique IDs across
  // destination devices. Place 9 distinct IDs on global_sc_id 0, 1 on
  // global_sc_id 1 (10 on device 0, aligned to 16), and 9 on global_sc_id 2
  // (9 on device 1, aligned to 16) in sample 0 so SparseCore 0 uses
  // 16 + 8 + 16 = 40 > 32 aligned ID and unique-ID slots while staying within
  // the Megacore aggregate limits (16 + 16 = 32 <= 64 aligned IDs and unique
  // IDs).
  std::vector<int64_t> sample_0;
  for (int i = 0; i < 9; ++i) {
    sample_0.push_back(i * 4);
    sample_0.push_back(i * 4 + 2);
  }
  sample_0.push_back(1);

  const absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>>
      stacked_tables(
          {{"megacore_table",
            {FeatureMetadataInStack(
                /*name=*/"feature_0", /*feature_index=*/0,
                /*max_ids_per_partition=*/8,
                /*max_unique_ids_per_partition=*/8,
                /*row_offset=*/0, /*col_offset=*/0, /*col_shift=*/0,
                /*batch_size=*/2,
                /*suggested_coo_buffer_size_per_device=*/std::nullopt,
                RowCombiner::kSum, /*max_col_id=*/99,
                /*enable_megacore_csr=*/true)}}});

  for (const bool allow_id_dropping : {false, true}) {
    std::vector<std::unique_ptr<AbstractInputBatch>> input_batches;
    input_batches.push_back(CreateInputBatchFromSamples({sample_0, {}}));
    PreprocessSparseDenseMatmulInputOptions options{
        .local_device_count = 1,
        .global_device_count = 2,
        .num_sc_per_device = 2,
        .sc_simd_width = 8,
        .hbm_word_size_in_4b = 8,
        .allow_id_dropping = allow_id_dropping,
        .minibatching_mode = MinibatchingMode::kDevice,
    };

    TF_ASSERT_OK_AND_ASSIGN(
        PreprocessSparseDenseMatmulOutput output,
        PreprocessSparseDenseMatmulInput(absl::MakeSpan(input_batches),
                                         stacked_tables, options));
    EXPECT_EQ(output.num_minibatches, 1);
    EXPECT_EQ(output.stats.dropped_id_count.at("megacore_table"), 0);
    const MatrixXi& row_pointers = output.lhs_row_pointers.at("megacore_table");
    EXPECT_THAT(absl::MakeConstSpan(row_pointers.data(), row_pointers.size()),
                ElementsAreArray({10, 25, 32, 32, 32, 32, 32, 32}));
  }
}

TEST(MegacoreCsrTest, RejectsHostMinibatching) {
  // Arrange
  PreprocessSparseDenseMatmulInputOptions options{
      .local_device_count = 1,
      .global_device_count = 2,
      .num_sc_per_device = 2,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
      .minibatching_mode = MinibatchingMode::kHost,
  };
  std::vector<std::unique_ptr<AbstractInputBatch>> input_batches;
  input_batches.push_back(
      CreateInputBatchFromSamples({{0, 5}, {2}, {4, 4}, {7}}));
  absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>>
      stacked_tables(
          {{"megacore_table",
            {FeatureMetadataInStack(
                /*name=*/"feature_0", /*feature_index=*/0,
                /*max_ids_per_partition=*/16,
                /*max_unique_ids_per_partition=*/16,
                /*row_offset=*/0, /*col_offset=*/0, /*col_shift=*/0,
                /*batch_size=*/4,
                /*suggested_coo_buffer_size_per_device=*/std::nullopt,
                RowCombiner::kSum, /*max_col_id=*/9,
                /*enable_megacore_csr=*/true)}}});

  // Act & Assert
  EXPECT_THAT(PreprocessSparseDenseMatmulInput(absl::MakeSpan(input_batches),
                                               stacked_tables, options),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("does not support host minibatching")));
}

TEST(MegacoreCsrTest, DropsIdsWhenBufferSizeExceeded) {
  // Arrange
  PreprocessSparseDenseMatmulInputOptions options{
      .local_device_count = 1,
      .global_device_count = 2,
      .num_sc_per_device = 2,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
      .allow_id_dropping = false,
      .minibatching_mode = MinibatchingMode::kDevice,
  };
  // 4 global SparseCores (2 devices * 2 SCs/device), rows_per_sc = 100.
  // Create 300 unique col_ids across 2 samples:
  // - Sample 0 (SC 0, sample_id 0): 70 IDs on global_sc_id 0, 70 on
  //   global_sc_id 1 (140 total for device 0).
  // - Sample 1 (SC 1, sample_id 1): 80 IDs on global_sc_id 2, 80 on
  //   global_sc_id 3 (160 total for device 1).
  std::vector<int64_t> sample_0;
  std::vector<int64_t> sample_1;
  for (int i = 0; i < 70; ++i) {
    sample_0.push_back(i * 4);
    sample_0.push_back(i * 4 + 1);
  }
  for (int i = 0; i < 80; ++i) {
    sample_1.push_back(i * 4 + 2);
    sample_1.push_back(i * 4 + 3);
  }
  std::vector<std::unique_ptr<AbstractInputBatch>> input_batches;
  input_batches.push_back(CreateInputBatchFromSamples({sample_0, sample_1}));

  // Keep aggregate device limits above observed IDs so only buffer capacity is
  // exceeded.
  absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>>
      stacked_tables(
          {{"megacore_table",
            {FeatureMetadataInStack(
                /*name=*/"feature_0", /*feature_index=*/0,
                /*max_ids_per_partition=*/256,
                /*max_unique_ids_per_partition=*/256,
                /*row_offset=*/0, /*col_offset=*/0, /*col_shift=*/0,
                /*batch_size=*/2,
                /*suggested_coo_buffer_size_per_device=*/16, RowCombiner::kSum,
                /*max_col_id=*/99,
                /*enable_megacore_csr=*/true)}}});

  // Device 0 writes 70 + 70 = 140 elements (row_pointers[0] = 140) and pads 4
  // entries to align to 144 (next multiple of 8).
  // Device 1 writes 80 elements from global_sc_id 2 (indices 144..224) and 32
  // of the 80 elements from global_sc_id 3 (indices 224..256), hitting the 256
  // COO buffer limit and dropping the remaining 48 IDs (300 - 252 = 48).
  std::vector<testing::Matcher<int>> expected_embedding_ids;
  for (int i = 0; i < 70; ++i) expected_embedding_ids.push_back(i);
  for (int i = 0; i < 70; ++i) expected_embedding_ids.push_back(100 + i);
  expected_embedding_ids.insert(expected_embedding_ids.end(), 4, _);
  for (int i = 0; i < 80; ++i) expected_embedding_ids.push_back(i);
  for (int i = 0; i < 32; ++i) expected_embedding_ids.push_back(100 + i);
  std::vector<testing::Matcher<int>> expected_sample_ids(140, 0);
  expected_sample_ids.insert(expected_sample_ids.end(), 4, _);
  expected_sample_ids.insert(expected_sample_ids.end(), 112, 1);
  std::vector<testing::Matcher<float>> expected_gains(140, 1.0f);
  expected_gains.insert(expected_gains.end(), 4, _);
  expected_gains.insert(expected_gains.end(), 112, 1.0f);

  // Act
  TF_ASSERT_OK_AND_ASSIGN(
      PreprocessSparseDenseMatmulOutput output,
      PreprocessSparseDenseMatmulInput(absl::MakeSpan(input_batches),
                                        stacked_tables, options));

  // Assert
  EXPECT_EQ(output.stats.dropped_id_count.at("megacore_table"), 48);

  const MatrixXi& row_pointers = output.lhs_row_pointers.at("megacore_table");
  const MatrixXi& embedding_ids = output.lhs_embedding_ids.at("megacore_table");
  const MatrixXi& sample_ids = output.lhs_sample_ids.at("megacore_table");
  const MatrixXf& gains = output.lhs_gains.at("megacore_table");

  EXPECT_THAT(absl::MakeConstSpan(row_pointers.data(), row_pointers.size()),
              ElementsAreArray({140, 256, 256, 256, 256, 256, 256, 256}));
  EXPECT_THAT(absl::MakeConstSpan(embedding_ids.data(), 256),
              ElementsAreArray(expected_embedding_ids));
  EXPECT_THAT(absl::MakeConstSpan(sample_ids.data(), 256),
              ElementsAreArray(expected_sample_ids));
  EXPECT_THAT(absl::MakeConstSpan(gains.data(), 256),
              ElementsAreArray(expected_gains));
}

TEST(MegacoreCsrTest, DropsIdsMidMergeAcrossLocalScs) {
  // Arrange
  PreprocessSparseDenseMatmulInputOptions options{
      .local_device_count = 1,
      .global_device_count = 2,
      .num_sc_per_device = 2,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
      .allow_id_dropping = false,
      .minibatching_mode = MinibatchingMode::kDevice,
  };
  // 4 global SparseCores, rows_per_sc = 128, COO buffer size 256. Samples 0-1
  // are on local SC 0 and samples 2-3 on local SC 1.
  // - global_sc_id 0: samples 0 and 1 both hold col_ids 4 * i for i < 124,
  //   filling 248 of the 256 entries.
  // - global_sc_id 2 (col_id % 4 == 2, emb_id = col_id / 4): 11 IDs with
  //   interleaved emb_ids across both local SCs, truncated to the 8 remaining
  //   entries mid-merge.
  // - global_sc_id 3: col_id 3 in sample 3, dropped entirely.
  std::vector<std::vector<int64_t>> samples(4);
  for (int i = 0; i < 124; ++i) {
    samples[0].push_back(i * 4);
    samples[1].push_back(i * 4);
  }
  // emb_ids: sample 0 {0, 2 (twice), 4}, sample 1 {2, 6},
  // sample 2 {0, 1, 3, 5}, sample 3 {1, 4}.
  samples[0].insert(samples[0].end(), {2, 10, 10, 18});
  samples[1].insert(samples[1].end(), {10, 26});
  samples[2] = {2, 6, 14, 22};
  samples[3] = {6, 18, 3};
  std::vector<std::unique_ptr<AbstractInputBatch>> input_batches;
  input_batches.push_back(CreateInputBatchFromSamples(samples));

  // Keep aggregate device limits above observed IDs so only buffer capacity is
  // exceeded.
  absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>>
      stacked_tables(
          {{"megacore_table",
            {FeatureMetadataInStack(
                /*name=*/"feature_0", /*feature_index=*/0,
                /*max_ids_per_partition=*/256,
                /*max_unique_ids_per_partition=*/256,
                /*row_offset=*/0, /*col_offset=*/0, /*col_shift=*/0,
                /*batch_size=*/4,
                /*suggested_coo_buffer_size_per_device=*/16, RowCombiner::kSum,
                /*max_col_id=*/127,
                /*enable_megacore_csr=*/true)}}});

  // global_sc_id 2 merges, as (emb_id, sample_id, gain): (0, 0, 1), (0, 2, 1),
  // (1, 2, 1), (1, 3, 1), (2, 0, 2), (2, 1, 1), (3, 2, 1), (4, 0, 1) and drops
  // (4, 3, 1), (5, 2, 1), (6, 1, 1). With col_id 3, 4 IDs are dropped.
  std::vector<int> expected_embedding_ids;
  std::vector<int> expected_sample_ids;
  for (int i = 0; i < 124; ++i) {
    expected_embedding_ids.insert(expected_embedding_ids.end(), {i, i});
    expected_sample_ids.insert(expected_sample_ids.end(), {0, 1});
  }
  expected_embedding_ids.insert(expected_embedding_ids.end(),
                                {0, 0, 1, 1, 2, 2, 3, 4});
  expected_sample_ids.insert(expected_sample_ids.end(),
                             {0, 2, 2, 3, 0, 1, 2, 0});
  std::vector<float> expected_gains(248, 1.0f);
  expected_gains.insert(expected_gains.end(),
                        {1.0f, 1.0f, 1.0f, 1.0f, 2.0f, 1.0f, 1.0f, 1.0f});

  // Act
  TF_ASSERT_OK_AND_ASSIGN(
      PreprocessSparseDenseMatmulOutput output,
      PreprocessSparseDenseMatmulInput(absl::MakeSpan(input_batches),
                                       stacked_tables, options));

  // Assert
  EXPECT_EQ(output.stats.dropped_id_count.at("megacore_table"), 4);

  const MatrixXi& row_pointers = output.lhs_row_pointers.at("megacore_table");
  const MatrixXi& embedding_ids = output.lhs_embedding_ids.at("megacore_table");
  const MatrixXi& sample_ids = output.lhs_sample_ids.at("megacore_table");
  const MatrixXf& gains = output.lhs_gains.at("megacore_table");

  EXPECT_THAT(absl::MakeConstSpan(row_pointers.data(), row_pointers.size()),
              ElementsAreArray({248, 256, 256, 256, 256, 256, 256, 256}));
  EXPECT_THAT(absl::MakeConstSpan(embedding_ids.data(), embedding_ids.size()),
              ElementsAreArray(expected_embedding_ids));
  EXPECT_THAT(absl::MakeConstSpan(sample_ids.data(), sample_ids.size()),
              ElementsAreArray(expected_sample_ids));
  EXPECT_THAT(absl::MakeConstSpan(gains.data(), gains.size()),
              ElementsAreArray(expected_gains));
}

TEST(MegacoreCsrTest, DropsIdsWhenMaxIdsPerDeviceExceeded) {
  PreprocessSparseDenseMatmulInputOptions options{
      .local_device_count = 1,
      .global_device_count = 2,
      .num_sc_per_device = 2,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
      .allow_id_dropping = true,
      .minibatching_mode = MinibatchingMode::kDisabled,
  };
  // max_ids_per_partition = 1 => max_ids_per_device = 1 * 2^2 = 4.
  // Device 0 (global_sc_id 0 and 1) has 5 elements on SC 0 and 2 on SC 1; keeps
  // the first 4 from SC 0 and drops 3. Device 1 keeps both of its elements.
  std::vector<std::unique_ptr<AbstractInputBatch>> input_batches;
  input_batches.push_back(
      CreateInputBatchFromSamples({{0, 4, 8}, {0, 1}, {4, 5}, {2, 7}}));

  absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>>
      stacked_tables(
          {{"megacore_table",
            {FeatureMetadataInStack(
                /*name=*/"feature_0", /*feature_index=*/0,
                /*max_ids_per_partition=*/1,
                /*max_unique_ids_per_partition=*/4,
                /*row_offset=*/0, /*col_offset=*/0, /*col_shift=*/0,
                /*batch_size=*/4,
                /*suggested_coo_buffer_size_per_device=*/64, RowCombiner::kSum,
                /*max_col_id=*/9,
                /*enable_megacore_csr=*/true)}}});

  TF_ASSERT_OK_AND_ASSIGN(
      PreprocessSparseDenseMatmulOutput output,
      PreprocessSparseDenseMatmulInput(absl::MakeSpan(input_batches),
                                       stacked_tables, options));

  EXPECT_EQ(output.stats.dropped_id_count.at("megacore_table"), 3);

  const MatrixXi& row_pointers = output.lhs_row_pointers.at("megacore_table");
  const MatrixXi& embedding_ids = output.lhs_embedding_ids.at("megacore_table");
  const MatrixXi& sample_ids = output.lhs_sample_ids.at("megacore_table");
  const MatrixXf& gains = output.lhs_gains.at("megacore_table");

  EXPECT_THAT(absl::MakeConstSpan(row_pointers.data(), row_pointers.size()),
              ElementsAreArray({4, 10, 16, 16, 16, 16, 16, 16}));
  EXPECT_THAT(absl::MakeConstSpan(embedding_ids.data(), 16),
              ElementsAre(0, 0, 1, 1, _, _, _, _, 0, 11, _, _, _, _, _, _));
  EXPECT_THAT(absl::MakeConstSpan(sample_ids.data(), 16),
              ElementsAre(0, 1, 0, 2, _, _, _, _, 3, 3, _, _, _, _, _, _));
  EXPECT_THAT(absl::MakeConstSpan(gains.data(), 16),
              ElementsAre(1.0f, 1.0f, 1.0f, 1.0f, _, _, _, _, 1.0f, 1.0f, _, _,
                          _, _, _, _));
}

TEST(MegacoreCsrTest, DropsIdsWhenMaxUniqueIdsPerDeviceExceeded) {
  PreprocessSparseDenseMatmulInputOptions options{
      .local_device_count = 1,
      .global_device_count = 2,
      .num_sc_per_device = 2,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
      .allow_id_dropping = true,
      .minibatching_mode = MinibatchingMode::kDisabled,
  };
  // max_unique_ids_per_partition = 1 =>
  // max_unique_ids_per_device = 1 * 2^2 = 4.
  // Device 0 keeps all 7 elements for its first 4 unique IDs (col_ids 0, 4, 8,
  // 12) and drops the 2 elements for col_ids 16 and 1. Device 1 keeps its 2
  // IDs.
  std::vector<std::unique_ptr<AbstractInputBatch>> input_batches;
  input_batches.push_back(CreateInputBatchFromSamples(
      {{0, 4, 8, 12, 16}, {0, 1}, {0, 4}, {2, 7}}));

  absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>>
      stacked_tables(
          {{"megacore_table",
            {FeatureMetadataInStack(
                /*name=*/"feature_0", /*feature_index=*/0,
                /*max_ids_per_partition=*/8,
                /*max_unique_ids_per_partition=*/1,
                /*row_offset=*/0, /*col_offset=*/0, /*col_shift=*/0,
                /*batch_size=*/4,
                /*suggested_coo_buffer_size_per_device=*/64, RowCombiner::kSum,
                /*max_col_id=*/9,
                /*enable_megacore_csr=*/true)}}});

  TF_ASSERT_OK_AND_ASSIGN(
      PreprocessSparseDenseMatmulOutput output,
      PreprocessSparseDenseMatmulInput(absl::MakeSpan(input_batches),
                                       stacked_tables, options));

  EXPECT_EQ(output.stats.dropped_id_count.at("megacore_table"), 2);

  const MatrixXi& row_pointers = output.lhs_row_pointers.at("megacore_table");
  const MatrixXi& embedding_ids = output.lhs_embedding_ids.at("megacore_table");
  const MatrixXi& sample_ids = output.lhs_sample_ids.at("megacore_table");
  const MatrixXf& gains = output.lhs_gains.at("megacore_table");

  EXPECT_THAT(absl::MakeConstSpan(row_pointers.data(), row_pointers.size()),
              ElementsAreArray({7, 10, 16, 16, 16, 16, 16, 16}));
  EXPECT_THAT(absl::MakeConstSpan(embedding_ids.data(), 16),
              ElementsAre(0, 0, 0, 1, 1, 2, 3, _, 0, 11, _, _, _, _, _, _));
  EXPECT_THAT(absl::MakeConstSpan(sample_ids.data(), 16),
              ElementsAre(0, 1, 2, 0, 2, 0, 0, _, 3, 3, _, _, _, _, _, _));
  EXPECT_THAT(absl::MakeConstSpan(gains.data(), 16),
              ElementsAre(1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, _, 1.0f,
                          1.0f, _, _, _, _, _, _));
}

TEST(MegacoreCsrTest, PreservesDuplicatesWhenDeviceIdsExceedMaxUniqueIds) {
  PreprocessSparseDenseMatmulInputOptions options{
      .local_device_count = 1,
      .global_device_count = 2,
      .num_sc_per_device = 2,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
      .allow_id_dropping = true,
      .minibatching_mode = MinibatchingMode::kDisabled,
  };
  // max_unique_ids_per_partition = 1 =>
  // max_unique_ids_per_device = 1 * 2^2 = 4.
  // Device 0 receives 6 total elements (> 4, triggering the merged unique-ID
  // counting path) across 2 unique col_ids {0, 1}, so no IDs should be dropped.
  std::vector<std::unique_ptr<AbstractInputBatch>> input_batches;
  input_batches.push_back(
      CreateInputBatchFromSamples({{0, 1}, {0, 1}, {0, 1}, {2}}));

  absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>>
      stacked_tables(
          {{"megacore_table",
            {FeatureMetadataInStack(
                /*name=*/"feature_0", /*feature_index=*/0,
                /*max_ids_per_partition=*/4,
                /*max_unique_ids_per_partition=*/1,
                /*row_offset=*/0, /*col_offset=*/0, /*col_shift=*/0,
                /*batch_size=*/4,
                /*suggested_coo_buffer_size_per_device=*/64, RowCombiner::kSum,
                /*max_col_id=*/9,
                /*enable_megacore_csr=*/true)}}});

  TF_ASSERT_OK_AND_ASSIGN(
      PreprocessSparseDenseMatmulOutput output,
      PreprocessSparseDenseMatmulInput(absl::MakeSpan(input_batches),
                                       stacked_tables, options));

  EXPECT_EQ(output.stats.dropped_id_count.at("megacore_table"), 0);

  const MatrixXi& row_pointers = output.lhs_row_pointers.at("megacore_table");
  const MatrixXi& embedding_ids = output.lhs_embedding_ids.at("megacore_table");
  const MatrixXi& sample_ids = output.lhs_sample_ids.at("megacore_table");
  const MatrixXf& gains = output.lhs_gains.at("megacore_table");

  EXPECT_THAT(absl::MakeConstSpan(row_pointers.data(), row_pointers.size()),
              ElementsAreArray({6, 9, 16, 16, 16, 16, 16, 16}));
  EXPECT_THAT(absl::MakeConstSpan(embedding_ids.data(), 16),
              ElementsAre(0, 0, 0, 10, 10, 10, _, _, 0, _, _, _, _, _, _, _));
  EXPECT_THAT(absl::MakeConstSpan(sample_ids.data(), 16),
              ElementsAre(0, 1, 2, 0, 1, 2, _, _, 3, _, _, _, _, _, _, _));
  EXPECT_THAT(absl::MakeConstSpan(gains.data(), 16),
              ElementsAre(1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, _, _, 1.0f, _, _,
                          _, _, _, _, _));
}

TEST(MegacoreCsrTest, EnforcesPerDeviceLimitsInsteadOfPerPartitionLimits) {
  // 1 device with 2 SparseCores: max_ids_per_device = 2 * 2^2 = 8,
  // max_unique_ids_per_device = 1 * 2^2 = 4.
  absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>>
      stacked_tables(
          {{"megacore_table",
            {FeatureMetadataInStack(
                /*name=*/"feature_0", /*feature_index=*/0,
                /*max_ids_per_partition=*/2,
                /*max_unique_ids_per_partition=*/1,
                /*row_offset=*/0, /*col_offset=*/0, /*col_shift=*/0,
                /*batch_size=*/4,
                /*suggested_coo_buffer_size_per_device=*/32, RowCombiner::kSum,
                /*max_col_id=*/9,
                /*enable_megacore_csr=*/true)}}});

  // Samples 0 and 1 (both on local SC 0) send 8 elements across 4 unique IDs
  // {0, 2, 4, 6} to dest SC 0. This exceeds the single-SC partition limits
  // (8 > 2 IDs and 4 > 1 unique IDs), but fits within the merged device limits
  // (8 <= 8 IDs and 4 <= 4 unique IDs).
  for (const bool allow_id_dropping : {false, true}) {
    PreprocessSparseDenseMatmulInputOptions options{
        .local_device_count = 1,
        .global_device_count = 1,
        .num_sc_per_device = 2,
        .sc_simd_width = 8,
        .hbm_word_size_in_4b = 8,
        .allow_id_dropping = allow_id_dropping,
        .minibatching_mode = MinibatchingMode::kDisabled,
    };
    std::vector<std::unique_ptr<AbstractInputBatch>> input_batches;
    input_batches.push_back(
        CreateInputBatchFromSamples({{0, 2, 4, 6}, {0, 2, 4, 6}, {}, {}}));

    TF_ASSERT_OK_AND_ASSIGN(
        PreprocessSparseDenseMatmulOutput output,
        PreprocessSparseDenseMatmulInput(absl::MakeSpan(input_batches),
                                         stacked_tables, options));
    EXPECT_EQ(output.stats.dropped_id_count.at("megacore_table"), 0);
    EXPECT_THAT(absl::MakeConstSpan(
                    output.lhs_embedding_ids.at("megacore_table").data(), 8),
                ElementsAre(0, 0, 1, 1, 2, 2, 3, 3));
    EXPECT_THAT(absl::MakeConstSpan(
                    output.lhs_sample_ids.at("megacore_table").data(), 8),
                ElementsAre(0, 1, 0, 1, 0, 1, 0, 1));
  }

  GTEST_FLAG_SET(death_test_style, "threadsafe");
  PreprocessSparseDenseMatmulInputOptions no_drop_options{
      .local_device_count = 1,
      .global_device_count = 1,
      .num_sc_per_device = 2,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
      .allow_id_dropping = false,
      .minibatching_mode = MinibatchingMode::kDisabled,
  };
  {
    std::vector<std::unique_ptr<AbstractInputBatch>> input_batches;
    input_batches.push_back(
        CreateInputBatchFromSamples({{0, 2, 4, 6}, {0, 2, 4, 6}, {0}, {}}));
    EXPECT_DEATH(PreprocessSparseDenseMatmulInput(absl::MakeSpan(input_batches),
                                                  stacked_tables,
                                                  no_drop_options)
                     .IgnoreError(),
                 "Observed max ids per device: 9 for table: megacore_table is "
                 "greater than the set max ids per device: 8");
  }
  {
    std::vector<std::unique_ptr<AbstractInputBatch>> input_batches;
    input_batches.push_back(
        CreateInputBatchFromSamples({{0, 2, 4, 6}, {0, 8}, {}, {}}));
    EXPECT_DEATH(PreprocessSparseDenseMatmulInput(absl::MakeSpan(input_batches),
                                                  stacked_tables,
                                                  no_drop_options)
                     .IgnoreError(),
                 "Observed max unique ids per device: 5 for table: "
                 "megacore_table is greater than the set max unique ids per "
                 "device: 4");
  }
  {
    // Verify unique IDs are still counted past `coo_end` when the static COO
    // buffer (rounded to 128 slots) is exhausted before all unique IDs are
    // written.
    absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>>
        small_buffer_tables(
            {{"megacore_table",
              {FeatureMetadataInStack(
                  /*name=*/"feature_0", /*feature_index=*/0,
                  /*max_ids_per_partition=*/100,
                  /*max_unique_ids_per_partition=*/1,
                  /*row_offset=*/0, /*col_offset=*/0, /*col_shift=*/0,
                  /*batch_size=*/132,
                  /*suggested_coo_buffer_size_per_device=*/1, RowCombiner::kSum,
                  /*max_col_id=*/9,
                  /*enable_megacore_csr=*/true)}}});
    std::vector<std::vector<int64_t>> samples(132);
    for (int i = 0; i < 128; ++i) {
      samples[i] = {0};
    }
    samples[128] = {2, 4, 6, 8};
    std::vector<std::unique_ptr<AbstractInputBatch>> input_batches;
    input_batches.push_back(CreateInputBatchFromSamples(samples));
    EXPECT_DEATH(PreprocessSparseDenseMatmulInput(absl::MakeSpan(input_batches),
                                                  small_buffer_tables,
                                                  no_drop_options)
                     .IgnoreError(),
                 "Observed max unique ids per device: 5 for table: "
                 "megacore_table is greater than the set max unique ids per "
                 "device: 4");
  }
}

TEST(MegacoreCsrTest, DeviceMinibatchingAllowsSkewedIdsWithinAggregateLimits) {
  // 2 devices * 2 SCs/device = 4 global SCs, hbm_word_size_in_4b = 8:
  // max_ids_per_partition = 4 =>
  //   max_aligned_ids = 2 * RoundUpTo(4 * 2^2, 8) = 32,
  // max_unique_ids_per_partition = 4 =>
  //   max_aligned_unique_ids = 2 * RoundUpTo(4 * 2^2, 8) = 32.
  // Skewed 32 distinct IDs on device 0 exceed per-destination limits (16 IDs,
  // 16 unique) but fit aggregate limits (32 <= 32 IDs, 32 <= 32 aligned
  // unique).
  const absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>>
      stacked_tables(
          {{"megacore_table",
            {FeatureMetadataInStack(
                /*name=*/"feature_0", /*feature_index=*/0,
                /*max_ids_per_partition=*/4, /*max_unique_ids_per_partition=*/4,
                /*row_offset=*/0, /*col_offset=*/0, /*col_shift=*/0,
                /*batch_size=*/4,
                /*suggested_coo_buffer_size_per_device=*/128, RowCombiner::kSum,
                /*max_col_id=*/99, /*enable_megacore_csr=*/true)}}});
  const PreprocessSparseDenseMatmulInputOptions options{
      .local_device_count = 1,
      .global_device_count = 2,
      .num_sc_per_device = 2,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
      .allow_id_dropping = false,
      .minibatching_mode = MinibatchingMode::kDevice,
  };
  std::vector<int64_t> skewed_ids(32);
  std::vector<int> expected_emb_ids(32);
  for (int i = 0; i < 32; ++i) {
    skewed_ids[i] = i * 4;
    expected_emb_ids[i] = i;
  }
  std::vector<std::unique_ptr<AbstractInputBatch>> batches;
  batches.push_back(CreateInputBatchFromSamples({skewed_ids, {}, {}, {}}));

  TF_ASSERT_OK_AND_ASSIGN(PreprocessSparseDenseMatmulOutput output,
                       PreprocessSparseDenseMatmulInput(
                           absl::MakeSpan(batches), stacked_tables, options));
  EXPECT_EQ(output.stats.dropped_id_count.at("megacore_table"), 0);
  EXPECT_THAT(absl::MakeConstSpan(
                  output.lhs_embedding_ids.at("megacore_table").data(), 32),
              ElementsAreArray(expected_emb_ids));
}

TEST(MegacoreCsrTest, DeviceMinibatchingDropsIdsOnAggregateAlignedIdOverflow) {
  // 2 devices * 2 SCs/device = 4 global SCs, hbm_word_size_in_4b = 8:
  // max_ids_per_partition = 3 =>
  //   max_aligned_ids = 2 * RoundUpTo(3 * 2^2, 8) = 32,
  // max_unique_ids_per_partition = 1 =>
  //   max_aligned_unique_ids = 2 * RoundUpTo(1 * 2^2, 8) = 16.
  // 17 on device 0 + 15 on device 1 have unaligned sum 32 <= 32, but aligned
  // sum 24 + 16 = 40 > 32 (aligned unique IDs = 8 + 8 = 16 <= 16).
  const absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>>
      stacked_tables(
          {{"megacore_table",
            {FeatureMetadataInStack(
                /*name=*/"feature_0", /*feature_index=*/0,
                /*max_ids_per_partition=*/3, /*max_unique_ids_per_partition=*/1,
                /*row_offset=*/0, /*col_offset=*/0, /*col_shift=*/0,
                /*batch_size=*/36,
                /*suggested_coo_buffer_size_per_device=*/128, RowCombiner::kSum,
                /*max_col_id=*/99, /*enable_megacore_csr=*/true)}}});
  const PreprocessSparseDenseMatmulInputOptions options{
      .local_device_count = 1,
      .global_device_count = 2,
      .num_sc_per_device = 2,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
      .allow_id_dropping = true,
      .minibatching_mode = MinibatchingMode::kDevice,
  };
  std::vector<std::vector<int64_t>> overflow_samples(36);
  for (int i = 0; i < 17; ++i) overflow_samples[i] = {0};
  for (int i = 17; i < 32; ++i) overflow_samples[i] = {2};
  std::vector<std::unique_ptr<AbstractInputBatch>> batches;
  batches.push_back(CreateInputBatchFromSamples(overflow_samples));

  TF_ASSERT_OK_AND_ASSIGN(PreprocessSparseDenseMatmulOutput output,
                       PreprocessSparseDenseMatmulInput(
                           absl::MakeSpan(batches), stacked_tables, options));
  EXPECT_EQ(output.stats.dropped_id_count.at("megacore_table"), 7);
  const MatrixXi& row_pointers = output.lhs_row_pointers.at("megacore_table");
  EXPECT_THAT(absl::MakeConstSpan(row_pointers.data(), row_pointers.size()),
              ElementsAreArray({17, 32, 32, 32, 32, 32, 32, 32}));
}

TEST(MegacoreCsrTest, DeviceMinibatchingDiesOnAggregateAlignedIdOverflow) {
  // 17 on device 0 + 15 on device 1 have unaligned sum 32 <= 32, but aligned
  // sum 24 + 16 = 40 > 32.
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  const absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>>
      stacked_tables(
          {{"megacore_table",
            {FeatureMetadataInStack(
                /*name=*/"feature_0", /*feature_index=*/0,
                /*max_ids_per_partition=*/3, /*max_unique_ids_per_partition=*/1,
                /*row_offset=*/0, /*col_offset=*/0, /*col_shift=*/0,
                /*batch_size=*/36,
                /*suggested_coo_buffer_size_per_device=*/128, RowCombiner::kSum,
                /*max_col_id=*/99, /*enable_megacore_csr=*/true)}}});
  const PreprocessSparseDenseMatmulInputOptions options{
      .local_device_count = 1,
      .global_device_count = 2,
      .num_sc_per_device = 2,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
      .allow_id_dropping = false,
      .minibatching_mode = MinibatchingMode::kDevice,
  };
  std::vector<std::vector<int64_t>> overflow_samples(36);
  for (int i = 0; i < 17; ++i) overflow_samples[i] = {0};
  for (int i = 17; i < 32; ++i) overflow_samples[i] = {2};
  std::vector<std::unique_ptr<AbstractInputBatch>> batches;
  batches.push_back(CreateInputBatchFromSamples(overflow_samples));

  EXPECT_DEATH(
      PreprocessSparseDenseMatmulInput(absl::MakeSpan(batches), stacked_tables,
                                       options)
          .IgnoreError(),
      "Observed aligned ids per device: 40 for table: megacore_table is "
      "greater than the set aligned ids per device: 32");
}

TEST(MegacoreCsrTest,
     DeviceMinibatchingDropsIdsOnAggregateAlignedUniqueIdOverflow) {
  // 2 devices * 2 SCs/device = 4 global SCs, hbm_word_size_in_4b = 8:
  // max_ids_per_partition = 8 => max_aligned_ids = 2 * RoundUpTo(32, 8) = 64
  // max_unique_ids_per_partition = 4 =>
  //   max_aligned_unique_ids = 2 * RoundUpTo(16, 8) = 32.
  // 25 on device 0 + 1 on device 1 have unaligned sum 26 <= 32, but aligned sum
  // 32 + 8 = 40 > 32 (aligned IDs = 40 <= 64).
  const absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>>
      stacked_tables(
          {{"megacore_table",
            {FeatureMetadataInStack(
                /*name=*/"feature_0", /*feature_index=*/0,
                /*max_ids_per_partition=*/8, /*max_unique_ids_per_partition=*/4,
                /*row_offset=*/0, /*col_offset=*/0, /*col_shift=*/0,
                /*batch_size=*/4,
                /*suggested_coo_buffer_size_per_device=*/128, RowCombiner::kSum,
                /*max_col_id=*/99, /*enable_megacore_csr=*/true)}}});
  const PreprocessSparseDenseMatmulInputOptions options{
      .local_device_count = 1,
      .global_device_count = 2,
      .num_sc_per_device = 2,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
      .allow_id_dropping = true,
      .minibatching_mode = MinibatchingMode::kDevice,
  };
  std::vector<int64_t> unique_overflow_ids(26);
  std::vector<int> expected_emb_ids(25);
  for (int i = 0; i < 25; ++i) {
    unique_overflow_ids[i] = i * 4;
    expected_emb_ids[i] = i;
  }
  unique_overflow_ids[25] = 2;
  std::vector<std::unique_ptr<AbstractInputBatch>> batches;
  batches.push_back(
      CreateInputBatchFromSamples({unique_overflow_ids, {}, {}, {}}));

  TF_ASSERT_OK_AND_ASSIGN(PreprocessSparseDenseMatmulOutput output,
                       PreprocessSparseDenseMatmulInput(
                           absl::MakeSpan(batches), stacked_tables, options));
  EXPECT_EQ(output.stats.dropped_id_count.at("megacore_table"), 1);
  const MatrixXi& row_pointers = output.lhs_row_pointers.at("megacore_table");
  EXPECT_THAT(absl::MakeConstSpan(row_pointers.data(), row_pointers.size()),
              ElementsAreArray({25, 32, 32, 32, 32, 32, 32, 32}));
  EXPECT_THAT(absl::MakeConstSpan(
                  output.lhs_embedding_ids.at("megacore_table").data(), 25),
              ElementsAreArray(expected_emb_ids));
}

TEST(MegacoreCsrTest,
     DeviceMinibatchingDiesOnAggregateAlignedUniqueIdOverflow) {
  // 25 on device 0 + 1 on device 1 have unaligned sum 26 <= 32, but aligned sum
  // 32 + 8 = 40 > 32.
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  const absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>>
      stacked_tables(
          {{"megacore_table",
            {FeatureMetadataInStack(
                /*name=*/"feature_0", /*feature_index=*/0,
                /*max_ids_per_partition=*/8, /*max_unique_ids_per_partition=*/4,
                /*row_offset=*/0, /*col_offset=*/0, /*col_shift=*/0,
                /*batch_size=*/4,
                /*suggested_coo_buffer_size_per_device=*/128, RowCombiner::kSum,
                /*max_col_id=*/99, /*enable_megacore_csr=*/true)}}});
  const PreprocessSparseDenseMatmulInputOptions options{
      .local_device_count = 1,
      .global_device_count = 2,
      .num_sc_per_device = 2,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
      .allow_id_dropping = false,
      .minibatching_mode = MinibatchingMode::kDevice,
  };
  std::vector<int64_t> unique_overflow_ids(26);
  for (int i = 0; i < 25; ++i) unique_overflow_ids[i] = i * 4;
  unique_overflow_ids[25] = 2;
  std::vector<std::unique_ptr<AbstractInputBatch>> batches;
  batches.push_back(
      CreateInputBatchFromSamples({unique_overflow_ids, {}, {}, {}}));

  EXPECT_DEATH(
      PreprocessSparseDenseMatmulInput(absl::MakeSpan(batches), stacked_tables,
                                       options)
          .IgnoreError(),
      "Observed aligned unique ids per device: 40 for table: megacore_table is "
      "greater than the set aligned unique ids per device: 32");
}

struct Int64CooCombinerCase {
  std::string test_name;
  RowCombiner combiner;
  float expected_two_id_gain;
};

class Int64InputBatchCombinerTest
    : public ::testing::TestWithParam<Int64CooCombinerCase> {};

TEST_P(Int64InputBatchCombinerTest, Extracts64BitCooWithShiftAndOffset) {
  const Int64CooCombinerCase& tc = GetParam();
  const int64_t col_offset = 4'000'000'000LL;  // Multiple of num_scs = 4.
  const KeyLayout<int64_t> key_layout64 =
      KeyLayout<int64_t>::Make(/*num_scs_bit=*/2,
                               /*max_local_emb_id=*/2'249'999'999LL);
  auto batch =
      CreateInputBatchFromSamples({{0, 4'999'999'999LL}, {8}, {}, {}});

  const AbstractInputBatch::ExtractCooTensorsOptions options{
      .slice_start = 0,
      .slice_end = 4,
      .row_offset = 0,
      .col_offset = col_offset,
      .col_shift = 1,
      .num_sc_per_device = 4,
      .num_scs = 4,
      .combiner = tc.combiner,
      .max_embedding_id = 4'999'999'999LL,
  };
  ExtractedCooTensorsPerSparseCoreT<int64_t> coo(
      /*batch_size_per_sc=*/4, /*has_variable_weights=*/false, tc.combiner,
      key_layout64);
  batch->ExtractCooTensorsInto<int64_t>(options, coo);

  const std::vector<CooFormatT<int64_t>> extracted = coo.ToCooVector();
  ASSERT_EQ(extracted.size(), 3);
  // Sample 0, ID 0 -> shard (0 + 1) % 4 = 1, local 0 + col_offset.
  EXPECT_EQ(extracted[0].row_id, 0);
  EXPECT_EQ(extracted[0].col_id, col_offset + 1);
  EXPECT_FLOAT_EQ(extracted[0].gain, tc.expected_two_id_gain);
  // Sample 0, ID 4'999'999'999 -> shard (3 + 1) % 4 = 0,
  // local (4'999'999'999 & ~3) + col_offset = 4'999'999'996 + col_offset.
  EXPECT_EQ(extracted[1].row_id, 0);
  EXPECT_EQ(extracted[1].col_id, col_offset + 4'999'999'996LL);
  EXPECT_FLOAT_EQ(extracted[1].gain, tc.expected_two_id_gain);
  // Sample 1, ID 8 -> shard (0 + 1) % 4 = 1, local 8 + col_offset.
  EXPECT_EQ(extracted[2].row_id, 1);
  EXPECT_EQ(extracted[2].col_id, col_offset + 9);
  EXPECT_FLOAT_EQ(extracted[2].gain, 1.0f);
}

INSTANTIATE_TEST_SUITE_P(
    Int64InputBatchCombiners, Int64InputBatchCombinerTest,
    ::testing::Values(
        Int64CooCombinerCase{"Sum", RowCombiner::kSum, 1.0f},
        Int64CooCombinerCase{"Mean", RowCombiner::kMean, 0.5f},
        Int64CooCombinerCase{"Sqrtn", RowCombiner::kSqrtn,
                             1.0f / std::sqrt(2.0f)}),
    [](const ::testing::TestParamInfo<Int64InputBatchCombinerTest::ParamType>&
           info) { return info.param.test_name; });

TEST(Int64InputBatchTest, IsMaxColIdSpecifiedHandlesNulloptAndLegacySentinel) {
  EXPECT_FALSE(IsMaxColIdSpecified(std::nullopt));
  EXPECT_FALSE(IsMaxColIdSpecified(std::numeric_limits<int32_t>::max()));
  EXPECT_TRUE(IsMaxColIdSpecified(0));
  EXPECT_TRUE(IsMaxColIdSpecified(1'249'999'999LL));
  EXPECT_TRUE(
      IsMaxColIdSpecified(int64_t{std::numeric_limits<int32_t>::max()} + 1));
}

TEST(Int64LargeVocabTest, SingleTable5BillionVocabProducesLocalInt32Ids) {
  // 1 device, 4 SparseCores => 4 global SparseCores.
  // 5B vocabulary => 1,250,000,000 rows per SparseCore (max_col_id = 1.25B-1).
  PreprocessSparseDenseMatmulInputOptions options{
      .local_device_count = 1,
      .global_device_count = 1,
      .num_sc_per_device = 4,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
      .sharding_strategy = ShardingStrategy::kMod,
      .allow_id_dropping = false,
  };

  // Sample 0 (local SC 0, in_sc_sample 0):
  //   - 0 -> global_sc 0, local_emb_id 0, gain 1.0
  //   - 4,999,999,999 (twice) -> global_sc 3, local_emb_id 1,249,999,999,
  //     deduplicated gain 2.0
  // Sample 1 (local SC 1, in_sc_sample 0):
  //   - 3,000,000,001 -> global_sc 1, local_emb_id 750,000,000, gain 1.0
  // Sample 2 (local SC 2, in_sc_sample 0):
  //   - 4,294,967,298 ((1LL << 32) + 2) -> global_sc 2,
  //     local_emb_id 1,073,741,824, gain 1.0
  // Sample 3 (local SC 3, in_sc_sample 0): empty.
  std::vector<std::unique_ptr<AbstractInputBatch>> input_batches;
  input_batches.push_back(CreateInputBatchFromSamples({
      {0, 4'999'999'999LL, 4'999'999'999LL},
      {3'000'000'001LL},
      {(1LL << 32) + 2},
      {},
  }));

  absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>>
      stacked_tables({{"table_5b",
                       {FeatureMetadataInStack(
                           /*name=*/"feature_0", /*feature_index=*/0,
                           /*max_ids_per_partition=*/8,
                           /*max_unique_ids_per_partition=*/8,
                           /*row_offset=*/0, /*col_offset=*/0,
                           /*col_shift=*/0, /*batch_size=*/4,
                           /*suggested_coo_buffer_size_per_device=*/128,
                           RowCombiner::kSum,
                           /*max_col_id=*/1'249'999'999LL)}}});

  TF_ASSERT_OK_AND_ASSIGN(
      PreprocessSparseDenseMatmulOutput output,
      PreprocessSparseDenseMatmulInput(absl::MakeSpan(input_batches),
                                       stacked_tables, options));

  const MatrixXi& row_pointers = output.lhs_row_pointers.at("table_5b");
  const MatrixXi& embedding_ids = output.lhs_embedding_ids.at("table_5b");
  const MatrixXi& sample_ids = output.lhs_sample_ids.at("table_5b");
  const MatrixXf& gains = output.lhs_gains.at("table_5b");

  // 32 ints per SC segment (128 / 4).
  // Local SC 0: partition 0 ends at 1, partition 1 at 8, partition 2 at 8,
  //             partition 3 ends at 9 (padded to 16).
  // Local SC 1: partition 0 at 0, partition 1 ends at 1 (padded to 8).
  // Local SC 2: partition 0 at 0, partition 1 at 0, partition 2 ends at 1.
  // Local SC 3: all partitions empty (0).
  EXPECT_THAT(
      absl::MakeConstSpan(row_pointers.data(), row_pointers.size()),
      ElementsAreArray({1, 8, 8, 9, 16, 16, 16, 16,  //
                        0, 1, 8, 8, 8,  8,  8,  8,   //
                        0, 0, 1, 8, 8,  8,  8,  8,   //
                        0, 0, 0, 0, 0,  0,  0,  0}));

  EXPECT_EQ(embedding_ids(0, 0), 0);
  EXPECT_EQ(sample_ids(0, 0), 0);
  EXPECT_FLOAT_EQ(gains(0, 0), 1.0f);

  EXPECT_EQ(embedding_ids(0, 8), 1'249'999'999);
  EXPECT_EQ(sample_ids(0, 8), 0);
  EXPECT_FLOAT_EQ(gains(0, 8), 2.0f);

  EXPECT_EQ(embedding_ids(0, 32), 750'000'000);
  EXPECT_EQ(sample_ids(0, 32), 0);
  EXPECT_FLOAT_EQ(gains(0, 32), 1.0f);

  EXPECT_EQ(embedding_ids(0, 64), 1 << 30);
  EXPECT_EQ(sample_ids(0, 64), 0);
  EXPECT_FLOAT_EQ(gains(0, 64), 1.0f);
}

TEST(Int64LargeVocabTest,
     StackedTablesExceedingUint32DeduplicateWithoutLow32BitAliasing) {
  PreprocessSparseDenseMatmulInputOptions options{
      .local_device_count = 1,
      .global_device_count = 1,
      .num_sc_per_device = 4,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
      .sharding_strategy = ShardingStrategy::kMod,
      .allow_id_dropping = false,
  };

  // Feature 0 sample 0 contains ID 100 and (1LL << 32) + 100 (twice).
  // Both map to global_sc 0 and have identical low 32 bits (100), so any
  // 32-bit truncation in key generation or deduplication would falsely merge
  // them.
  // Feature 1 has col_offset = 4,000,000,000 and col_shift = 1; ID 3 shifts to
  // (3 + 1) % 4 = 0, producing global col_id 4,000,000,000 -> global_sc 0,
  // local_emb_id 1,000,000,000, in_sc_sample_id 1.
  std::vector<std::unique_ptr<AbstractInputBatch>> input_batches;
  input_batches.push_back(CreateInputBatchFromSamples({
      {100, (1LL << 32) + 100, (1LL << 32) + 100},
      {},
      {},
      {},
  }));
  input_batches.push_back(CreateInputBatchFromSamples({
      {3},
      {},
      {},
      {},
  }));

  absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>>
      stacked_tables(
          {{"stacked_6b",
            {FeatureMetadataInStack(
                 /*name=*/"feature_0", /*feature_index=*/0,
                 /*max_ids_per_partition=*/8,
                 /*max_unique_ids_per_partition=*/8,
                 /*row_offset=*/0, /*col_offset=*/0,
                 /*col_shift=*/0, /*batch_size=*/4,
                 /*suggested_coo_buffer_size_per_device=*/128,
                 RowCombiner::kSum,
                 /*max_col_id=*/1'499'999'999LL),
             FeatureMetadataInStack(
                 /*name=*/"feature_1", /*feature_index=*/1,
                 /*max_ids_per_partition=*/8,
                 /*max_unique_ids_per_partition=*/8,
                 /*row_offset=*/4, /*col_offset=*/4'000'000'000LL,
                 /*col_shift=*/1, /*batch_size=*/4,
                 /*suggested_coo_buffer_size_per_device=*/128,
                 RowCombiner::kSum,
                 /*max_col_id=*/1'499'999'999LL)}}});

  TF_ASSERT_OK_AND_ASSIGN(
      PreprocessSparseDenseMatmulOutput output,
      PreprocessSparseDenseMatmulInput(absl::MakeSpan(input_batches),
                                       stacked_tables, options));

  const MatrixXi& row_pointers = output.lhs_row_pointers.at("stacked_6b");
  const MatrixXi& embedding_ids = output.lhs_embedding_ids.at("stacked_6b");
  const MatrixXi& sample_ids = output.lhs_sample_ids.at("stacked_6b");
  const MatrixXf& gains = output.lhs_gains.at("stacked_6b");

  // Local SC 0 partition 0 holds 3 sorted entries:
  //   1) col_id = 100              -> local_emb_id = 25, sample 0, gain 1.0
  //   2) col_id = 4,000,000,000    -> local_emb_id = 1,000,000,000, sample 1,
  //                                   gain 1.0
  //   3) col_id = (1LL << 32)+100  -> local_emb_id = (1 << 30) + 25, sample 0,
  //                                   gain 2.0
  ASSERT_EQ(row_pointers(0, 0), 3);
  EXPECT_THAT(absl::MakeConstSpan(embedding_ids.data(), 3),
              ElementsAre(25, 1'000'000'000, (1 << 30) + 25));
  EXPECT_THAT(absl::MakeConstSpan(sample_ids.data(), 3), ElementsAre(0, 1, 0));
  EXPECT_THAT(absl::MakeConstSpan(gains.data(), 3),
              ElementsAre(1.0f, 1.0f, 2.0f));
}

struct Int64CombinerGainCase {
  std::string test_name;
  RowCombiner combiner;
  float expected_first_gain;
  float expected_second_gain;
};

class Int64LargeVocabCombinerTest
    : public ::testing::TestWithParam<
          std::tuple<Int64CombinerGainCase, MinibatchingMode>> {};

TEST_P(Int64LargeVocabCombinerTest, CombinersWithUniformWeights) {
  const auto& [tc, minibatching_mode] = GetParam();
  PreprocessSparseDenseMatmulInputOptions options{
      .local_device_count = 1,
      .global_device_count = 1,
      .num_sc_per_device = 4,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
      .sharding_strategy = ShardingStrategy::kMod,
      .allow_id_dropping = false,
      .minibatching_mode = minibatching_mode,
  };

  std::vector<std::unique_ptr<AbstractInputBatch>> input_batches;
  input_batches.push_back(CreateInputBatchFromSamples(
      {{4'800'000'000LL, 4'800'000'000LL, 4'800'000'004LL}, {}, {}, {}}));

  absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>>
      stacked_tables({{"table_5b",
                       {FeatureMetadataInStack(
                           /*name=*/"feature_0", /*feature_index=*/0,
                           /*max_ids_per_partition=*/8,
                           /*max_unique_ids_per_partition=*/8,
                           /*row_offset=*/0, /*col_offset=*/0,
                           /*col_shift=*/0, /*batch_size=*/4,
                           /*suggested_coo_buffer_size_per_device=*/128,
                           tc.combiner,
                           /*max_col_id=*/1'249'999'999LL)}}});

  TF_ASSERT_OK_AND_ASSIGN(
      PreprocessSparseDenseMatmulOutput output,
      PreprocessSparseDenseMatmulInput(absl::MakeSpan(input_batches),
                                       stacked_tables, options));

  EXPECT_EQ(output.num_minibatches, 1);
  ASSERT_EQ(output.lhs_row_pointers.at("table_5b")(0, 0), 2);
  EXPECT_THAT(
      absl::MakeConstSpan(output.lhs_embedding_ids.at("table_5b").data(), 2),
      ElementsAre(1'200'000'000, 1'200'000'001));
  EXPECT_NEAR(output.lhs_gains.at("table_5b")(0, 0), tc.expected_first_gain,
              1e-6f);
  EXPECT_NEAR(output.lhs_gains.at("table_5b")(0, 1), tc.expected_second_gain,
              1e-6f);
}

INSTANTIATE_TEST_SUITE_P(
    Int64LargeVocabCombiners, Int64LargeVocabCombinerTest,
    ::testing::Combine(
        ::testing::Values(
            Int64CombinerGainCase{"Sum", RowCombiner::kSum, 2.0f, 1.0f},
            Int64CombinerGainCase{"Mean", RowCombiner::kMean, 2.0f / 3.0f,
                                  1.0f / 3.0f},
            Int64CombinerGainCase{"Sqrtn", RowCombiner::kSqrtn,
                                  2.0f / std::sqrt(3.0f),
                                  1.0f / std::sqrt(3.0f)}),
        ::testing::Values(MinibatchingMode::kDisabled,
                          MinibatchingMode::kHost,
                          MinibatchingMode::kDevice)),
    [](const ::testing::TestParamInfo<Int64LargeVocabCombinerTest::ParamType>&
           info) {
      const auto& tc = std::get<0>(info.param);
      const MinibatchingMode mode = std::get<1>(info.param);
      std::string mode_suffix;
      switch (mode) {
        case MinibatchingMode::kDisabled:
          mode_suffix = "Disabled";
          break;
        case MinibatchingMode::kHost:
          mode_suffix = "Host";
          break;
        case MinibatchingMode::kDevice:
          mode_suffix = "Device";
          break;
      }
      return absl::StrCat(tc.test_name, mode_suffix);
    });

TEST(Int64LargeVocabTest, HostAndDeviceMinibatchingSupport64BitColIds) {
  // 1 device, 2 SparseCores => max_col_id = 2,000,000,000 (4B+2 global rows).
  // Sample 0 has 4 distinct >3B IDs all mapping to SC 0, exceeding
  // max_ids_per_partition = 2 under host minibatching.
  std::vector<std::unique_ptr<AbstractInputBatch>> host_batches;
  host_batches.push_back(CreateInputBatchFromSamples({
      {3'000'000'000LL, 3'000'000'002LL, 3'000'000'004LL, 3'000'000'006LL},
      {},
  }));

  const auto hash_fn_64 = [](int64_t col_id) -> int32_t {
    return static_cast<int32_t>(((col_id - 3'000'000'000LL) / 2) * 16);
  };
  PreprocessSparseDenseMatmulInputOptions host_options{
      .local_device_count = 1,
      .global_device_count = 1,
      .num_sc_per_device = 2,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
      .sharding_strategy = ShardingStrategy::kMod,
      .allow_id_dropping = false,
      .minibatching_mode = MinibatchingMode::kHost,
      .minibatching_bucketing_hash_fn_64 = hash_fn_64,
  };

  absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>>
      host_tables({{"table_4b",
                    {FeatureMetadataInStack(
                        /*name=*/"feature_0", /*feature_index=*/0,
                        /*max_ids_per_partition=*/2,
                        /*max_unique_ids_per_partition=*/2,
                        /*row_offset=*/0, /*col_offset=*/0,
                        /*col_shift=*/0, /*batch_size=*/2,
                        /*suggested_coo_buffer_size_per_device=*/std::nullopt,
                        RowCombiner::kSum,
                        /*max_col_id=*/2'000'000'000LL)}}});

  TF_ASSERT_OK_AND_ASSIGN(
      PreprocessSparseDenseMatmulOutput host_output,
      PreprocessSparseDenseMatmulInput(absl::MakeSpan(host_batches),
                                       host_tables, host_options));
  EXPECT_GT(host_output.num_minibatches, 1);
  EXPECT_EQ(host_output.stats.dropped_id_count.at("table_4b"), 0);

  // Device minibatching: keep partition limits >= observed IDs to avoid
  // consuming the process-wide LOG_EVERY_N_SEC rate-limit token.
  std::vector<std::unique_ptr<AbstractInputBatch>> device_batches;
  device_batches.push_back(CreateInputBatchFromSamples({
      {3'000'000'000LL, 3'000'000'002LL},
      {3'000'000'001LL},
  }));
  PreprocessSparseDenseMatmulInputOptions device_options{
      .local_device_count = 1,
      .global_device_count = 1,
      .num_sc_per_device = 2,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
      .sharding_strategy = ShardingStrategy::kMod,
      .allow_id_dropping = false,
      .minibatching_mode = MinibatchingMode::kDevice,
  };
  absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>>
      device_tables({{"table_4b",
                      {FeatureMetadataInStack(
                          /*name=*/"feature_0", /*feature_index=*/0,
                          /*max_ids_per_partition=*/16,
                          /*max_unique_ids_per_partition=*/16,
                          /*row_offset=*/0, /*col_offset=*/0,
                          /*col_shift=*/0, /*batch_size=*/2,
                          /*suggested_coo_buffer_size_per_device=*/128,
                          RowCombiner::kSum,
                          /*max_col_id=*/2'000'000'000LL)}}});

  TF_ASSERT_OK_AND_ASSIGN(
      PreprocessSparseDenseMatmulOutput device_output,
      PreprocessSparseDenseMatmulInput(absl::MakeSpan(device_batches),
                                       device_tables, device_options));
  EXPECT_EQ(device_output.num_minibatches, 1);
  EXPECT_THAT(
      absl::MakeConstSpan(device_output.lhs_embedding_ids.at("table_4b").data(),
                          2),
      ElementsAre(1'500'000'000, 1'500'000'001));
}

TEST(Int64LargeVocabTest,
     MegacoreCsrSupports5BillionGlobalVocabWhenChipVocabFitsInt32) {
  // 4 global devices * 2 SCs/device = 8 global SCs.
  // 5B global vocab => rows_per_sc = 625,000,000 (max_col_id = 624,999,999),
  // chip vocab = 1,250,000,000 <= INT32_MAX.
  PreprocessSparseDenseMatmulInputOptions options{
      .local_device_count = 1,
      .global_device_count = 4,
      .num_sc_per_device = 2,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
      .sharding_strategy = ShardingStrategy::kMod,
      .allow_id_dropping = false,
      .minibatching_mode = MinibatchingMode::kDevice,
  };

  // Sample 0:
  //   - 0 -> global_sc 0 (device 0, dest_sc 0), row_in_sc 0, lin_id = 0
  //   - 4,999,999,999 -> global_sc 7 (device 3, dest_sc 1),
  //     row_in_sc 624,999,999, lin_id = 1 * 625,000,000 + 624,999,999 =
  //     1,249,999,999.
  std::vector<std::unique_ptr<AbstractInputBatch>> input_batches;
  input_batches.push_back(CreateInputBatchFromSamples({
      {0, 4'999'999'999LL},
      {},
  }));

  absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>>
      stacked_tables({{"megacore_5b",
                       {FeatureMetadataInStack(
                           /*name=*/"feature_0", /*feature_index=*/0,
                           /*max_ids_per_partition=*/16,
                           /*max_unique_ids_per_partition=*/16,
                           /*row_offset=*/0, /*col_offset=*/0,
                           /*col_shift=*/0, /*batch_size=*/2,
                           /*suggested_coo_buffer_size_per_device=*/128,
                           RowCombiner::kSum,
                           /*max_col_id=*/624'999'999LL,
                           /*enable_megacore_csr=*/true)}}});

  TF_ASSERT_OK_AND_ASSIGN(
      PreprocessSparseDenseMatmulOutput output,
      PreprocessSparseDenseMatmulInput(absl::MakeSpan(input_batches),
                                       stacked_tables, options));

  const MatrixXi& row_pointers = output.lhs_row_pointers.at("megacore_5b");
  const MatrixXi& embedding_ids = output.lhs_embedding_ids.at("megacore_5b");
  const MatrixXi& sample_ids = output.lhs_sample_ids.at("megacore_5b");
  const MatrixXf& gains = output.lhs_gains.at("megacore_5b");

  // 4 destination devices (padded to 8 row_pointers).
  // Device 0: [0, 1) -> aligned to 8.
  // Device 1: [8, 8).
  // Device 2: [8, 8).
  // Device 3: [8, 9) -> aligned to 16.
  EXPECT_THAT(absl::MakeConstSpan(row_pointers.data(), 8),
              ElementsAre(1, 8, 8, 9, 16, 16, 16, 16));
  EXPECT_EQ(embedding_ids(0, 0), 0);
  EXPECT_EQ(sample_ids(0, 0), 0);
  EXPECT_FLOAT_EQ(gains(0, 0), 1.0f);

  EXPECT_EQ(embedding_ids(0, 8), 1'249'999'999);
  EXPECT_EQ(sample_ids(0, 8), 0);
  EXPECT_FLOAT_EQ(gains(0, 8), 1.0f);
}

TEST(Int64LargeVocabTest, TreatsInt32MaxSentinelAsUnspecifiedMaxColId) {
  std::vector<std::unique_ptr<AbstractInputBatch>> batches;
  batches.push_back(CreateInputBatchFromSamples({{0}, {}, {}, {}}));
  const PreprocessSparseDenseMatmulInputOptions options{
      .local_device_count = 1,
      .global_device_count = 1,
      .num_sc_per_device = 4,
      .sc_simd_width = 8,
      .hbm_word_size_in_4b = 8,
      .sharding_strategy = ShardingStrategy::kMod,
      .allow_id_dropping = true,
  };
  absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>> tables(
      {{"t",
        {FeatureMetadataInStack(
            "f0", 0, 8, 8, 0, 0, 0, 4, 64, RowCombiner::kSum,
            /*max_col_id=*/std::numeric_limits<int32_t>::max())}}});

  EXPECT_THAT(PreprocessSparseDenseMatmulInput(absl::MakeSpan(batches), tables,
                                               options),
              IsOk());
}

struct InvalidInt64ConfigCase {
  std::string test_name;
  PreprocessSparseDenseMatmulInputOptions options;
  int num_samples;
  FeatureMetadataInStack feature_metadata;
  std::string expected_error_substr;
};

class InvalidInt64ConfigTest
    : public ::testing::TestWithParam<InvalidInt64ConfigCase> {};

TEST_P(InvalidInt64ConfigTest, RejectsInvalid64BitConfiguration) {
  const InvalidInt64ConfigCase& tc = GetParam();
  std::vector<std::vector<int64_t>> samples(tc.num_samples);
  samples[0] = {0};
  std::vector<std::unique_ptr<AbstractInputBatch>> batches;
  batches.push_back(CreateInputBatchFromSamples(samples));
  absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>> tables(
      {{"t", {tc.feature_metadata}}});

  EXPECT_THAT(PreprocessSparseDenseMatmulInput(absl::MakeSpan(batches), tables,
                                               tc.options),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr(tc.expected_error_substr)));
}

INSTANTIATE_TEST_SUITE_P(
    InvalidInt64Configurations, InvalidInt64ConfigTest,
    ::testing::Values(
        InvalidInt64ConfigCase{
            "MaxColIdAboveInt32Max",
            PreprocessSparseDenseMatmulInputOptions{
                .local_device_count = 1,
                .global_device_count = 1,
                .num_sc_per_device = 4,
                .sc_simd_width = 8,
                .hbm_word_size_in_4b = 8,
            },
            /*num_samples=*/4,
            FeatureMetadataInStack(
                "f0", 0, 8, 8, 0, 0, 0, 4, 64, RowCombiner::kSum,
                /*max_col_id=*/int64_t{std::numeric_limits<int32_t>::max()} +
                    1),
            "Per-SparseCore shard vocabulary size"},
        InvalidInt64ConfigCase{
            "MaxColIdInt64Max",
            PreprocessSparseDenseMatmulInputOptions{
                .local_device_count = 1,
                .global_device_count = 1,
                .num_sc_per_device = 4,
                .sc_simd_width = 8,
                .hbm_word_size_in_4b = 8,
            },
            /*num_samples=*/4,
            FeatureMetadataInStack(
                "f0", 0, 8, 8, 0, 0, 0, 4, 64, RowCombiner::kSum,
                /*max_col_id=*/std::numeric_limits<int64_t>::max()),
            "Per-SparseCore shard vocabulary size"},
        InvalidInt64ConfigCase{
            "ColOffsetNotMultipleOfNumScs",
            PreprocessSparseDenseMatmulInputOptions{
                .local_device_count = 1,
                .global_device_count = 1,
                .num_sc_per_device = 4,
                .sc_simd_width = 8,
                .hbm_word_size_in_4b = 8,
            },
            /*num_samples=*/4,
            FeatureMetadataInStack("f0", 0, 8, 8, 0, /*col_offset=*/3, 0, 4, 64,
                                   RowCombiner::kSum, /*max_col_id=*/100),
            "must be a multiple of num_scs"},
        InvalidInt64ConfigCase{
            "PerScColOffsetOverflowsInt32",
            PreprocessSparseDenseMatmulInputOptions{
                .local_device_count = 1,
                .global_device_count = 1,
                .num_sc_per_device = 4,
                .sc_simd_width = 8,
                .hbm_word_size_in_4b = 8,
            },
            /*num_samples=*/4,
            FeatureMetadataInStack(
                "f0", 0, 8, 8, 0,
                /*col_offset=*/int64_t{std::numeric_limits<int32_t>::max()} * 4,
                0, 4, 64, RowCombiner::kSum, /*max_col_id=*/100),
            "Per-SparseCore column offset"},
        InvalidInt64ConfigCase{
            "MegacorePerDeviceVocabExceedsInt32",
            PreprocessSparseDenseMatmulInputOptions{
                .local_device_count = 1,
                .global_device_count = 2,
                .num_sc_per_device = 2,
                .sc_simd_width = 8,
                .hbm_word_size_in_4b = 8,
                .minibatching_mode = MinibatchingMode::kDevice,
            },
            /*num_samples=*/2,
            FeatureMetadataInStack("f0", 0, 16, 16, 0, 0, 0, 2, 64,
                                   RowCombiner::kSum,
                                   /*max_col_id=*/1'249'999'999LL,
                                   /*enable_megacore_csr=*/true),
            "Per-device Megacore vocabulary size"},
        InvalidInt64ConfigCase{
            "SortingKey58BitsExhausted",
            PreprocessSparseDenseMatmulInputOptions{
                .local_device_count = 1,
                .global_device_count = 1 << 26,
                .num_sc_per_device = 2,
                .sc_simd_width = 8,
                .hbm_word_size_in_4b = 8,
            },
            /*num_samples=*/2,
            FeatureMetadataInStack(
                "f0", 0, 8, 8, 0, 0, 0, 2, 64, RowCombiner::kSum,
                /*max_col_id=*/std::numeric_limits<int32_t>::max() - 1),
            "leaving no bits for batch/COO indexing"},
        InvalidInt64ConfigCase{
            "UniformWeightRowIdExceedsKeyBits",
            PreprocessSparseDenseMatmulInputOptions{
                .local_device_count = 1,
                .global_device_count = 1 << 24,
                .num_sc_per_device = 2,
                .sc_simd_width = 8,
                .hbm_word_size_in_4b = 8,
            },
            /*num_samples=*/6,
            FeatureMetadataInStack(
                "f0", 0, 8, 8, 0, 0, 0, 6, 64, RowCombiner::kSum,
                /*max_col_id=*/std::numeric_limits<int32_t>::max() - 1),
            "exceeds the 64-bit sorting key row_id limit"},
        InvalidInt64ConfigCase{
            "PerScColOffsetExceedsMaxColId",
            PreprocessSparseDenseMatmulInputOptions{
                .local_device_count = 1,
                .global_device_count = 1,
                .num_sc_per_device = 4,
                .sc_simd_width = 8,
                .hbm_word_size_in_4b = 8,
            },
            /*num_samples=*/4,
            FeatureMetadataInStack("f0", 0, 8, 8, 0,
                                   /*col_offset=*/6'000'000'000LL, 0, 4, 64,
                                   RowCombiner::kSum,
                                   /*max_col_id=*/1'249'999'999LL),
            "exceeds max_col_id"}),
    [](const ::testing::TestParamInfo<InvalidInt64ConfigTest::ParamType>&
           info) { return info.param.test_name; });
}  // namespace
}  // namespace jax_sc_embedding
