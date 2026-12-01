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
#include <bitset>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/log/check.h"  // from @com_google_absl
#include "absl/log/log.h"  // from @com_google_absl
#include "absl/numeric/bits.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/str_join.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/blocking_counter.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "Eigen/Core"  // from @eigen_archive
#include "jax_tpu_embedding/sparsecore/lib/core/abstract_input_batch.h"
#include "jax_tpu_embedding/sparsecore/lib/core/all_reduce_interface.h"
#include "jax_tpu_embedding/sparsecore/lib/core/coo_format.h"
#include "jax_tpu_embedding/sparsecore/lib/core/input_preprocessing_util.h"
#include "jax_tpu_embedding/sparsecore/lib/core/sort_and_group_coo_tensors_impl.h"
#include "xla/tsl/concurrency/async_value.h"  // from @xla
#include "xla/tsl/concurrency/async_value_ref.h"  // from @xla
#include "xla/util.h"  // from @xla
#include "tsl/profiler/lib/traceme.h"

namespace jax_sc_embedding {

namespace {

struct FeatureSliceInfo {
  int local_device_id;
  int feature_slice_id;
  int feature_slices_per_device;
  int start_index;
  int end_index;
  int batch_size_per_slice;
};

struct FeatureSlice {
  FeatureSliceInfo info;
  const FeatureMetadataInStack* metadata;
};

void AllocateOutputCsrBuffersIfNeeded(
    MatrixXi& row_pointers, MatrixXi& embedding_ids, MatrixXi& sample_ids,
    MatrixXf& gains, const PreprocessSparseDenseMatmulInputOptions& options,
    int row_pointers_size_per_device, int coo_buffer_size_per_device) {
  row_pointers.resize(options.local_device_count, row_pointers_size_per_device);
  embedding_ids.resize(options.local_device_count, coo_buffer_size_per_device);
  sample_ids.resize(options.local_device_count, coo_buffer_size_per_device);
  gains.resize(options.local_device_count, coo_buffer_size_per_device);
}

template <typename ColIdT>
int64_t ComputeMaxEmbeddingId(const FeatureMetadataInStack& metadata,
                              int64_t num_scs) {
  int64_t max_global_col_id_for_feature;
  if (IsMaxColIdSpecified(metadata.max_col_id)) {
    max_global_col_id_for_feature = (*metadata.max_col_id + 1) * num_scs - 1;
  } else if constexpr (std::is_same_v<ColIdT, int64_t>) {
    max_global_col_id_for_feature =
        int64_t{std::numeric_limits<int32_t>::max()} * num_scs - 1;
  } else {
    max_global_col_id_for_feature = std::min<int64_t>(
        std::numeric_limits<int32_t>::max(),
        int64_t{std::numeric_limits<int32_t>::max()} * num_scs - 1);
  }
  return max_global_col_id_for_feature - metadata.col_offset;
}

// Extract the COO tensors for a single feature slice.
template <typename ColIdT>
void ExtractCooTensorsForSingleFeatureSlice(
    const FeatureMetadataInStack& metadata,
    absl::Span<const std::unique_ptr<AbstractInputBatch>> input_batches,
    const FeatureSliceInfo& slice_info,
    const PreprocessSparseDenseMatmulInputOptions& options,
    ExtractedCooTensorsPerSparseCoreT<ColIdT>& extracted_coo_tensors) {
  const int feature_index = metadata.feature_index;
  const std::unique_ptr<AbstractInputBatch>& curr_batch =
      input_batches[feature_index];

  CHECK_GT(slice_info.feature_slices_per_device, 0);
  CHECK_GT(options.global_device_count, 0);
  CHECK_GT(options.local_device_count, 0);

  const int row_offset_per_slice =
      metadata.row_offset /
      (options.global_device_count * slice_info.feature_slices_per_device);
  const int row_offset =
      slice_info.feature_slice_id * slice_info.batch_size_per_slice +
      row_offset_per_slice;
  const int64_t col_offset = metadata.col_offset;
  const int col_shift = metadata.col_shift;
  const int64_t max_embedding_id =
      ComputeMaxEmbeddingId<ColIdT>(metadata, options.GetNumScs());

  // In the case of feature stacking, we need to group all the COO tensors
  // at this stage (i.e., before the sorting later on).
  VLOG(2) << absl::StrFormat(
      "Extracting COO Tensor from feature #%d from row %d to %d "
      "(local_device_id = %d, feature_slice_id = %d, row_offset = %d, "
      "batch_size_per_slice = %d)",
      feature_index, slice_info.start_index, slice_info.end_index,
      slice_info.local_device_id, slice_info.feature_slice_id, row_offset,
      slice_info.batch_size_per_slice);
  curr_batch->ExtractCooTensorsInto(
      {
          .slice_start = slice_info.start_index,
          .slice_end = slice_info.end_index,
          .row_offset = row_offset,
          .col_offset = col_offset,
          .col_shift = col_shift,
          .num_sc_per_device = options.num_sc_per_device,
          .num_scs = options.GetNumScs(),
          .combiner = metadata.row_combiner,
          .max_embedding_id = max_embedding_id,
      },
      extracted_coo_tensors);
}

void CheckDeviceBatchSize(int batch_size_for_device, int num_sc_per_device,
                          absl::string_view stacked_table_name) {
  CHECK_EQ(batch_size_for_device % num_sc_per_device, 0) << absl::StrFormat(
      "batch_size_for_device (%d) for stacked table '%s' must be divisible by "
      "num_sc_per_device (%d).",
      batch_size_for_device, stacked_table_name, num_sc_per_device);
}

template <typename ColIdT>
KeyLayout<ColIdT> ComputeKeyLayout(
    absl::Span<const FeatureMetadataInStack> stacked_table_metadata,
    const PreprocessSparseDenseMatmulInputOptions& options) {
  const uint32_t num_sc_bits = absl::countr_zero(options.GetNumScs());
  if constexpr (std::is_same_v<ColIdT, int32_t>) {
    return KeyLayout<int32_t>::Make(num_sc_bits);
  } else {
    const int64_t num_scs = options.GetNumScs();
    int64_t max_local_emb_id = 0;
    bool any_unspecified_max_col_id = false;
    for (const auto& m : stacked_table_metadata) {
      if (IsMaxColIdSpecified(m.max_col_id)) {
        max_local_emb_id = std::max<int64_t>(max_local_emb_id, *m.max_col_id);
      } else {
        any_unspecified_max_col_id = true;
      }
      if (m.col_offset >= 0) {
        max_local_emb_id =
            std::max<int64_t>(max_local_emb_id, m.col_offset / num_scs);
      }
    }
    if (any_unspecified_max_col_id) {
      max_local_emb_id = std::numeric_limits<int32_t>::max() - 1;
    }
    return KeyLayout<int64_t>::Make(num_sc_bits, max_local_emb_id);
  }
}

template <typename ColIdT>
ExtractedCooTensorsT<ColIdT> ExtractCooTensorsForAllFeaturesPerLocalDeviceImpl(
    const absl::Span<const FeatureMetadataInStack> stacked_table_metadata,
    absl::Span<const std::unique_ptr<AbstractInputBatch>> input_batches,
    const int local_device_id,
    const PreprocessSparseDenseMatmulInputOptions& options,
    bool has_variable_weights, KeyLayout<ColIdT> key_layout) {
  // Calculate the total batch size for this device across all features.
  int batch_size_for_device = 0;
  for (const auto& feature_metadata : stacked_table_metadata) {
    batch_size_for_device +=
        input_batches[feature_metadata.feature_index]->size() /
        options.local_device_count;
  }

  // Determine the number of slices per feature based on stacking strategy.
  // With split-then-stack, each feature is split into num_sc_per_device slices.
  const int feature_slices_per_device = options.num_sc_per_device;

  CheckDeviceBatchSize(batch_size_for_device, options.num_sc_per_device,
                       stacked_table_metadata[0].name);

  CHECK_GE(batch_size_for_device,
           feature_slices_per_device * stacked_table_metadata.size())
      << "Batch size must be greater or equal to the number of "
         "features stacked together (per feature slice).";

  // Initialize COO tensor structure and calculate batch size per slice.
  ExtractedCooTensorsT<ColIdT> extracted_coo_tensors(
      options.num_sc_per_device, batch_size_for_device, has_variable_weights,
      stacked_table_metadata[0].row_combiner, key_layout);
  const int batch_size_per_slice =
      xla::CeilOfRatio(batch_size_for_device, feature_slices_per_device);

  // Precompute slice information for all features and slices.
  std::vector<FeatureSlice> feature_slices(feature_slices_per_device *
                                           stacked_table_metadata.size());

  bool exact_size_known = true;
  std::vector<int64_t> ids_per_sc(options.num_sc_per_device, 0);

  for (int feature_idx = 0; feature_idx < stacked_table_metadata.size();
       ++feature_idx) {
    const auto& feature_metadata = stacked_table_metadata[feature_idx];
    const std::unique_ptr<AbstractInputBatch>& curr_batch =
        input_batches[feature_metadata.feature_index];
    const int num_samples = curr_batch->size();
    // This division is exact as checked earlier in CheckDeviceBatchSize.
    const int num_samples_per_split =
        num_samples / (options.local_device_count * feature_slices_per_device);
    for (int feature_slice_id = 0; feature_slice_id < feature_slices_per_device;
         ++feature_slice_id) {
      const int start_index =
          (local_device_id * feature_slices_per_device + feature_slice_id) *
          num_samples_per_split;
      int end_index =
          std::min(num_samples, start_index + num_samples_per_split);

      // Store slice information in slice-major order.
      feature_slices[feature_slice_id * stacked_table_metadata.size() +
                     feature_idx] = {
          .info =
              FeatureSliceInfo{
                  .local_device_id = local_device_id,
                  .feature_slice_id = feature_slice_id,
                  .feature_slices_per_device = feature_slices_per_device,
                  .start_index = start_index,
                  .end_index = end_index,
                  .batch_size_per_slice = batch_size_per_slice},
          .metadata = &feature_metadata};

      if (exact_size_known) {
        std::optional<int64_t> ids_in_slice =
            curr_batch->GetIdsCountInSlice(start_index, end_index);
        if (ids_in_slice.has_value()) {
          ids_per_sc[feature_slice_id] += ids_in_slice.value();
        } else {
          exact_size_known = false;
        }
      }
    }
  }

  // If exact size is not known, fall back to using the total id_count per
  // feature.
  if (!exact_size_known) {
    int64_t total_ids_for_device = 0;
    for (const auto& feature_metadata : stacked_table_metadata) {
      total_ids_for_device +=
          input_batches[feature_metadata.feature_index]->id_count() /
          options.local_device_count;
    }
    int64_t ids_per_sc_est = total_ids_for_device / options.num_sc_per_device;
    for (int i = 0; i < options.num_sc_per_device; ++i) {
      ids_per_sc[i] = ids_per_sc_est;
    }
  }

  // Extract COO tensors for each slice asynchronously per SC.
  for (int sc_id = 0; sc_id < options.num_sc_per_device; ++sc_id) {
    auto av = extracted_coo_tensors.per_sc_tensors_av[sc_id];
    options.async_task_scheduler([=] {
      tsl::profiler::TraceMe traceme([&] {
        return tsl::profiler::TraceMeEncode(
            absl::StrCat("ExtractCooTensors/", stacked_table_metadata[0].name,
                         "/SC", sc_id),
            {{"batch_number", options.batch_number}});
      });
      ExtractedCooTensorsPerSparseCoreT<ColIdT> coo_tensors_per_sc(
          batch_size_per_slice, has_variable_weights,
          stacked_table_metadata[0].row_combiner, key_layout);
      coo_tensors_per_sc.reserve(ids_per_sc[sc_id]);
      for (int feature_idx = 0; feature_idx < stacked_table_metadata.size();
           ++feature_idx) {
        const auto& slice =
            feature_slices[sc_id * stacked_table_metadata.size() + feature_idx];
        ExtractCooTensorsForSingleFeatureSlice(
            *slice.metadata, input_batches, slice.info, options,
            coo_tensors_per_sc);
      }
      av.emplace(std::move(coo_tensors_per_sc));
    });
  }
  return extracted_coo_tensors;
}

// We consider a stack to have variable weights if any feature in the stack
// has explicitly variable weights.
bool StackHasVariableWeights(
    absl::Span<const std::unique_ptr<AbstractInputBatch>> input_batches,
    absl::Span<const FeatureMetadataInStack> stacked_table_metadata) {
  for (const auto& metadata : stacked_table_metadata) {
    if (input_batches[metadata.feature_index]->HasVariableWeights()) {
      return true;
    }
  }
  return false;
}

// Bundles the ColIdT-parameterized per-table buffers (sorting key layout,
// extracted per-SparseCore COO tensors, and per-device sorting tasks) behind
// `TableExtractionAndSortingPipelineVariant` so `TableState` stays
// non-templated while dispatching each stacked table to either the 32-bit or
// 64-bit column ID pipeline.
template <typename ColIdT>
struct TableExtractionAndSortingPipeline {
  using ColIdType = ColIdT;

  KeyLayout<ColIdT> key_layout;
  std::vector<ExtractedCooTensorsT<ColIdT>> extracted_coo_tensors_per_device;
  std::vector<tsl::AsyncValueRef<DeviceSortingTaskResultT<ColIdT>>>
      device_sorting_results;

  TableExtractionAndSortingPipeline(KeyLayout<ColIdT> key_layout,
                                    int local_device_count)
      : key_layout(key_layout),
        extracted_coo_tensors_per_device(local_device_count),
        device_sorting_results(local_device_count) {}
};

using TableExtractionAndSortingPipelineVariant =
    std::variant<TableExtractionAndSortingPipeline<int32_t>,
                 TableExtractionAndSortingPipeline<int64_t>>;

int32_t ClampToInt32(int64_t value) {
  return static_cast<int32_t>(
      std::min<int64_t>(value, std::numeric_limits<int32_t>::max()));
}

MegacoreCsrOptions ComputeMegacoreCsrOptions(
    absl::string_view stacked_table_name,
    absl::Span<const FeatureMetadataInStack> stacked_table_metadata,
    const PreprocessSparseDenseMatmulInputOptions& options, int rows_per_sc) {
  const int max_ids_per_partition =
      MaxIdsPerPartitionForStackedTables(stacked_table_metadata);
  const int max_unique_ids_per_partition =
      MaxUniqueIdsPerPartitionForStackedTables(stacked_table_metadata);
  CHECK_GT(max_ids_per_partition, 0)
      << "max_ids_per_partition must be positive (table: " << stacked_table_name
      << ").";
  CHECK_GT(max_unique_ids_per_partition, 0)
      << "max_unique_ids_per_partition must be positive (table: "
      << stacked_table_name << ").";
  if (options.GetMinibatchingMode() == MinibatchingMode::kDevice) {
    const int64_t num_scs = options.GetNumScs();
    const int32_t max_ids_per_sc =
        ClampToInt32(xla::RoundUpTo<int64_t>(max_ids_per_partition,
                                             options.hbm_word_size_in_4b) *
                     num_scs);
    const int32_t max_unique_ids_per_dest_device =
        ClampToInt32(xla::RoundUpTo<int64_t>(
            int64_t{max_unique_ids_per_partition} * options.num_sc_per_device,
            options.hbm_word_size_in_4b));
    return MegacoreCsrOptions{
        .rows_per_sc = rows_per_sc,
        .max_ids_per_device =
            ClampToInt32(int64_t{max_ids_per_sc} * options.num_sc_per_device),
        .max_unique_ids_per_device =
            ClampToInt32(int64_t{max_unique_ids_per_dest_device} *
                         options.global_device_count),
    };
  }
  return MegacoreCsrOptions{
      .rows_per_sc = rows_per_sc,
      .max_ids_per_device = ClampToInt32(int64_t{max_ids_per_partition} *
                                         options.num_sc_per_device),
      .max_unique_ids_per_device = ClampToInt32(
          int64_t{max_unique_ids_per_partition} * options.num_sc_per_device),
  };
}

// Holds the state for processing a single stacked table across all local
// devices. This includes extracted COO tensors, partitioned COO tensors,
// CSR arrays, and statistics.
struct TableState {
  absl::string_view stacked_table_name;
  absl::Span<const FeatureMetadataInStack> stacked_table_metadata;
  bool has_variable_weights;
  // Set iff Megacore CSR buffers are produced for this stacked table.
  std::optional<MegacoreCsrOptions> megacore_csr;
  int coo_buffer_size_per_device;
  CsrArraysPerHost csr_arrays_per_host;
  StatsPerHost stats_per_host;
  // Sink for the host-minibatching second sort pass, whose stats are discarded
  // because the first-pass stats are authoritative. Owned here so it outlives
  // the asynchronous sort tasks that write into it.
  std::optional<StatsPerHost> discarded_second_pass_stats;
  int batch_size_for_device;
  TableExtractionAndSortingPipelineVariant pipeline;

  TableState(absl::string_view name,
             absl::Span<const FeatureMetadataInStack> metadata,
             bool has_variable_weights,
             TableExtractionAndSortingPipelineVariant pipeline,
             bool enable_megacore_csr,
             const PreprocessSparseDenseMatmulInputOptions& options,
             int coo_buffer_size_per_device, Eigen::Ref<MatrixXi> row_pointers,
             Eigen::Ref<MatrixXi> embedding_ids,
             Eigen::Ref<MatrixXi> sample_ids, Eigen::Ref<MatrixXf> gains)
      : stacked_table_name(name),
        stacked_table_metadata(metadata),
        has_variable_weights(has_variable_weights),
        coo_buffer_size_per_device(coo_buffer_size_per_device),
        csr_arrays_per_host(row_pointers, embedding_ids, sample_ids, gains),
        stats_per_host(options.local_device_count, options.GetNumScs(),
                       options.num_sc_per_device),
        batch_size_for_device(0),
        pipeline(std::move(pipeline)) {
    if (enable_megacore_csr) {
      int rows_per_sc = 0;
      if (options.num_sc_per_device > 1) {
        for (const auto& feature_metadata : stacked_table_metadata) {
          CHECK(IsMaxColIdSpecified(feature_metadata.max_col_id) &&
                *feature_metadata.max_col_id >= 0 &&
                *feature_metadata.max_col_id < std::numeric_limits<int>::max())
              << "max_col_id must be set to a non-negative value on "
                 "FeatureMetadataInStack when enable_megacore_csr is true and "
                 "num_sc_per_device > 1 (table: "
              << stacked_table_name << ", feature: " << feature_metadata.name
              << ").";
          rows_per_sc = std::max<int>(
              rows_per_sc, static_cast<int>(*feature_metadata.max_col_id) + 1);
        }
      }
      megacore_csr = ComputeMegacoreCsrOptions(
          stacked_table_name, stacked_table_metadata, options, rows_per_sc);
    }
  }
};

// Sorts and groups one local device of `state` with `pass`, selecting the
// variable-weights instantiation from `state.has_variable_weights`.
template <typename ColIdT>
tsl::AsyncValueRef<DeviceSortingTaskResultT<ColIdT>>
SortAndGroupCooTensorsForTablePipelineAsync(
    const TableState& state, TableExtractionAndSortingPipeline<ColIdT>& pipe,
    int local_device, const PreprocessSparseDenseMatmulInputOptions& options,
    SortPass pass, internal::StatsPerDevice stats) {
  if (state.has_variable_weights) {
    return SortAndGroupCooTensorsPerLocalDeviceAsync<true>(
        pipe.extracted_coo_tensors_per_device[local_device],
        state.stacked_table_name, state.stacked_table_metadata[0], options,
        pass, std::move(stats));
  } else {
    return SortAndGroupCooTensorsPerLocalDeviceAsync<false>(
        pipe.extracted_coo_tensors_per_device[local_device],
        state.stacked_table_name, state.stacked_table_metadata[0], options,
        pass, std::move(stats));
  }
}

// Extracts, sorts, and groups COO tensors for a single stacked table across
// all local devices.
void ExtractSortAndGroupCooTensorsForTable(
    TableState& state,
    absl::Span<const std::unique_ptr<AbstractInputBatch>> input_batches,
    const PreprocessSparseDenseMatmulInputOptions& options) {
  tsl::profiler::TraceMe traceme([&] {
    return tsl::profiler::TraceMeEncode(
        absl::StrCat("ScheduleExtractSortGroup/", state.stacked_table_name),
        {{"batch_number", options.batch_number}});
  });
  std::visit(
      [&](auto& pipe) {
        for (int local_device = 0; local_device < options.local_device_count;
             ++local_device) {
          // This extracts Coo tensors per SC in parallel by launching one async
          // task per SC via async_task_scheduler within
          // ExtractCooTensorsForAllFeaturesPerLocalDeviceImpl.
          pipe.extracted_coo_tensors_per_device[local_device] =
              ExtractCooTensorsForAllFeaturesPerLocalDeviceImpl(
                  state.stacked_table_metadata, input_batches, local_device,
                  options, state.has_variable_weights, pipe.key_layout);

          internal::StatsPerDevice stats_per_device =
              state.stats_per_host.GetStatsPerDevice(local_device);

          // This sorts and groups Coo tensors per SC in parallel. Each sorting
          // task waits for the corresponding SC extraction to finish before
          // starting (dependency is handled in
          // SortAndGroupCooTensorsPerLocalDeviceImpl via RunWhenReady).
          pipe.device_sorting_results[local_device] =
              SortAndGroupCooTensorsForTablePipelineAsync(
                  state, pipe, local_device, options,
                  InitialSortPass(options.minibatching_mode),
                  std::move(stats_per_device));
        }
      },
      state.pipeline);
}

// Creates minibatching buckets for a single stacked table across all local
// devices. This function re-sorts and groups the extracted COO tensors
// based on the minibatching split determined in a previous stage.
// `state`: The TableState holding the COO tensors and statistics.
// `options`: Preprocessing options.
void CreateMinibatchingBucketsForTable(
    TableState& state, const PreprocessSparseDenseMatmulInputOptions& options) {
  tsl::profiler::TraceMe traceme([&] {
    return tsl::profiler::TraceMeEncode(
        absl::StrCat("ScheduleCreateMinibatchingBuckets/",
                     state.stacked_table_name),
        {{"batch_number", options.batch_number}});
  });
  DCHECK(options.IsHostMinibatchingEnabled());
  state.stats_per_host.dropped_id_count = 0;
  StatsPerHost& discarded_stats = state.discarded_second_pass_stats.emplace(
      options.local_device_count, options.GetNumScs(),
      options.num_sc_per_device);
  std::visit(
      [&](auto& pipe) {
        using ColIdT = typename std::decay_t<decltype(pipe)>::ColIdType;
        pipe.device_sorting_results.assign(
            options.local_device_count,
            tsl::AsyncValueRef<DeviceSortingTaskResultT<ColIdT>>());
        for (int local_device = 0; local_device < options.local_device_count;
             ++local_device) {
          // This only schedules the per-SC sorting tasks; consumers wait on
          // `pipe.device_sorting_results` via RunWhenReady / AndThen.
          pipe.device_sorting_results[local_device] =
              SortAndGroupCooTensorsForTablePipelineAsync(
                  state, pipe, local_device, options,
                  SortPass::kHostMinibatchingBucketed,
                  discarded_stats.GetStatsPerDevice(local_device));
        }
      },
      state.pipeline);
}

}  // namespace

namespace internal {

inline uint64_t Serialize(MinibatchingSplit value) { return value.to_ullong(); }
inline MinibatchingSplit Deserialize(uint64_t value) {
  return MinibatchingSplit(value);
}

inline bool Serialize(bool value) { return value; }
inline bool Deserialize(bool value) { return value; }

// Extract the COO tensors for all features.
template <typename ColIdT>
ExtractedCooTensorsT<ColIdT> ExtractCooTensorsForAllFeaturesPerLocalDevice(
    const absl::Span<const FeatureMetadataInStack> stacked_table_metadata,
    absl::Span<const std::unique_ptr<AbstractInputBatch>> input_batches,
    const int local_device_id,
    const PreprocessSparseDenseMatmulInputOptions& options,
    bool has_variable_weights) {
  return ExtractCooTensorsForAllFeaturesPerLocalDeviceImpl<ColIdT>(
      stacked_table_metadata, input_batches, local_device_id, options,
      has_variable_weights,
      ComputeKeyLayout<ColIdT>(stacked_table_metadata, options));
}

template ExtractedCooTensorsT<int32_t>
ExtractCooTensorsForAllFeaturesPerLocalDevice<int32_t>(
    absl::Span<const FeatureMetadataInStack> stacked_table_metadata,
    absl::Span<const std::unique_ptr<AbstractInputBatch>> input_batches,
    int local_device_id, const PreprocessSparseDenseMatmulInputOptions& options,
    bool has_variable_weights);

template ExtractedCooTensorsT<int64_t>
ExtractCooTensorsForAllFeaturesPerLocalDevice<int64_t>(
    absl::Span<const FeatureMetadataInStack> stacked_table_metadata,
    absl::Span<const std::unique_ptr<AbstractInputBatch>> input_batches,
    int local_device_id, const PreprocessSparseDenseMatmulInputOptions& options,
    bool has_variable_weights);

}  // namespace internal

namespace {

// Check the buffer usage ratio and log a warning if it exceeds a certain
// threshold.
// `max_required_buffer_size_per_device`: The maximum buffer size required by
// the input for a single device.
// `coo_buffer_size_per_device`: The allocated buffer size per device.
// `stacked_table_name`: The name of the stacked table.
// `batch_number`: The current batch number, used for conditional logging.
void CheckBufferUsage(int max_required_buffer_size_per_device,
                      int coo_buffer_size_per_device,
                      absl::string_view stacked_table_name, int batch_number) {
  CHECK_GT(coo_buffer_size_per_device, 0);
  const double usage_ratio =
      static_cast<double>(max_required_buffer_size_per_device) /
      static_cast<double>(coo_buffer_size_per_device);
  static constexpr double kBufferUsageTolerance = 0.8;
  // If either we use less than 80% of what was allocated, or if the required
  // buffer size is larger than what was allocated, log a warning.
  if (usage_ratio < kBufferUsageTolerance || usage_ratio > 1.0) {
    // The size of one element in the COO buffer, which consists of an embedding
    // ID (int), a sample ID (int), and a gain value (float).
    static constexpr int kElementSize =
        sizeof(int) + sizeof(int) + sizeof(float);

    const int64_t required_buffer_bytes =
        int64_t{max_required_buffer_size_per_device} * kElementSize;
    const int64_t coo_buffer_bytes =
        int64_t{coo_buffer_size_per_device} * kElementSize;

    const int64_t wasted_space =
        std::max(int64_t{0}, coo_buffer_bytes - required_buffer_bytes);
    const int64_t buffer_shortfall =
        std::max(int64_t{0}, required_buffer_bytes - coo_buffer_bytes);

    LOG_IF(WARNING, batch_number % 10000 == 0) << absl::StrFormat(
        "Required usage %.2f%% (%d bytes) of computed/given buffer size "
        "(%d bytes) for stacked table %s (Wasted space: %d bytes, "
        "Buffer shortfall: %d bytes)",
        usage_ratio * 100.0f, required_buffer_bytes, coo_buffer_bytes,
        stacked_table_name, wasted_space, buffer_shortfall);
  }
}

void MergeStats(
    absl::flat_hash_map<std::string, RowVectorXi>& current_stats,
    const absl::flat_hash_map<std::string, RowVectorXi>& other_stats) {
  for (const auto& [table_name, other_values] : other_stats) {
    auto it = current_stats.find(table_name);
    if (it == current_stats.end()) {
      current_stats[table_name] = other_values;
    } else {
      CHECK_EQ(it->second.size(), other_values.size());
      it->second = it->second.cwiseMax(other_values);
    }
  }
}

// Performs an asynchronous all-reduce operation when an AllReduceInterface is
// available, or emplacing the locally computed value directly into the result.
template <typename T>
void AsyncReduceOrEmplace(
    int sync_key, T local_value,
    AllReduceInterface* absl_nullable all_reduce_interface,
    tsl::AsyncValueRef<T> result_avr) {
  if (all_reduce_interface != nullptr) {
    auto serialized_val = internal::Serialize(local_value);
    tsl::AsyncValueRef<decltype(serialized_val)> reduced_value_av =
        all_reduce_interface->AsyncAllReduce(sync_key, serialized_val);
    reduced_value_av.AndThen([result_avr, reduced_value_av]() mutable {
      if (reduced_value_av.IsError()) {
        result_avr.SetError(reduced_value_av.GetError());
      } else {
        result_avr.emplace(internal::Deserialize(reduced_value_av.get()));
      }
    });
  } else {
    result_avr.emplace(local_value);
  }
}

// Collects all device sorting results across the given table states into a
// single vector.
std::vector<tsl::AsyncValue*> CollectDeviceSortingResults(
    absl::Span<const TableState> table_states) {
  std::vector<tsl::AsyncValue*> device_sorting_results_av;
  for (const auto& state : table_states) {
    std::visit(
        [&](const auto& pipe) {
          for (const auto& sorting_result_av : pipe.device_sorting_results) {
            device_sorting_results_av.push_back(
                sorting_result_av.GetAsyncValue());
          }
        },
        state.pipeline);
  }
  return device_sorting_results_av;
}

// Synchronizes the `table_minibatching_required` flag across all participating
// devices. If `options.all_reduce_interface` is provided, it performs an
// all-reduce operation to determine if minibatching is required on any device.
// Otherwise, it uses the locally computed `local_minibatching_required`.
void SyncMinibatchingRequired(
    const PreprocessSparseDenseMatmulInputOptions& options,
    absl::Span<const TableState> table_states,
    tsl::AsyncValueRef<bool> result_avr) {
  tsl::profiler::TraceMe traceme([&] {
    return tsl::profiler::TraceMeEncode(
        "SyncMinibatchingRequired", {{"batch_number", options.batch_number}});
  });
  DCHECK(options.IsHostMinibatchingEnabled());

  std::vector<tsl::AsyncValue*> device_sorting_results_av =
      CollectDeviceSortingResults(table_states);

  tsl::RunWhenReady(absl::MakeConstSpan(device_sorting_results_av), [=]() {
    bool local_minibatching_required = false;
    std::vector<std::string> tables_requiring_minibatching;
    for (const auto& state : table_states) {
      std::visit(
          [&](const auto& pipe) {
            for (const auto& sorting_result_av : pipe.device_sorting_results) {
              if (sorting_result_av.get().table_minibatching_required) {
                local_minibatching_required = true;
                tables_requiring_minibatching.push_back(
                    std::string(state.stacked_table_name));
                break;
              }
            }
          },
          state.pipeline);
    }
    if (!tables_requiring_minibatching.empty()) {
      LOG_EVERY_N_SEC(INFO, 300)
          << "Local minibatching required for tables: "
          << absl::StrJoin(tables_requiring_minibatching, ", ")
          << " at batch " << options.batch_number;
    }
    AsyncReduceOrEmplace(options.batch_number * 2, local_minibatching_required,
                         options.all_reduce_interface, result_avr);
  });
}

// Synchronizes the `MinibatchingSplit` across all participating devices.
// If `options.all_reduce_interface` is provided, it performs an all-reduce
// operation to get the combined `MinibatchingSplit` from all local devices.
// Otherwise, it uses the locally computed `MinibatchingSplit`.
void SyncMinibatchingSplit(
    const PreprocessSparseDenseMatmulInputOptions& options,
    absl::Span<const TableState> table_states,
    tsl::AsyncValueRef<MinibatchingSplit> result_avr) {
  tsl::profiler::TraceMe traceme([&] {
    return tsl::profiler::TraceMeEncode(
        "SyncMinibatchingSplit", {{"batch_number", options.batch_number}});
  });
  std::vector<tsl::AsyncValue*> device_sorting_results_av =
      CollectDeviceSortingResults(table_states);

  tsl::RunWhenReady(absl::MakeConstSpan(device_sorting_results_av), [=]() {
    MinibatchingSplit local_minibatching_split = 0;
    for (const auto& state : table_states) {
      std::visit(
          [&](const auto& pipe) {
            for (const auto& sorting_result_av : pipe.device_sorting_results) {
              local_minibatching_split |=
                  sorting_result_av.get().table_minibatching_split;
            }
          },
          state.pipeline);
    }
    AsyncReduceOrEmplace(options.batch_number * 2 + 1, local_minibatching_split,
                         options.all_reduce_interface, result_avr);
  });
}

// Populates the output structure `out` with the processed data from the
// `TableState`. This includes moving the CSR arrays and statistics for the
// current stacked table.
void PopulateOutputStats(TableState& state, SparseDenseMatmulInputStats& stats,
                         int batch_number) {
  state.stats_per_host.Flatten();

  stats.max_ids_per_partition[state.stacked_table_name] =
      std::move(state.stats_per_host.max_ids_per_partition);
  stats.max_unique_ids_per_partition[state.stacked_table_name] =
      std::move(state.stats_per_host.max_unique_ids_per_partition);
  stats.required_buffer_sizes[state.stacked_table_name] =
      std::move(state.stats_per_host.required_buffer_size);
  stats.dropped_id_count[state.stacked_table_name] =
      state.stats_per_host.dropped_id_count;
}

// Fills the device-specific CSR buffers for a single stacked table.
// This involves merging minibatching buckets if required and then populating
// the `csr_arrays_per_host` within the provided `TableState`. The statistics
// are also updated, and the results are moved to the output structure `out`.
// `state`: The TableState holding the COO tensors and statistics.
// `options`: Preprocessing options.
// `global_minibatching_required`: Whether minibatching is required across all
//   devices.
// `global_minibatching_split`: The determined split for minibatching
void FillDeviceBuffersForTable(
    TableState& state, const PreprocessSparseDenseMatmulInputOptions& options,
    bool global_minibatching_required,
    MinibatchingSplit global_minibatching_split,
    absl::BlockingCounter& counter) {
  tsl::profiler::TraceMe traceme([&] {
    return tsl::profiler::TraceMeEncode(
        absl::StrCat("ScheduleFillBuffer/", state.stacked_table_name),
        {{"batch_number", options.batch_number}});
  });
  std::visit(
      [&](auto& pipe) {
        state.batch_size_for_device =
            pipe.extracted_coo_tensors_per_device[0].batch_size_for_device;
        for (const auto& extracted_coo :
             pipe.extracted_coo_tensors_per_device) {
          DCHECK_EQ(state.batch_size_for_device,
                    extracted_coo.batch_size_for_device);
        }
        const int batch_size_per_sc = xla::CeilOfRatio(
            state.batch_size_for_device, options.num_sc_per_device);
        for (int local_device = 0; local_device < options.local_device_count;
             ++local_device) {
          auto& sorting_result_av = pipe.device_sorting_results[local_device];
          // This continuation is scheduled when sorting for `local_device`
          // completes.
          sorting_result_av.AndThen(
              [&state, &options, &counter, local_device, sorting_result_av,
               batch_size_per_sc, global_minibatching_required,
               global_minibatching_split] {
                internal::CsrArraysRefPerDevice csr_arrays_per_device =
                    state.csr_arrays_per_host.GetCsrArraysRefForDevice(
                        local_device);

                const BlockRow<int>& required_sc_buffer_sizes =
                    state.stats_per_host.GetStatsPerDevice(local_device)
                        .required_buffer_size;

                auto& sorting_result = sorting_result_av.get();
                auto& grouped_coo_tensors = sorting_result.grouped_coo_tensors;
                if (options.IsHostMinibatchingEnabled() &&
                    global_minibatching_required) {
                  grouped_coo_tensors.Merge(global_minibatching_split);
                }
                tsl::AsyncValueRef<int> dropped_id_count_av =
                    FillLocalDeviceBufferAsync(
                        grouped_coo_tensors, batch_size_per_sc,
                        required_sc_buffer_sizes, options,
                        state.stacked_table_name, state.megacore_csr,
                        csr_arrays_per_device,
                        /*has_dropped_ids=*/
                        sorting_result.total_dropped_id_count > 0);

                dropped_id_count_av.AndThen(
                    [sorting_result_av, &counter, dropped_id_count_av]() {
                      sorting_result_av.get().total_dropped_id_count +=
                          dropped_id_count_av.get();
                      counter.DecrementCount();
                    });
              });
        }
      },
      state.pipeline);
}

std::tuple<Eigen::Ref<MatrixXi>, Eigen::Ref<MatrixXi>, Eigen::Ref<MatrixXi>,
           Eigen::Ref<MatrixXf>>
GetOutputCsrBuffers(const std::string& stacked_table_name,
                    const PreprocessSparseDenseMatmulInputOptions& options,
                    int row_pointers_size_per_device,
                    int coo_buffer_size_per_device,
                    OutputCsrArrays* absl_nullable output_csr_arrays,
                    PreprocessSparseDenseMatmulOutput& out) {
  if (output_csr_arrays != nullptr) {
    DCHECK(output_csr_arrays->lhs_row_pointers.contains(stacked_table_name))
        << "Missing lhs_row_pointers for table: " << stacked_table_name;
    DCHECK(output_csr_arrays->lhs_embedding_ids.contains(stacked_table_name))
        << "Missing lhs_embedding_ids for table: " << stacked_table_name;
    DCHECK(output_csr_arrays->lhs_sample_ids.contains(stacked_table_name))
        << "Missing lhs_sample_ids for table: " << stacked_table_name;
    DCHECK(output_csr_arrays->lhs_gains.contains(stacked_table_name))
        << "Missing lhs_gains for table: " << stacked_table_name;
    Eigen::Map<MatrixXi>& row_pointers =
        output_csr_arrays->lhs_row_pointers.find(stacked_table_name)->second;
    DCHECK_EQ(row_pointers.rows(), options.local_device_count);
    DCHECK_EQ(row_pointers.cols(), row_pointers_size_per_device);

    Eigen::Map<MatrixXi>& embedding_ids =
        output_csr_arrays->lhs_embedding_ids.find(stacked_table_name)->second;
    DCHECK_EQ(embedding_ids.rows(), options.local_device_count);
    DCHECK_EQ(embedding_ids.cols(), coo_buffer_size_per_device);

    Eigen::Map<MatrixXi>& sample_ids =
        output_csr_arrays->lhs_sample_ids.find(stacked_table_name)->second;
    DCHECK_EQ(sample_ids.rows(), options.local_device_count);
    DCHECK_EQ(sample_ids.cols(), coo_buffer_size_per_device);

    Eigen::Map<MatrixXf>& gains =
        output_csr_arrays->lhs_gains.find(stacked_table_name)->second;
    DCHECK_EQ(gains.rows(), options.local_device_count);
    DCHECK_EQ(gains.cols(), coo_buffer_size_per_device);

    return {row_pointers, embedding_ids, sample_ids, gains};
  }
  MatrixXi& row_pointers = out.lhs_row_pointers[stacked_table_name];
  MatrixXi& embedding_ids = out.lhs_embedding_ids[stacked_table_name];
  MatrixXi& sample_ids = out.lhs_sample_ids[stacked_table_name];
  MatrixXf& gains = out.lhs_gains[stacked_table_name];

  AllocateOutputCsrBuffersIfNeeded(row_pointers, embedding_ids, sample_ids,
                                   gains, options, row_pointers_size_per_device,
                                   coo_buffer_size_per_device);
  return {row_pointers, embedding_ids, sample_ids, gains};
}

void FillDeviceBuffersAllTables(
    absl::Span<TableState> table_states,
    const PreprocessSparseDenseMatmulInputOptions& options,
    bool global_minibatching_required,
    MinibatchingSplit global_minibatching_split) {
  tsl::profiler::TraceMe traceme([&] {
    return tsl::profiler::TraceMeEncode(
        "ScheduleFillDeviceBuffers", {{"batch_number", options.batch_number}});
  });
  absl::BlockingCounter counter(table_states.size() *
                                options.local_device_count);
  for (auto& state : table_states) {
    FillDeviceBuffersForTable(state, options, global_minibatching_required,
                              global_minibatching_split, counter);
  }
  traceme.Stop();
  tsl::profiler::TraceMe traceme_wait([&] {
    return tsl::profiler::TraceMeEncode(
        "WaitForFillDeviceBuffers", {{"batch_number", options.batch_number}});
  });
  counter.Wait();
}
// Validates that the local batch size for each device does not exceed
// internal CooFormat bitmask constraints.
absl::Status ValidateLocalBatchSizeLimits(
    absl::Span<const std::unique_ptr<AbstractInputBatch>> input_batches,
    const absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>>&
        stacked_tables,
    int local_device_count) {
  for (const auto& [stacked_table_name, stacked_table_metadata] :
       stacked_tables) {
    int64_t batch_size_for_device = 0;
    for (const auto& feature_metadata : stacked_table_metadata) {
      batch_size_for_device +=
          input_batches[feature_metadata.feature_index]->size() /
          local_device_count;
    }
    // The CooFormat 64-bit sorting key limits the local batch size per device
    // to 2^26 (67M). Widening the key to 128-bit (hwy::uint128_t) to remove
    // this limit is deferred because benchmarks show that sorting 128-bit keys
    // with hwy::VQSort introduces a significant performance penalty (+60%
    // instruction overhead, +34% wall time latency regression) due to the lack
    // of native SIMD 128-bit comparison instructions. Instead, we validate the
    // limit proactively.
    if (batch_size_for_device > KeyLayout<int32_t>::kDataMask) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "The total local batch size for device (including stacked tables) "
          "exceeds the maximum limit supported by the SparseCore CooFormat "
          "sorting key (%d).",
          KeyLayout<int32_t>::kDataMask));
    }
  }
  return absl::OkStatus();
}

// Validates per-feature column metadata for a stacked table and selects either
// the 32-bit (`ColIdT = int32_t`) or 64-bit (`ColIdT = int64_t`) extraction and
// sorting pipeline.
absl::StatusOr<TableExtractionAndSortingPipelineVariant>
ValidateStackMetadataAndBuildPipeline(
    absl::string_view stacked_table_name,
    absl::Span<const FeatureMetadataInStack> stacked_table_metadata,
    absl::Span<const std::unique_ptr<AbstractInputBatch>> input_batches,
    const PreprocessSparseDenseMatmulInputOptions& options,
    bool stack_has_weights, bool enable_megacore_csr) {
  const int64_t num_scs = options.GetNumScs();
  const uint32_t num_sc_bits =
      absl::countr_zero(static_cast<uint32_t>(num_scs));

  int64_t batch_size_for_device = 0;
  int64_t max_local_emb_id = 0;
  int64_t max_global_col_id = 0;
  bool any_unspecified_max_col_id = false;
  for (const auto& m : stacked_table_metadata) {
    batch_size_for_device +=
        input_batches[m.feature_index]->size() / options.local_device_count;
    if (m.col_offset < 0) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "col_offset (%d) must be non-negative for feature '%s' in table "
          "'%s'.",
          m.col_offset, m.name, stacked_table_name));
    }
    if (m.col_offset % num_scs != 0) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "col_offset (%d) must be a multiple of num_scs (%d) for feature '%s' "
          "in table '%s'.",
          m.col_offset, num_scs, m.name, stacked_table_name));
    }
    if (m.col_offset / num_scs >= std::numeric_limits<int32_t>::max()) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Per-SparseCore column offset (%d) for feature '%s' in table '%s' "
          "exceeds the maximum supported int32 limit (%d).",
          m.col_offset / num_scs, m.name, stacked_table_name,
          std::numeric_limits<int32_t>::max() - 1));
    }
    if (m.max_col_id.has_value() && *m.max_col_id < 0) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Invalid max_col_id (%d) for feature '%s' in table '%s'.",
          *m.max_col_id, m.name, stacked_table_name));
    }
    if (IsMaxColIdSpecified(m.max_col_id)) {
      if (*m.max_col_id >= std::numeric_limits<int32_t>::max()) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Per-SparseCore shard vocabulary size (%u) for feature '%s' in "
            "table '%s' exceeds the maximum supported int32 limit (%d).",
            static_cast<uint64_t>(*m.max_col_id) + 1, m.name,
            stacked_table_name, std::numeric_limits<int32_t>::max()));
      }
      if (enable_megacore_csr && options.num_sc_per_device > 1) {
        const int64_t chip_vocab =
            (*m.max_col_id + 1) * int64_t{options.num_sc_per_device};
        if (chip_vocab > std::numeric_limits<int32_t>::max()) {
          return absl::InvalidArgumentError(absl::StrFormat(
              "Per-device Megacore vocabulary size (%d) for feature '%s' in "
              "table '%s' exceeds the maximum supported int32 limit (%d).",
              chip_vocab, m.name, stacked_table_name,
              std::numeric_limits<int32_t>::max()));
        }
      }
      max_local_emb_id = std::max<int64_t>(max_local_emb_id, *m.max_col_id);
      max_global_col_id = std::max<int64_t>(
          max_global_col_id, (*m.max_col_id + 1) * num_scs - 1);
    } else {
      any_unspecified_max_col_id = true;
    }
    max_local_emb_id =
        std::max<int64_t>(max_local_emb_id, m.col_offset / num_scs);
    max_global_col_id = std::max<int64_t>(max_global_col_id, m.col_offset);
  }

  if (max_global_col_id <= std::numeric_limits<int32_t>::max()) {
    return TableExtractionAndSortingPipeline<int32_t>(
        KeyLayout<int32_t>::Make(num_sc_bits), options.local_device_count);
  }

  for (const auto& m : stacked_table_metadata) {
    if (IsMaxColIdSpecified(m.max_col_id) &&
        m.col_offset / num_scs > *m.max_col_id) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Per-SparseCore column offset (%d) exceeds max_col_id (%d) for "
          "feature '%s' in table '%s'.",
          m.col_offset / num_scs, *m.max_col_id, m.name, stacked_table_name));
    }
  }
  if (any_unspecified_max_col_id) {
    max_local_emb_id = std::numeric_limits<int32_t>::max() - 1;
  }
  const uint32_t local_id_bits = std::max<uint32_t>(
      1, absl::bit_width(static_cast<uint64_t>(max_local_emb_id)));
  if (num_sc_bits + local_id_bits >= KeyLayout<int64_t>::kBucketIdOffset) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Stacked table '%s' requires %d SparseCore bits + %d local ID bits, "
        "leaving no bits for batch/COO indexing in the 58-bit sorting key.",
        stacked_table_name, num_sc_bits, local_id_bits));
  }
  const KeyLayout<int64_t> key_layout64 =
      KeyLayout<int64_t>::Make(num_sc_bits, max_local_emb_id);
  if (!stack_has_weights &&
      batch_size_for_device - 1 >
          static_cast<int64_t>(key_layout64.data_mask())) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "The total local batch size for device (%d) on table '%s' exceeds the "
        "64-bit sorting key row_id limit (%d).",
        batch_size_for_device, stacked_table_name, key_layout64.data_mask()));
  }
  return TableExtractionAndSortingPipeline<int64_t>(key_layout64,
                                                    options.local_device_count);
}

}  // namespace

void SparseDenseMatmulInputStats::merge(
    const SparseDenseMatmulInputStats& other) {
  MergeStats(max_ids_per_partition, other.max_ids_per_partition);
  MergeStats(max_unique_ids_per_partition, other.max_unique_ids_per_partition);
  MergeStats(required_buffer_sizes, other.required_buffer_sizes);
  for (const auto& [table, count] : other.dropped_id_count) {
    dropped_id_count[table] += count;
  }
}

absl::StatusOr<PreprocessSparseDenseMatmulOutput>
PreprocessSparseDenseMatmulInput(
    absl::Span<const std::unique_ptr<AbstractInputBatch>> input_batches,
    const absl::flat_hash_map<std::string, std::vector<FeatureMetadataInStack>>&
        stacked_tables,
    const PreprocessSparseDenseMatmulInputOptions& options,
    OutputCsrArrays* absl_nullable output_csr_arrays) {
  tsl::profiler::TraceMe traceme([&] {
    return tsl::profiler::TraceMeEncode(
        "jax_sc_embedding::PreprocessSparseDenseMatmulInput",
        {{"batch_number", options.batch_number}});
  });
  if (absl::Status status = options.Validate(); !status.ok()) {
    return status;
  }
  if (input_batches.empty()) {
    return absl::InvalidArgumentError("input_batches cannot be empty.");
  }
  if (absl::Status status = ValidateLocalBatchSizeLimits(
          input_batches, stacked_tables, options.local_device_count);
      !status.ok()) {
    return status;
  }

  PreprocessSparseDenseMatmulOutput out;

  std::vector<TableState> table_states;
  table_states.reserve(stacked_tables.size());
  for (const auto& [stacked_table_name, stacked_table_metadata] :
       stacked_tables) {
    const bool stack_has_weights =
        StackHasVariableWeights(input_batches, stacked_table_metadata);
    const bool enable_megacore_csr =
        EnableMegacoreCsrForStackedTables(stacked_table_metadata);
    if (enable_megacore_csr && options.IsHostMinibatchingEnabled()) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Megacore CSR does not support host minibatching (table: ",
          stacked_table_name, "); use MinibatchingMode::kDevice."));
    }

    absl::StatusOr<TableExtractionAndSortingPipelineVariant> pipeline =
        ValidateStackMetadataAndBuildPipeline(
            stacked_table_name, stacked_table_metadata, input_batches, options,
            stack_has_weights, enable_megacore_csr);
    if (!pipeline.ok()) {
      return pipeline.status();
    }

    const int row_pointers_size_per_device =
        ComputeRowPointersSizePerDevice(options, stacked_table_metadata);
    const int coo_buffer_size_per_device =
        ComputeCooBufferSizePerDevice(options, stacked_table_metadata);

    auto [row_pointers, embedding_ids, sample_ids, gains] = GetOutputCsrBuffers(
        stacked_table_name, options, row_pointers_size_per_device,
        coo_buffer_size_per_device, output_csr_arrays, out);

    table_states.emplace_back(stacked_table_name, stacked_table_metadata,
                              stack_has_weights, std::move(*pipeline),
                              enable_megacore_csr, options,
                              coo_buffer_size_per_device, row_pointers,
                              embedding_ids, sample_ids, gains);
  }

  // Stage 1: COO Extraction and Initial Sort/Group
  {
    tsl::profiler::TraceMe traceme([&] {
      return tsl::profiler::TraceMeEncode(
          "ScheduleExtractSortGroup", {{"batch_number", options.batch_number}});
    });
    for (auto& state : table_states) {
      ExtractSortAndGroupCooTensorsForTable(state, input_batches, options);
    }
  }

  tsl::AsyncValueRef<bool> global_minibatching_required_avr =
      tsl::MakeUnconstructedAsyncValueRef<bool>();
  if (options.IsHostMinibatchingEnabled()) {
    SyncMinibatchingRequired(options, table_states,
                             global_minibatching_required_avr);
  }

  // If minibatching is not enabled, or if it is enabled, we fill
  // device buffers assuming minibatching is not required globally.
  // If it turns out that minibatching is required globally, we will
  // re-fill the buffers later.
  FillDeviceBuffersAllTables(absl::MakeSpan(table_states), options,
                             /* global_minibatching_required= */ false,
                             /* global_minibatching_split= */ 0);

  bool global_minibatching_required = false;
  if (options.IsHostMinibatchingEnabled()) {
    tsl::profiler::TraceMe traceme([&] {
      return tsl::profiler::TraceMeEncode(
          "WaitForGlobalMinibatchingSync",
          {{"batch_number", options.batch_number}});
    });
    tsl::BlockUntilReady(global_minibatching_required_avr);
    if (global_minibatching_required_avr.IsError()) {
      return global_minibatching_required_avr.GetError();
    }
    global_minibatching_required = global_minibatching_required_avr.get();
  }

  MinibatchingSplit global_minibatching_split = 0;

  // Minibatching slow path: Optional Re-Sort/Group
  if (options.IsHostMinibatchingEnabled() && global_minibatching_required) {
    {
      tsl::profiler::TraceMe traceme([&] {
        return tsl::profiler::TraceMeEncode(
            "ScheduleCreateMinibatchingBuckets",
            {{"batch_number", options.batch_number}});
      });
      for (auto& state : table_states) {
        CreateMinibatchingBucketsForTable(state, options);
      }
    }

    auto global_minibatching_split_avr =
        tsl::MakeUnconstructedAsyncValueRef<MinibatchingSplit>();
    SyncMinibatchingSplit(options, table_states, global_minibatching_split_avr);
    {
      tsl::profiler::TraceMe traceme([&] {
        return tsl::profiler::TraceMeEncode(
            "WaitForGlobalMinibatchingSplit",
            {{"batch_number", options.batch_number}});
      });
      tsl::BlockUntilReady(global_minibatching_split_avr);
    }
    if (global_minibatching_split_avr.IsError()) {
      return global_minibatching_split_avr.GetError();
    }
    global_minibatching_split = global_minibatching_split_avr.get();
    FillDeviceBuffersAllTables(absl::MakeSpan(table_states), options,
                               global_minibatching_required,
                               global_minibatching_split);
  }

  tsl::profiler::TraceMe traceme_post_process([&] {
    return tsl::profiler::TraceMeEncode(
        "PostProcessTableStates", {{"batch_number", options.batch_number}});
  });
  for (auto& state : table_states) {
    state.stats_per_host.dropped_id_count = 0;
    std::visit(
        [&](const auto& pipe) {
          for (const auto& result_av : pipe.device_sorting_results) {
            state.stats_per_host.dropped_id_count +=
                result_av.get().total_dropped_id_count;
          }
        },
        state.pipeline);
    const int max_required_buffer_size_per_device =
        state.megacore_csr.has_value()
            ? state.stats_per_host.required_buffer_size.rowwise()
                  .sum()
                  .maxCoeff()
            : state.stats_per_host.required_buffer_size.maxCoeff() *
                  options.num_sc_per_device;
    CheckBufferUsage(max_required_buffer_size_per_device,
                     state.coo_buffer_size_per_device, state.stacked_table_name,
                     options.batch_number);

    PopulateOutputStats(state, out.stats, options.batch_number);
  }
  traceme.Stop();

  out.num_minibatches = global_minibatching_split.count() + 1;
  DCHECK(options.IsMinibatchingEnabled() || out.num_minibatches == 1)
      << "Minibatching is not enabled but num_minibatches is not 1.";

  return out;
}

}  // namespace jax_sc_embedding
