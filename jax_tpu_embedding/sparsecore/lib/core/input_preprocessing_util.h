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
#ifndef JAX_TPU_EMBEDDING_SPARSECORE_LIB_CORE_INPUT_PREPROCESSING_UTIL_H_
#define JAX_TPU_EMBEDDING_SPARSECORE_LIB_CORE_INPUT_PREPROCESSING_UTIL_H_

#include <algorithm>
#include <bitset>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/base/attributes.h"  // from @com_google_absl
#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/functional/function_ref.h"  // from @com_google_absl
#include "absl/log/check.h"  // from @com_google_absl
#include "absl/log/log.h"  // from @com_google_absl
#include "absl/numeric/bits.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "Eigen/Core"  // from @eigen_archive
#include "jax_tpu_embedding/sparsecore/lib/core/all_reduce_interface.h"
#include "jax_tpu_embedding/sparsecore/lib/core/coo_format.h"
#include "jax_tpu_embedding/sparsecore/lib/core/input_preprocessing_threads.h"
#include "jax_tpu_embedding/sparsecore/lib/core/partitioned_coo_tensors.h"
#include "xla/tsl/concurrency/async_value_ref.h"  // from @xla
#include "xla/tsl/concurrency/chain.h"  // from @xla

namespace jax_sc_embedding {

// numpy uses row major order, while eigen defaults to column major.
template <typename T>
using MatrixX =
    Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

using MatrixXi = MatrixX<int>;
using MatrixXf = MatrixX<float>;
// pybind11 converts this to a 1D numpy array when returning the value.
template <typename T>
using RowVectorX = Eigen::Matrix<T, 1, Eigen::Dynamic, Eigen::RowMajor>;

using RowVectorXi = RowVectorX<int>;
using RowVectorXf = RowVectorX<float>;

template <typename T>
using BlockRow = Eigen::Block<MatrixX<T>, 1, Eigen::Dynamic, Eigen::RowMajor>;

template <typename T>
using StackedTableMap = absl::flat_hash_map<std::string, T>;

// Container for output CSR arrays for multiple stacked tables.
// Allows pre-allocated buffers to be passed in, avoiding data copies.
//
// NOTE: Buffer entries are populated up to the active indices specified in
// `lhs_row_pointers`. Trailing buffer capacity beyond the last active row
// pointer is intentionally uninitialized for performance. Downstream callers
// must use `lhs_row_pointers` to bound access and not scan raw buffers.
struct OutputCsrArrays {
  StackedTableMap<Eigen::Map<MatrixXi>> lhs_row_pointers;
  StackedTableMap<Eigen::Map<MatrixXi>> lhs_embedding_ids;
  StackedTableMap<Eigen::Map<MatrixXi>> lhs_sample_ids;
  StackedTableMap<Eigen::Map<MatrixXf>> lhs_gains;
};

// Different combiners that are supported for samples with multiple ids.
// By default, we use kSum (add the embeddings for all ids in the sample).
enum class RowCombiner {
  kSum = 0,
  kMean = 1,
  kSqrtn = 2,
};

RowCombiner GetRowCombiner(absl::string_view combiner);

using MinibatchingSplit = std::bitset<CooFormat::kMaxMinibatchingBuckets - 1>;

template <typename ColIdT = int32_t>
struct IdPairT {
  ColIdT col_id;
  int32_t row_id;
};

using IdPair = IdPairT<int32_t>;
static_assert(sizeof(IdPair) == 8);
static_assert(sizeof(IdPairT<int64_t>) == 16);

template <typename ColIdT = int32_t>
struct ExtractedCooTensorsPerSparseCoreT {
  using CooT = CooFormatT<ColIdT>;
  using UColIdT = std::make_unsigned_t<ColIdT>;

  // Populated only when `has_variable_weights_ == true`, where `keys` stores
  // `coo_index` in its `data` field so VQSort sorts 8-byte keys in place and
  // gathers `(ids[coo_index], gains[coo_index])` afterward. When
  // `has_variable_weights_ == false`, `(col_id, row_id)` are packed directly
  // into `keys` during extraction and `ids` stays unallocated.
  std::vector<IdPairT<ColIdT>> ids;
  std::vector<uint64_t> keys;
  // For storing gains, we use different strategies to optimize for memory and
  // performance:
  // 1. If weights are non-uniform (`has_variable_weights_ == true`), we store
  //    per-tensor gains in the `gains` vector.
  // 2. If weights are uniform (`has_variable_weights_ == false`):
  //    a. For 'sum' combiner: Gains are always 1.0, so we don't store them and
  //       instead rematerialize during grouping.
  //    b. For 'mean' combiner: We store token counts per row in
  //       `row_token_counts` and compute gains (1.0 / token_count) during
  //       grouping. This is ~2.5% faster than storing pre-computed gains per
  //       row.
  //    c. For 'sqrtn' combiner: We pre-calculate and store gains per row in
  //       `row_gains`, because sqrt() is more expensive to compute on-the-fly
  //       during grouping compared to division for 'mean'.
  // This approach minimizes memory footprint for uniform weights by storing
  // data per-row for 'mean' and 'sqrtn', rather than per-tensor. (We only
  // perform 1 push_back per row, rather than per tensor.)
  std::vector<float> gains;
  std::vector<int> row_token_counts;
  std::vector<float> row_gains;
  bool has_variable_weights_;
  int batch_size_per_sc_;
  std::optional<uint32_t> batch_mask_;
  RowCombiner combiner_;
  KeyLayout<ColIdT> key_layout_;

  ExtractedCooTensorsPerSparseCoreT()
      : has_variable_weights_(false),
        batch_size_per_sc_(0),
        batch_mask_(std::nullopt),
        combiner_(RowCombiner::kSum),
        key_layout_() {}

  ExtractedCooTensorsPerSparseCoreT(int batch_size_per_sc,
                                    bool has_variable_weights,
                                    RowCombiner combiner,
                                    KeyLayout<ColIdT> key_layout)
      : has_variable_weights_(has_variable_weights),
        batch_size_per_sc_(batch_size_per_sc),
        batch_mask_(
            (batch_size_per_sc > 0 &&
             absl::has_single_bit(static_cast<uint32_t>(batch_size_per_sc)))
                ? std::optional<uint32_t>(batch_size_per_sc - 1)
                : std::nullopt),
        combiner_(combiner),
        key_layout_(key_layout) {
    if (!has_variable_weights_) {
      switch (combiner) {
        case RowCombiner::kMean:
          row_token_counts.resize(batch_size_per_sc);
          break;
        case RowCombiner::kSqrtn:
          row_gains.resize(batch_size_per_sc);
          break;
        case RowCombiner::kSum:
          break;
      }
    }
  }

  ExtractedCooTensorsPerSparseCoreT(int batch_size_per_sc,
                                    bool has_variable_weights,
                                    RowCombiner combiner, int num_sc_bits = 0)
      : ExtractedCooTensorsPerSparseCoreT(
            batch_size_per_sc, has_variable_weights, combiner,
            KeyLayout<ColIdT>::Make(static_cast<uint32_t>(num_sc_bits))) {}

  bool has_variable_weights() const { return has_variable_weights_; }

  void emplace_back(int row_id, ColIdT embedding_id, int col_shift,
                    ColIdT col_offset, int num_scs_bit) {
    DCHECK(!has_variable_weights_);
    DCHECK_EQ(key_layout_.num_scs_bit(), static_cast<uint32_t>(num_scs_bit));
    const int num_scs_mod = (1 << num_scs_bit) - 1;
    const ColIdT col_id =
        CooT::GetColId(embedding_id, col_shift, col_offset, num_scs_mod);
    this->keys.push_back(key_layout_.GetGroupingKey(
        static_cast<UColIdT>(col_id), static_cast<UColIdT>(row_id),
        /*create_buckets=*/false));
  }

  void emplace_back_with_gain(int row_id, ColIdT embedding_id, float gain,
                              int col_shift, ColIdT col_offset,
                              int num_scs_bit) {
    DCHECK(has_variable_weights_);
    const int num_scs_mod = (1 << num_scs_bit) - 1;
    this->ids.push_back({.col_id = CooT::GetColId(embedding_id, col_shift,
                                                  col_offset, num_scs_mod),
                         .row_id = row_id});
    this->gains.push_back(gain);
  }

  size_t size() const {
    return has_variable_weights_ ? ids.size() : keys.size();
  }

  void reserve(size_t n) {
    if (has_variable_weights_) {
      ids.reserve(n);
      gains.reserve(n);
    } else {
      keys.reserve(n);
    }
  }

  // Test only method to get the CooFormatT at index i.
  CooT get(int i) const {
    float gain = 1.0f;
    if (has_variable_weights_) {
      gain = gains[i];
      return CooT(ids[i].row_id, ids[i].col_id, gain);
    } else {
      const uint64_t key = keys[i];
      const uint32_t row_id =
          static_cast<uint32_t>(key_layout_.GetDataFromKey(key));
      const ColIdT col_id =
          static_cast<ColIdT>(key_layout_.GetColIdFromKey(key));
      const uint32_t offset = GetRowOffset(row_id);
      if (!row_token_counts.empty()) {
        gain = 1.0f / row_token_counts[offset];
      } else if (!row_gains.empty()) {
        gain = row_gains[offset];
      }
      return CooT(row_id, col_id, gain);
    }
  }

  template <bool kHasVariableWeights, RowCombiner Combiner = RowCombiner::kSum>
  CooT GetCooFormatWithGain(UColIdT data, UColIdT col_id) const {
    float gain = 1.0f;
    uint32_t row_id;
    if constexpr (kHasVariableWeights) {
      row_id = ids[data].row_id;
      gain = gains[data];
    } else {
      row_id = static_cast<uint32_t>(data);
      if constexpr (Combiner == RowCombiner::kMean) {
        const uint32_t offset = GetRowOffset(row_id);
        gain = 1.0f / static_cast<float>(row_token_counts[offset]);
      } else if constexpr (Combiner == RowCombiner::kSqrtn) {
        const uint32_t offset = GetRowOffset(row_id);
        gain = row_gains[offset];
      } else {
        gain = 1.0f;
      }
    }
    return CooT(row_id, static_cast<ColIdT>(col_id), gain);
  }

  // For test only.
  std::vector<CooT> ToCooVector() const {
    std::vector<CooT> coos;
    coos.reserve(size());
    for (int i = 0; i < size(); ++i) {
      coos.push_back(get(i));
    }
    return coos;
  }

 private:
  // Returns the row offset within the SparseCore batch. Uses fast bitwise
  // masking if batch size is a power of 2, falling back to modulo arithmetic.
  uint32_t GetRowOffset(uint32_t row_id) const {
    return batch_mask_.has_value() ? (row_id & *batch_mask_)
                                   : (row_id % batch_size_per_sc_);
  }
};

using ExtractedCooTensorsPerSparseCore =
    ExtractedCooTensorsPerSparseCoreT<int32_t>;

template <typename ColIdT = int32_t>
struct ExtractedCooTensorsT {
  using CooT = CooFormatT<ColIdT>;
  using UColIdT = std::make_unsigned_t<ColIdT>;

  std::vector<tsl::AsyncValueRef<ExtractedCooTensorsPerSparseCoreT<ColIdT>>>
      per_sc_tensors_av;
  int batch_size_for_device;
  RowCombiner combiner_;
  bool has_variable_weights_;
  KeyLayout<ColIdT> key_layout_;

  ExtractedCooTensorsT()
      : batch_size_for_device(0),
        combiner_(RowCombiner::kSum),
        has_variable_weights_(false),
        key_layout_() {}
  ExtractedCooTensorsT(int num_sc_per_device, int batch_size_for_device_in,
                       bool has_variable_weights = true,
                       RowCombiner combiner = RowCombiner::kSum,
                       KeyLayout<ColIdT> key_layout = KeyLayout<ColIdT>{})
      : batch_size_for_device(batch_size_for_device_in),
        combiner_(combiner),
        has_variable_weights_(has_variable_weights),
        key_layout_(key_layout) {
    per_sc_tensors_av.reserve(num_sc_per_device);
    for (int i = 0; i < num_sc_per_device; ++i) {
      per_sc_tensors_av.push_back(
          tsl::MakeUnconstructedAsyncValueRef<
              ExtractedCooTensorsPerSparseCoreT<ColIdT>>());
    }
  }

  // Test only constructor.
  ExtractedCooTensorsT(int num_sc_per_device, int batch_size_for_device,
                       absl::Span<const CooT> coos)
      : batch_size_for_device(batch_size_for_device),
        combiner_(RowCombiner::kSum),
        has_variable_weights_(false) {
    CHECK_GT(num_sc_per_device, 0);
    CHECK(absl::has_single_bit(static_cast<uint32_t>(num_sc_per_device)));
    CHECK_EQ(batch_size_for_device % num_sc_per_device, 0);
    const int batch_size_per_sc = batch_size_for_device / num_sc_per_device;
    CHECK_GT(batch_size_per_sc, 0);

    // Check if any of the gains are not 1.0 and compute max col_id for
    // KeyLayout<int64_t>.
    int64_t max_col_id = 0;
    for (const auto& coo : coos) {
      if (coo.gain != 1.0f) {
        has_variable_weights_ = true;
      }
      max_col_id = std::max<int64_t>(max_col_id, coo.col_id);
    }

    per_sc_tensors_av.reserve(num_sc_per_device);
    const uint32_t num_sc_bits =
        absl::countr_zero(static_cast<uint32_t>(num_sc_per_device));
    key_layout_ =
        KeyLayout<ColIdT>::Make(num_sc_bits, max_col_id >> num_sc_bits);
    for (int i = 0; i < num_sc_per_device; ++i) {
      per_sc_tensors_av.push_back(
          tsl::MakeUnconstructedAsyncValueRef<
              ExtractedCooTensorsPerSparseCoreT<ColIdT>>());
      per_sc_tensors_av.back().emplace(batch_size_per_sc, has_variable_weights_,
                                       combiner_, key_layout_);
    }

    // If we have variable weights, we need to store the gains.
    for (int i = 0; i < num_sc_per_device; ++i) {
      per_sc_tensors_av[i].get().reserve(coos.size() / num_sc_per_device);
    }

    // Add all the coos to the extracted coo tensors.
    for (const auto& coo : coos) {
      CHECK_GE(coo.row_id, 0);
      const int sc_id = coo.row_id / batch_size_per_sc;
      CHECK_LT(sc_id, num_sc_per_device);
      if (has_variable_weights_) {
        per_sc_tensors_av[sc_id].get().ids.push_back(
            {.col_id = coo.col_id, .row_id = coo.row_id});
        per_sc_tensors_av[sc_id].get().gains.push_back(coo.gain);
      } else {
        per_sc_tensors_av[sc_id].get().keys.push_back(
            key_layout_.GetGroupingKey(static_cast<UColIdT>(coo.col_id),
                                       static_cast<UColIdT>(coo.row_id),
                                       /*create_buckets=*/false));
      }
    }
  }

  bool has_variable_weights() const { return has_variable_weights_; }

  // For test only.
  void BlockUntilReady() {
    for (const auto& sc_tensor_av : per_sc_tensors_av) {
      tsl::BlockUntilReady(sc_tensor_av);
    }
  }

  // For test only.
  size_t size() const {
    size_t total_size = 0;
    for (const auto& sc_tensor_av : per_sc_tensors_av) {
      total_size += sc_tensor_av.get().size();
    }
    return total_size;
  }

  // For test only.
  size_t GetScSize(int sc_id) const {
    tsl::BlockUntilReady(per_sc_tensors_av[sc_id]);
    return per_sc_tensors_av[sc_id].get().size();
  }

  // For test only.
  std::vector<CooT> ToCooVector() const {
    std::vector<CooT> coos;
    for (const auto& sc_tensor_av : per_sc_tensors_av) {
      tsl::BlockUntilReady(sc_tensor_av);
      for (int i = 0; i < sc_tensor_av.get().size(); ++i) {
        coos.push_back(sc_tensor_av.get().get(i));
      }
    }
    return coos;
  }
};

using ExtractedCooTensors = ExtractedCooTensorsT<int32_t>;

template <typename ColIdT = int32_t>
struct DeviceSortingTaskResultT {
  DevicePartitionedCooTensorsT<CooFormatT<ColIdT>> grouped_coo_tensors;
  int total_dropped_id_count = 0;
  bool table_minibatching_required = false;
  MinibatchingSplit table_minibatching_split = 0;
};

using DeviceSortingTaskResult = DeviceSortingTaskResultT<int32_t>;

namespace internal {

struct CsrArraysRefPerDevice {
  Eigen::Ref<RowVectorXi> row_pointers;
  Eigen::Ref<RowVectorXi> embedding_ids;
  Eigen::Ref<RowVectorXi> sample_ids;
  Eigen::Ref<RowVectorXf> gains;
};

struct StatsPerDevice {
  BlockRow<int> max_ids_per_partition;
  BlockRow<int> max_unique_ids_per_partition;
  BlockRow<int> required_buffer_size;
  int dropped_id_count;
};

inline void ValidateMaxIdsOrDie(
    const int32_t observed_max_ids, const int32_t observed_max_unique_ids,
    const int32_t max_ids, const int32_t max_unique_ids,
    const absl::string_view stacked_table_name, const bool allow_id_dropping,
    const bool per_device = false, const bool aligned = false) {
  const absl::string_view unit = per_device ? "device" : "partition";
  const absl::string_view kind = aligned ? "aligned " : "max ";
  // If id dropping is allowed, we log a warning if the observed max ids is
  // greater than the set max ids.
  if (observed_max_ids > max_ids) {
    if (allow_id_dropping) {
      LOG(WARNING) << "Allowing ID dropping for table: " << stacked_table_name
                   << " observed " << kind << "ids per " << unit << ": "
                   << observed_max_ids << " is greater than the set " << kind
                   << "ids per " << unit << ": " << max_ids;
    } else {
      LOG(FATAL) << "Observed " << kind << "ids per " << unit << ": "
                 << observed_max_ids << " for table: " << stacked_table_name
                 << " is greater than the set " << kind << "ids per " << unit
                 << ": " << max_ids
                 << ". Use `allow_id_dropping` or increase the "
                    "`max_ids_per_partition`. You could also try to reduce the "
                    "batch size.";
    }
  }
  if (observed_max_unique_ids > max_unique_ids) {
    if (allow_id_dropping) {
      LOG(WARNING) << "Allowing ID dropping for table: " << stacked_table_name
                   << " observed " << kind << "unique ids per " << unit << ": "
                   << observed_max_unique_ids << " is greater than the set "
                   << kind << "unique ids per " << unit << ": "
                   << max_unique_ids;
    } else {
      LOG(FATAL) << "Observed " << kind << "unique ids per " << unit << ": "
                 << observed_max_unique_ids
                 << " for table: " << stacked_table_name
                 << " is greater than the set " << kind << "unique ids per "
                 << unit << ": " << max_unique_ids
                 << ". Use `allow_id_dropping` or increase the "
                    "`max_unique_ids_per_partition`. You could also try to "
                    "reduce the batch size.";
    }
  }
}

inline void LogIfDeviceMinibatchingRequired(
    const int32_t observed_max_ids_per_partition,
    const int32_t observed_max_unique_ids_per_partition,
    const int32_t max_ids_per_partition,
    const int32_t max_unique_ids_per_partition,
    const absl::string_view stacked_table_name) {
  if (observed_max_ids_per_partition > max_ids_per_partition) {
    LOG_EVERY_N_SEC(WARNING, 300)
        << "Device minibatching required for table: " << stacked_table_name
        << " observed max ids per partition: " << observed_max_ids_per_partition
        << " is greater than the set max ids per partition: "
        << max_ids_per_partition;
  }
  if (observed_max_unique_ids_per_partition > max_unique_ids_per_partition) {
    LOG_EVERY_N_SEC(WARNING, 300)
        << "Device minibatching required for table: " << stacked_table_name
        << " observed max unique ids per partition: "
        << observed_max_unique_ids_per_partition
        << " is greater than the set max unique ids per partition: "
        << max_unique_ids_per_partition;
  }
}

}  // namespace internal

struct CsrArraysPerHost {
  Eigen::Map<MatrixXi> row_pointers;
  Eigen::Map<MatrixXi> embedding_ids;
  Eigen::Map<MatrixXi> sample_ids;
  Eigen::Map<MatrixXf> gains;

  CsrArraysPerHost(Eigen::Ref<MatrixXi> row_pointers,
                   Eigen::Ref<MatrixXi> embedding_ids,
                   Eigen::Ref<MatrixXi> sample_ids, Eigen::Ref<MatrixXf> gains)
      : row_pointers(row_pointers.data(), row_pointers.rows(),
                     row_pointers.cols()),
        embedding_ids(embedding_ids.data(), embedding_ids.rows(),
                      embedding_ids.cols()),
        sample_ids(sample_ids.data(), sample_ids.rows(), sample_ids.cols()),
        gains(gains.data(), gains.rows(), gains.cols()) {}

  internal::CsrArraysRefPerDevice GetCsrArraysRefForDevice(int local_device_id)
      ABSL_ATTRIBUTE_LIFETIME_BOUND {
    return internal::CsrArraysRefPerDevice{
        .row_pointers = row_pointers.row(local_device_id),
        .embedding_ids = embedding_ids.row(local_device_id),
        .sample_ids = sample_ids.row(local_device_id),
        .gains = gains.row(local_device_id),
    };
  }
};

struct StatsPerHost {
  // NOTE: max ids and max unique ids are {global_sc_count *
  //   num_devices}, where they are then aggregated(max) along device
  //   dimension to get {global_sc_count} (i.e. max [unique] ids for each
  //   sc), which can be further aggregated(max) for a single value for
  //   all SCs.
  // NOTE: required buffer size is {local_sc_count * num_devices}, which
  //   is same as {global_sc_count}, and can be further aggregated to get
  //   the maximum size of any SC buffer shard.
  MatrixXi max_ids_per_partition;
  MatrixXi max_unique_ids_per_partition;
  MatrixXi required_buffer_size;
  int dropped_id_count;

  StatsPerHost(int local_device_count, int global_sc_count,
               int num_sc_per_device)
      : max_ids_per_partition(local_device_count, global_sc_count),
        max_unique_ids_per_partition(local_device_count, global_sc_count),
        required_buffer_size(local_device_count, num_sc_per_device),
        dropped_id_count(0) {
    max_ids_per_partition.setZero();
    max_unique_ids_per_partition.setZero();
    required_buffer_size.setZero();
  }

  void Merge(const StatsPerHost& other) {
    max_ids_per_partition =
        max_ids_per_partition.cwiseMax(other.max_ids_per_partition);
    max_unique_ids_per_partition = max_unique_ids_per_partition.cwiseMax(
        other.max_unique_ids_per_partition);
    required_buffer_size =
        required_buffer_size.cwiseMax(other.required_buffer_size);
    dropped_id_count += other.dropped_id_count;
  }

  void Flatten() {
    max_ids_per_partition.resize(1, max_ids_per_partition.size());
    max_unique_ids_per_partition.resize(1, max_unique_ids_per_partition.size());
    required_buffer_size.resize(1, required_buffer_size.size());
  }

  internal::StatsPerDevice GetStatsPerDevice(int local_device_id)
      ABSL_ATTRIBUTE_LIFETIME_BOUND {
    return internal::StatsPerDevice{
        .max_ids_per_partition = max_ids_per_partition.row(local_device_id),
        .max_unique_ids_per_partition =
            max_unique_ids_per_partition.row(local_device_id),
        .required_buffer_size = required_buffer_size.row(local_device_id),
        .dropped_id_count = 0,
    };
  }
};

enum class ShardingStrategy : int { kMod = 1 };

enum class MinibatchingMode : int {
  kDisabled = 0,
  kHost = 1,
  kDevice = 2,
};

inline void PreprocessingThreadPoolSchedule(std::function<void()> callback) {
  PreprocessingThreadPool()->Schedule(std::move(callback));
}

struct PreprocessSparseDenseMatmulInputOptions {
  // The number of TPU devices on the current host.
  const int local_device_count ABSL_REQUIRE_EXPLICIT_INIT;
  // The total number of TPU devices across all hosts.
  const int global_device_count ABSL_REQUIRE_EXPLICIT_INIT;
  // The number of SparseCores per TPU device.
  const int num_sc_per_device ABSL_REQUIRE_EXPLICIT_INIT;
  // The SIMD width of each SparseCore tile.
  const int sc_simd_width ABSL_REQUIRE_EXPLICIT_INIT;
  // The HBM word size in 4-byte words.
  const int hbm_word_size_in_4b ABSL_REQUIRE_EXPLICIT_INIT;
  // The sharding strategy used to distribute embedding IDs across SparseCores.
  const ShardingStrategy sharding_strategy = ShardingStrategy::kMod;
  // Whether to allow dropping embedding IDs if the buffer size is exceeded.
  const bool allow_id_dropping = true;
  // The mini-batching mode to use (kDisabled, kHost, or kDevice).
  // If kDevice, skips bucketization and host all-reduce to always produce 1
  // minibatch while enforcing per-SparseCore aligned ID and unique-ID sums
  // across partitions, or aggregate per-device limits when enable_megacore_csr
  // is set (dropping excess IDs if the static COO buffer size is exceeded).
  const MinibatchingMode minibatching_mode = MinibatchingMode::kDisabled;

  // The batch number should be a sequential counter that is unique for each
  // batch. It is safe to reset this counter to 0 on restart. The number should
  // be unique to identify the batch for collective operations during
  // mini-batching. The number should be sequential to help limit logging
  // (e.g., LOG_IF(INFO, batch_number_ % 100 == 0)).
  const int batch_number = 0;

  // (Non-owning) Interface for performing all-reduce operations, used during
  // mini-batching to synchronize state across different hosts.
  AllReduceInterface* absl_nullable all_reduce_interface;

  // Hash function used for creating minibatching buckets.
  CooFormat::HashFn minibatching_bucketing_hash_fn = HighwayHash<int32_t>;

  // Hash function used for creating minibatching buckets on 64-bit column IDs.
  CooFormatT<int64_t>::HashFn minibatching_bucketing_hash_fn_64 =
      HighwayHash<int64_t>;

  template <typename ColIdT>
  typename CooFormatT<ColIdT>::HashFn GetMinibatchingHashFn() const {
    if constexpr (std::is_same_v<ColIdT, int64_t>) {
      return minibatching_bucketing_hash_fn_64;
    } else {
      return minibatching_bucketing_hash_fn;
    }
  }

  // Callback to schedule async work. Since `absl::FunctionRef` is non-owning,
  // any custom callable provided must outlive the
  // `PreprocessSparseDenseMatmulInputOptions` instance.
  absl::FunctionRef<void(std::function<void()>)> async_task_scheduler =
      PreprocessingThreadPoolSchedule;

  // Returns the resolved minibatching mode.
  MinibatchingMode GetMinibatchingMode() const { return minibatching_mode; }

  // Returns true if any minibatching mode (host or device) is enabled.
  bool IsMinibatchingEnabled() const {
    return GetMinibatchingMode() != MinibatchingMode::kDisabled;
  }

  // Returns true if host minibatching is enabled.
  bool IsHostMinibatchingEnabled() const {
    return GetMinibatchingMode() == MinibatchingMode::kHost;
  }

  // Returns true if device minibatching is enabled.
  bool IsDeviceMinibatchingEnabled() const {
    return GetMinibatchingMode() == MinibatchingMode::kDevice;
  }

  // Returns the total number of SparseCores across all devices and hosts.
  uint32_t GetNumScs() const { return num_sc_per_device * global_device_count; }

  // Returns the number of buckets for minibatching.
  int GetNumBuckets() const {
    return IsMinibatchingEnabled() ? CooFormat::kMaxMinibatchingBuckets : 1;
  }

  // Returns the size of row pointers per bucket.
  int GetRowPointersSizePerBucket() const {
    // This calculation should be aligned with the corresponding XLA
    // calculation.
    return std::max(
        {static_cast<int>(GetNumScs()), hbm_word_size_in_4b, sc_simd_width});
  }

  // Returns the size of row pointers per device.
  int GetRowPointersSizePerDevice() const {
    return GetRowPointersSizePerBucket() * GetNumBuckets() * num_sc_per_device;
  }

  absl::Status Validate() const;
};

static_assert(
    std::is_trivially_copyable<PreprocessSparseDenseMatmulInputOptions>());

// This represents the metadata for a single feature corresponding to tables in
// a stack of tables. If multiple features are stacked for a given table, they
// will have different row offsets, but same col_offset. Both the offsets are
// global and use global_batch_size. Additionally, the vocabulary sharding may
// be rotated among the distributed chips by using col_shift.
struct FeatureMetadataInStack {
  FeatureMetadataInStack() = delete;
  FeatureMetadataInStack(
      absl::string_view name, int feature_index, int max_ids_per_partition,
      int max_unique_ids_per_partition, int row_offset, int64_t col_offset,
      int col_shift, int64_t batch_size,
      std::optional<int> suggested_coo_buffer_size_per_device = std::nullopt,
      RowCombiner row_combiner = RowCombiner::kSum,
      std::optional<int64_t> max_col_id = std::nullopt,
      bool enable_megacore_csr = false)
      : name(name),
        feature_index(feature_index),
        max_ids_per_partition(max_ids_per_partition),
        max_unique_ids_per_partition(max_unique_ids_per_partition),
        suggested_coo_buffer_size_per_device(
            suggested_coo_buffer_size_per_device),
        row_offset(row_offset),
        col_offset(col_offset),
        col_shift(col_shift),
        batch_size(batch_size),
        row_combiner(row_combiner),
        max_col_id(max_col_id),
        enable_megacore_csr(enable_megacore_csr) {}

  std::string name;

  // The input batch consists of a list of features. `feature_index` is the
  // index of the feature in the list.
  int feature_index;

  int max_ids_per_partition;
  int max_unique_ids_per_partition;
  std::optional<int> suggested_coo_buffer_size_per_device;
  // Global row offset for this feature across all devices.
  int row_offset;
  // Global column offset for this feature across all devices.
  int64_t col_offset;
  int col_shift;

  // Process local batch size of the feature.
  int64_t batch_size;

  RowCombiner row_combiner;

  // The maximum valid physical row index in the stacked table on a SparseCore
  // shard, or `std::nullopt` when unspecified.
  std::optional<int64_t> max_col_id;

  // Whether to produce Megacore (chip-level) CSR buffers instead of per-SC
  // CSR buffers for this stacked table.
  bool enable_megacore_csr = false;

  bool operator==(const FeatureMetadataInStack& other) const = default;
};

// Returns true when `max_col_id` carries an explicit per-SC upper bound rather
// than `std::nullopt` or the legacy `INT32_MAX` sentinel.
inline bool IsMaxColIdSpecified(std::optional<int64_t> max_col_id) {
  return max_col_id.has_value() &&
         *max_col_id != std::numeric_limits<int32_t>::max();
}

// Returns the actual size of row pointers per device given the number of
// minibatches.
inline int GetActualRowPointersSizePerDevice(
    const PreprocessSparseDenseMatmulInputOptions& options,
    int num_minibatches) {
  return options.GetRowPointersSizePerBucket() * num_minibatches *
         options.num_sc_per_device;
}

bool EnableMegacoreCsrForStackedTables(
    absl::Span<const FeatureMetadataInStack> stacked_table_metadata);

int ComputeRowPointersSizePerDevice(
    const PreprocessSparseDenseMatmulInputOptions& options,
    absl::Span<const FeatureMetadataInStack> stacked_table_metadata);

int64_t ComputeTheoreticalMaxCooBufferSize(
    int max_ids_per_partition, int global_device_count, int num_sc_per_device,
    int hbm_word_size_in_4b,
    MinibatchingMode minibatching_mode = MinibatchingMode::kDisabled);

int ComputeCooBufferSizePerDevice(
    int global_device_count, int num_sc_per_device, int hbm_word_size_in_4b,
    absl::Span<const FeatureMetadataInStack> stacked_table_metadata,
    int batch_number, MinibatchingMode minibatching_mode);

int ComputeCooBufferSizePerDevice(
    const PreprocessSparseDenseMatmulInputOptions& options,
    absl::Span<const FeatureMetadataInStack> stacked_table_metadata);

int MaxIdsPerPartitionForStackedTables(
    absl::Span<const FeatureMetadataInStack> stacked_table_metadata);

int MaxUniqueIdsPerPartitionForStackedTables(
    absl::Span<const FeatureMetadataInStack> stacked_table_metadata);

std::optional<int> SuggestedCooBufferSizeForStackedTables(
    absl::Span<const FeatureMetadataInStack> stacked_table_metadata);

// Options for filling Megacore (chip-level) CSR buffers.
struct MegacoreCsrOptions {
  // Row stride used to linearize embedding IDs as
  // `dest_sc * rows_per_sc + row_in_sc`. Unused if `num_sc_per_device == 1`.
  int rows_per_sc = 0;
  // Per-destination-device ID limit
  // (`max_ids_per_partition * num_sc_per_device * num_sc_per_device`). In
  // `kDevice` mode, the local device's aggregate aligned ID limit across
  // destination devices is derived as
  // `global_device_count * RoundUpTo(max_ids_per_device, hbm_word_size_in_4b)`.
  int32_t max_ids_per_device = std::numeric_limits<int32_t>::max();
  // Per-destination-device unique-ID limit
  // (`max_unique_ids_per_partition * num_sc_per_device * num_sc_per_device`).
  // In `kDevice` mode, the local device's aggregate aligned unique-ID limit
  // across destination devices is derived as `global_device_count *
  // RoundUpTo(max_unique_ids_per_device, hbm_word_size_in_4b)`.
  int32_t max_unique_ids_per_device = std::numeric_limits<int32_t>::max();
};

// Blocking version for testing only.
template <typename CooT = CooFormat>
void FillLocalDeviceBuffer(
    const DevicePartitionedCooTensorsT<CooT>& grouped_coo_tensors,
    int batch_size_per_sc, const BlockRow<int>& required_sc_buffer_sizes,
    const PreprocessSparseDenseMatmulInputOptions& options,
    absl::string_view stacked_table_name,
    std::optional<MegacoreCsrOptions> megacore_csr,
    internal::CsrArraysRefPerDevice& csr_arrays,
    int& dropped_id_count_static_bound, bool has_dropped_ids = false);

// Returns the number of dropped IDs. If `megacore_csr` is set, fills a single
// chip-level CSR buffer whose embedding IDs are linearized as
// `dest_sc * rows_per_sc + row_in_sc`, where `dest_sc` is the SparseCore that
// owns the row on its destination device. Row `i` covers the COO range
// `[round_up(row_pointers[i - 1], 8), row_pointers[i])`. Alignment padding
// between rows and all entries beyond the last aligned row have embedding and
// sample IDs of INT_MAX and gains of 0.
template <typename CooT = CooFormat>
tsl::AsyncValueRef<int> FillLocalDeviceBufferAsync(
    const DevicePartitionedCooTensorsT<CooT>& grouped_coo_tensors,
    int batch_size_per_sc, const BlockRow<int>& required_sc_buffer_sizes,
    const PreprocessSparseDenseMatmulInputOptions& options,
    absl::string_view stacked_table_name,
    std::optional<MegacoreCsrOptions> megacore_csr,
    internal::CsrArraysRefPerDevice csr_arrays, bool has_dropped_ids = false);

}  // namespace jax_sc_embedding

#endif  // JAX_TPU_EMBEDDING_SPARSECORE_LIB_CORE_INPUT_PREPROCESSING_UTIL_H_
