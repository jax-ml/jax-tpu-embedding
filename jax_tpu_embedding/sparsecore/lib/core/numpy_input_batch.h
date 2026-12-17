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
#ifndef JAX_TPU_EMBEDDING_SPARSECORE_LIB_CORE_NUMPY_INPUT_BATCH_H_
#define JAX_TPU_EMBEDDING_SPARSECORE_LIB_CORE_NUMPY_INPUT_BATCH_H_

#include <Python.h>

#include <cstdint>
#include <optional>

#include "absl/log/check.h"  // from @com_google_absl
#include "jax_tpu_embedding/sparsecore/lib/core/abstract_input_batch.h"
#include "jax_tpu_embedding/sparsecore/lib/core/input_preprocessing_util.h"
#include "pybind11/cast.h"  // from @pybind11
#include "pybind11/gil.h"  // from @pybind11
#include "pybind11/numpy.h"  // from @pybind11
#include "pybind11/pybind11.h"  // from @pybind11
#include "pybind11/pytypes.h"  // from @pybind11

namespace jax_sc_embedding {

namespace py = ::pybind11;

// Input batch backed by 1D ragged (object) or 2D dense NumPy arrays.
// Dense 2D feature and weight arrays must have contiguous rows (for example,
// C-contiguous arrays or row-strided / column-prefix slices); otherwise
// construction raises `ValueError`.
class NumpySparseInputBatch : public AbstractInputBatch {
 public:
  NumpySparseInputBatch(const py::array& feature)
      : NumpySparseInputBatch(feature, std::nullopt) {}

  NumpySparseInputBatch(const py::array& feature,
                        std::optional<py::array> weights)
      : feature_(feature), weights_(weights) {
    DCHECK(PyGILState_Check())
        << "Need GIL to create references to features and weights.";
    if (weights_.has_value()) {
      CHECK_EQ(feature_.shape(0), weights_->shape(0))
          << "Batch size mismatch for features and weights.";
      CHECK_EQ(feature_.ndim(), weights_->ndim())
          << "Dimension mismatch for features and weights";
    }
    CHECK(feature_.ndim() == 1 || feature_.ndim() == 2)
        << "Only 1D and 2D numpy arrays supported as inputs.";

    if (feature_.ndim() == 1) {
      // Iterating over every row to sum up the number of IDs negates the
      // performance benefit of reserving memory for them, so we underestimate
      // the number of IDs as 1 per sample.
      id_count_ = feature_.shape(0);
      if (feature_.shape(0) > 0) {
        auto rows = feature_.unchecked<py::object, 1>();
        auto first_row = py::reinterpret_borrow<py::array>(rows(0));
        is_int64_ = first_row.dtype().kind() == 'i' &&
                    first_row.itemsize() == sizeof(int64_t);
      }
    } else {
      id_count_ = feature_.shape(0) * feature_.shape(1);
      is_int64_ = feature_.dtype().kind() == 'i' &&
                  feature_.itemsize() == sizeof(int64_t);
      // Validate row contiguity before casting, then cast dense arrays upfront
      // while holding the GIL/thread state so worker threads can read raw
      // buffers without acquiring the GIL or touching pybind11 internals
      // concurrently.
      ValidateContiguousRows(feature_);
      feature_ = is_int64_ ? py::array(feature_.cast<py::array_t<int64_t>>())
                           : py::array(feature_.cast<py::array_t<int>>());
      if (weights_.has_value()) {
        ValidateContiguousRows(*weights_);
        weights_ = weights_->cast<py::array_t<float>>();
      }
    }
  }

  // Returns the number of samples in this input batch.
  int64_t size() const override { return feature_.shape(0); }

  // Returns the total number of embedding IDs across all samples.
  int64_t id_count() const override { return id_count_; }

  std::optional<int64_t> GetIdsCountInSlice(int start_row,
                                            int end_row) const override {
    if (feature_.ndim() == 2) {
      return (end_row - start_row) * feature_.shape(1);
    }
    return std::nullopt;
  }

  bool HasVariableWeights() const override { return weights_.has_value(); }

  void ExtractCooTensors(
      const ExtractCooTensorsOptions& options,
      ExtractedCooTensorsPerSparseCore& coo_tensors) override;

  void ExtractCooTensors64(
      const ExtractCooTensorsOptions& options,
      ExtractedCooTensorsPerSparseCoreT<int64_t>& coo_tensors) override;

 private:
  // Raises `ValueError` if a 2D dense array does not have contiguous rows,
  // matching the row spans read by worker threads (e.g., rejects Fortran order,
  // column-strided, or column-reversed views while allowing row-strided or
  // column-prefix slices).
  static void ValidateContiguousRows(const py::array& array) {
    if (array.shape(1) > 1 && array.strides(1) != array.itemsize()) {
      py::set_error(PyExc_ValueError,
                    "Dense 2D numpy inputs must have contiguous rows (pass a "
                    "C-contiguous array, e.g., via np.ascontiguousarray).");
      throw py::error_already_set();
    }
  }

  template <typename ColIdT>
  void ExtractCooTensorsImpl(
      const ExtractCooTensorsOptions& options,
      ExtractedCooTensorsPerSparseCoreT<ColIdT>& coo_tensors);
  py::array feature_;
  // NOTE: stored as optional<py::array> instead of py::object to avoid GIL
  // locking to cast to array every time.
  std::optional<py::array> weights_;
  int64_t id_count_;
  bool is_int64_ = false;
};

}  // namespace jax_sc_embedding

#endif  // JAX_TPU_EMBEDDING_SPARSECORE_LIB_CORE_NUMPY_INPUT_BATCH_H_
