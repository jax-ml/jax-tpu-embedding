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
load("//jax_tpu_embedding/sparsecore:jax_tpu_embedding.bzl", "EXTERNAL_USERS")
load("//third_party/bazel/python:pypi.bzl", "pypi_requirement")
load("//third_party/bazel/python:pytype.bzl", "py_library")

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = EXTERNAL_USERS,
)

py_library(
    name = "quantization_spec",
    srcs = ["quantization_spec.py"],
    type_checking = True,
    visibility = [
        "//jax_tpu_embedding/sparsecore:__subpackages__",
        "//jax_tpu_embedding/spax:__subpackages__",
    ],
)

py_library(
    name = "slot_shape",
    srcs = [
        "slot_shape.py",
    ],
    type_checking = True,
)

py_library(
    name = "custom_optimizer_lowering",
    srcs = [
        "custom_optimizer_lowering.py",
    ],
    type_checking = True,
    deps = [
        ":slot_shape",
        pypi_requirement("jax"),
        pypi_requirement("jax/extend"),
        pypi_requirement("jax/extend/mlir:ir"),
        pypi_requirement("jax/extend/mlir/dialects:func_dialect"),
    ],
)

py_library(
    name = "embedding_spec",
    srcs = [
        "embedding_spec.py",
    ],
    type_checking = True,
    deps = [
        ":custom_optimizer_lowering",
        ":quantization_spec",
        ":slot_shape",
        "//jax_tpu_embedding/sparsecore/lib/core/primitives:sparse_dense_matmul_grad_with_adagrad",
        "//jax_tpu_embedding/sparsecore/lib/core/primitives:sparse_dense_matmul_grad_with_adagrad_momentum",
        "//jax_tpu_embedding/sparsecore/lib/core/primitives:sparse_dense_matmul_grad_with_adam",
        "//jax_tpu_embedding/sparsecore/lib/core/primitives:sparse_dense_matmul_grad_with_f2a",
        "//jax_tpu_embedding/sparsecore/lib/core/primitives:sparse_dense_matmul_grad_with_ftrl",
        "//jax_tpu_embedding/sparsecore/lib/core/primitives:sparse_dense_matmul_grad_with_laprop",
        "//jax_tpu_embedding/sparsecore/lib/core/primitives:sparse_dense_matmul_grad_with_sgd",
        "//jax_tpu_embedding/sparsecore/lib/core/primitives:sparse_dense_matmul_optimizer_grad",
        pypi_requirement("flax:core"),
        pypi_requirement("jax"),
        pypi_requirement("jax/extend"),
    ],
)

py_library(
    name = "embedding",
    srcs = ["embedding.py"],
    type_checking = True,
    deps = [
        ":custom_optimizer_lowering",
        ":embedding_proto_utils",
        ":embedding_spec",
        ":slot_shape",
        ":table_stacking",
        "//jax_tpu_embedding/sparsecore/lib/core:pybind_input_preprocessing",
        "//jax_tpu_embedding/sparsecore/lib/core/primitives:sparse_dense_matmul_activation_unstack",
        "//jax_tpu_embedding/sparsecore/lib/core/primitives:sparse_dense_matmul_csr",
        "//jax_tpu_embedding/sparsecore/lib/core/primitives:sparse_dense_matmul_csr_with_fdo_statistics",
        "//jax_tpu_embedding/sparsecore/lib/core/primitives:sparse_dense_matmul_gradient_stack",
        "//jax_tpu_embedding/sparsecore/utils",
        pypi_requirement("absl/logging"),
        pypi_requirement("einops"),
        pypi_requirement("flax:core"),
        pypi_requirement("jax"),
        pypi_requirement("numpy"),
    ],
)

py_library(
    name = "embedding_proto_utils",
    srcs = ["embedding_proto_utils.py"],
    type_checking = True,
    deps = [
        ":embedding_spec",
        "//jax_tpu_embedding/sparsecore/lib/proto:embedding_spec_py_pb2",
        "//jax_tpu_embedding/sparsecore/utils",
        pypi_requirement("jax"),
    ],
)

py_library(
    name = "table_stacking",
    srcs = ["table_stacking.py"],
    type_checking = True,
    deps = [
        ":embedding_spec",
        "//jax_tpu_embedding/sparsecore/lib/proto:embedding_spec_py_pb2",
        pypi_requirement("absl/logging"),
        pypi_requirement("flax:core"),
        pypi_requirement("jax"),
        pypi_requirement("numpy"),
    ],
)

py_library(
    name = "embedding_pipelining_utils",
    srcs = [
        "embedding_pipelining_utils.py",
    ],
    type_checking = True,
    deps = [
        ":embedding",
        ":embedding_spec",
        "//jax_tpu_embedding/sparsecore/utils",
        pypi_requirement("flax:core"),
        pypi_requirement("jax"),
        pypi_requirement("jax/experimental:layout"),
        pypi_requirement("numpy"),
    ],
)

py_library(
    name = "nn",
    srcs = ["__init__.py"],
    type_checking = True,
    visibility = ["//jax_tpu_embedding/sparsecore/lib:__pkg__"],
    deps = [
        ":custom_optimizer_lowering",  # buildcleaner: keep
        ":embedding",  # buildcleaner: keep
        ":embedding_proto_utils",  # buildcleaner: keep
        ":embedding_spec",  # buildcleaner: keep
        ":table_stacking",  # buildcleaner: keep
    ],
)
