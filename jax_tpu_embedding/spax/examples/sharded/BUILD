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
load("//jax_tpu_embedding/sparsecore:jax_tpu_embedding.bzl", "tpu_py_strict_test")
load("//third_party/bazel/python:pypi.bzl", "pypi_requirement")
load("//third_party/bazel/python:pytype.bzl", "py_binary", "py_library")

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//jax_tpu_embedding/spax:__subpackages__"],
)

tpu_py_strict_test(
    name = "toy_model_sharded_test",
    timeout = "short",
    srcs = ["toy_model_sharded.py"],
    args = [
        # "--vmodule=toy_model_sharded=1",
    ],
    main = "toy_model_sharded.py",
    deps = [
        "//jax_tpu_embedding/spax/nn",
        "//jax_tpu_embedding/spax/optimizer",
        "//third_party/jax:tpu_support",
        pypi_requirement("absl:app"),
        pypi_requirement("absl/logging"),
        pypi_requirement("jax"),
        pypi_requirement("jax/experimental:layout"),
        pypi_requirement("numpy"),
    ],
)

py_binary(
    name = "toy_model_sharded",
    srcs = ["toy_model_sharded.py"],
    args = [
        "--alsologtostderr",
    ],
    type_checking = True,
    deps = [
        "//jax_tpu_embedding/spax/nn",
        "//jax_tpu_embedding/spax/optimizer",
        pypi_requirement("absl:app"),
        pypi_requirement("absl/logging"),
        pypi_requirement("jax"),
        pypi_requirement("jax/experimental:layout"),
        pypi_requirement("numpy"),
    ],
)

py_library(
    name = "toy_model_sharded_sparse_map_row",
    srcs = ["toy_model_sharded_sparse_map_row.py"],
    type_checking = True,
    deps = [
        "//jax_tpu_embedding/spax/nn",
        "//jax_tpu_embedding/spax/optimizer",
        pypi_requirement("absl:app"),
        pypi_requirement("absl/logging"),
        pypi_requirement("jax"),
        pypi_requirement("jax/experimental:layout"),
        pypi_requirement("numpy"),
    ],
)

tpu_py_strict_test(
    name = "toy_model_sharded_sparse_map_row_test",
    srcs = ["toy_model_sharded_sparse_map_row.py"],
    args = [
        # "--vmodule=toy_model_sharded_sparse_map_row=1",
    ],
    main = "toy_model_sharded_sparse_map_row.py",
    deps = [
        "//jax_tpu_embedding/spax/nn",
        "//jax_tpu_embedding/spax/optimizer",
        "//third_party/jax:tpu_support",
        pypi_requirement("absl:app"),
        pypi_requirement("absl/logging"),
        pypi_requirement("jax"),
        pypi_requirement("jax/experimental:layout"),
        pypi_requirement("numpy"),
    ],
)

tpu_py_strict_test(
    name = "toy_model_sharded_pipelined_test",
    srcs = ["toy_model_sharded_pipelined.py"],
    args = [
        # "--vmodule=toy_model_sharded_pipelined=1",
    ],
    main = "toy_model_sharded_pipelined.py",
    deps = [
        "//jax_tpu_embedding/sparsecore/lib/nn:embedding_pipelining_utils",
        "//jax_tpu_embedding/spax/nn",
        "//jax_tpu_embedding/spax/optimizer",
        "//third_party/jax:tpu_support",
        pypi_requirement("absl:app"),
        pypi_requirement("absl/logging"),
        pypi_requirement("jax"),
        pypi_requirement("jax/experimental:layout"),
        pypi_requirement("numpy"),
    ],
)

py_binary(
    name = "toy_model_sharded_pipelined",
    srcs = ["toy_model_sharded_pipelined.py"],
    args = [
        "--alsologtostderr",
    ],
    type_checking = True,
    deps = [
        "//jax_tpu_embedding/sparsecore/lib/nn:embedding_pipelining_utils",
        "//jax_tpu_embedding/spax/nn",
        "//jax_tpu_embedding/spax/optimizer",
        pypi_requirement("absl:app"),
        pypi_requirement("absl/logging"),
        pypi_requirement("jax"),
        pypi_requirement("jax/experimental:layout"),
        pypi_requirement("numpy"),
    ],
)
