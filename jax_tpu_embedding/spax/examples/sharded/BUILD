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

# Sharded lookups run ragged-all-to-all inside the SparseCore region, which the
# compiler lowers only when collectives in tpu_embedding are enabled.
SC_COLLECTIVES_ARGS = [
    "--xla_tpu_sc_enable_collectives_in_tpu_embedding=true",
    # Keep ragged all-to-alls from racing with SparseCore tile tasks on their
    # Spmem bounce buffer.
    "--xla_tpu_debug_disable_sparse_core_all_to_all_spmem_bounce_buffer=true",
]

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//jax_tpu_embedding/spax:__subpackages__"],
)

tpu_py_strict_test(
    name = "toy_model_sharded_test",
    srcs = ["toy_model_sharded.py"],
    args = SC_COLLECTIVES_ARGS + [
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
        pypi_requirement("jax"),
        pypi_requirement("jax/experimental:layout"),
        pypi_requirement("numpy"),
    ],
)

tpu_py_strict_test(
    name = "toy_model_sharded_sparse_map_row_test",
    srcs = ["toy_model_sharded_sparse_map_row.py"],
    args = SC_COLLECTIVES_ARGS + [
        # "--vmodule=toy_model_sharded_sparse_map_row=1",
    ],
    main = "toy_model_sharded_sparse_map_row.py",
    deps = [
        "//jax_tpu_embedding/spax/nn",
        "//jax_tpu_embedding/spax/optimizer",
        "//third_party/jax:tpu_support",
        pypi_requirement("absl:app"),
        pypi_requirement("jax"),
        pypi_requirement("jax/experimental:layout"),
        pypi_requirement("numpy"),
    ],
)
