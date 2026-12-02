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
load("//third_party/bazel/python:pytype.bzl", "py_test")

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//jax_tpu_embedding/spax:__subpackages__"],
)

tpu_py_strict_test(
    name = "dynamic_slice_csr_test",
    srcs = ["dynamic_slice_csr_test.py"],
    deps = [
        "//jax_tpu_embedding/spax/primitives",
        "//third_party/jax:tpu_support",
        pypi_requirement("absl/testing:absltest"),
        pypi_requirement("jax"),
        pypi_requirement("jax/experimental:layout"),
        pypi_requirement("numpy"),
    ],
)

tpu_py_strict_test(
    name = "sc_gather_scatter_tpu_embedding_test",
    srcs = ["sc_gather_scatter_tpu_embedding_test.py"],
    deps = [
        "//jax_tpu_embedding/spax/primitives",
        "//jax_tpu_embedding/spax/testing",
        "//third_party/jax:tpu_support",
        pypi_requirement("absl/testing:absltest"),
        pypi_requirement("jax"),
        pypi_requirement("jax/experimental:layout"),
        pypi_requirement("numpy"),
    ],
)

tpu_py_strict_test(
    name = "sc_gather_test",
    srcs = ["sc_gather_test.py"],
    deps = [
        "//jax_tpu_embedding/spax/primitives",
        "//third_party/jax:tpu_support",
        pypi_requirement("absl/testing:absltest"),
        pypi_requirement("jax"),
        pypi_requirement("jax/experimental:layout"),
    ],
)

tpu_py_strict_test(
    name = "bounded_shape_test",
    srcs = ["bounded_shape_test.py"],
    deps = [
        "//jax_tpu_embedding/spax/primitives:bounded_shape",
        "//third_party/jax:tpu_support",
        pypi_requirement("absl/testing:absltest"),
        pypi_requirement("jax"),
        pypi_requirement("numpy"),
    ],
)

tpu_py_strict_test(
    name = "sc_bincount_test",
    srcs = ["sc_bincount_test.py"],
    deps = [
        "//jax_tpu_embedding/spax/primitives:sc_bincount",
        "//third_party/jax:tpu_support",
        pypi_requirement("absl/testing:absltest"),
        pypi_requirement("absl/testing:parameterized"),
        pypi_requirement("jax"),
        pypi_requirement("numpy"),
    ],
)

tpu_py_strict_test(
    name = "sc_sparse_gather_test",
    srcs = ["sc_sparse_gather_test.py"],
    deps = [
        "//jax_tpu_embedding/spax/primitives",
        "//third_party/jax:tpu_support",
        pypi_requirement("absl/testing:absltest"),
        pypi_requirement("jax"),
        pypi_requirement("jax/experimental:layout"),
        pypi_requirement("numpy"),
    ],
)

tpu_py_strict_test(
    name = "sc_scatter_test",
    srcs = ["sc_scatter_test.py"],
    deps = [
        "//jax_tpu_embedding/spax/primitives",
        "//third_party/jax:tpu_support",
        pypi_requirement("absl/testing:absltest"),
        pypi_requirement("jax"),
        pypi_requirement("jax/experimental:layout"),
        pypi_requirement("numpy"),
    ],
)

tpu_py_strict_test(
    name = "sc_all_to_all_test",
    srcs = ["sc_all_to_all_test.py"],
    deps = [
        "//jax_tpu_embedding/spax/primitives",
        "//third_party/jax:tpu_support",
        pypi_requirement("absl/testing:absltest"),
        pypi_requirement("absl/testing:parameterized"),
        pypi_requirement("jax"),
        pypi_requirement("jax/experimental:layout"),
        pypi_requirement("numpy"),
    ],
)

tpu_py_strict_test(
    name = "sparse_map_row_test",
    srcs = ["sparse_map_row_test.py"],
    deps = [
        "//jax_tpu_embedding/spax/primitives",
        "//third_party/jax:tpu_support",
        pypi_requirement("absl/testing:absltest"),
        pypi_requirement("jax"),
        pypi_requirement("numpy"),
    ],
)

tpu_py_strict_test(
    name = "sparse_iota_test",
    srcs = ["sparse_iota_test.py"],
    shard_count = 9,
    deps = [
        "//jax_tpu_embedding/spax/primitives",
        "//third_party/jax:tpu_support",
        pypi_requirement("absl/testing:absltest"),
        pypi_requirement("absl/testing:parameterized"),
        pypi_requirement("jax"),
        pypi_requirement("numpy"),
    ],
)

py_test(
    name = "sc_pad_value_test",
    srcs = ["sc_pad_value_test.py"],
    type_checking = True,
    deps = [
        "//jax_tpu_embedding/spax/primitives",
        pypi_requirement("absl/testing:absltest"),
        pypi_requirement("absl/testing:parameterized"),
        pypi_requirement("jax"),
        pypi_requirement("numpy"),
    ],
)

tpu_py_strict_test(
    name = "sc_frontend_attr_backend_config_test",
    srcs = ["sc_frontend_attr_backend_config_test.py"],
    deps = [
        "//jax_tpu_embedding/spax/primitives",
        "//jax_tpu_embedding/spax/testing",
        "//third_party/jax:tpu_support",
        pypi_requirement("absl/testing:absltest"),
        pypi_requirement("absl/testing:parameterized"),
        pypi_requirement("jax"),
        pypi_requirement("jax/experimental:layout"),
        pypi_requirement("numpy"),
    ],
)

tpu_py_strict_test(
    name = "sc_coo_to_csr_test",
    srcs = ["sc_coo_to_csr_test.py"],
    deps = [
        "//jax_tpu_embedding/spax/primitives",
        "//third_party/jax:tpu_support",
        pypi_requirement("absl/testing:absltest"),
        pypi_requirement("jax"),
        pypi_requirement("numpy"),
    ],
)

tpu_py_strict_test(
    name = "sc_sort_lexicographic_test",
    srcs = ["sc_sort_lexicographic_test.py"],
    deps = [
        "//jax_tpu_embedding/spax/primitives",
        "//third_party/jax:tpu_support",
        pypi_requirement("absl/testing:absltest"),
        pypi_requirement("jax"),
        pypi_requirement("numpy"),
    ],
)
