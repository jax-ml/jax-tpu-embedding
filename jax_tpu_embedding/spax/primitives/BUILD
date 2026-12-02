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
load("//third_party/bazel/python:pypi.bzl", "pypi_requirement")
load("//third_party/bazel/python:pytype.bzl", "py_library")

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//jax_tpu_embedding/spax:__subpackages__"],
)

py_library(
    name = "primitives",
    srcs = ["__init__.py"],
    type_checking = True,
    visibility = ["//visibility:public"],
    deps = [
        ":bounded_shape",
        ":dynamic_slice_csr",
        ":sc_all_to_all",
        ":sc_bincount",
        ":sc_coo_to_csr",
        ":sc_gather",
        ":sc_sort_lexicographic",
        ":sc_sparse_gather",
        ":sparse_iota",
        ":sparse_map_row",
    ],
)

py_library(
    name = "sc_coo_to_csr",
    srcs = ["sc_coo_to_csr.py"],
    type_checking = True,
    deps = [
        pypi_requirement("jax"),
        pypi_requirement("jax/extend"),
        pypi_requirement("jax/extend/mlir:ir"),
        pypi_requirement("jax/extend/mlir/dialects:stablehlo_dialect"),
    ],
)

py_library(
    name = "sc_sort_lexicographic",
    srcs = ["sc_sort_lexicographic.py"],
    type_checking = True,
    deps = [
        pypi_requirement("jax"),
        pypi_requirement("jax/extend"),
        pypi_requirement("jax/extend/mlir:ir"),
        pypi_requirement("jax/extend/mlir/dialects:stablehlo_dialect"),
    ],
)

py_library(
    name = "bounded_shape",
    srcs = ["bounded_shape.py"],
    type_checking = True,
    deps = [
        pypi_requirement("jax"),
        pypi_requirement("jax/extend/mlir:ir"),
    ],
)

py_library(
    name = "dynamic_slice_csr",
    srcs = ["dynamic_slice_csr.py"],
    type_checking = True,
    deps = [
        pypi_requirement("jax"),
        pypi_requirement("jax/extend"),
    ],
)

py_library(
    name = "sc_all_to_all",
    srcs = ["sc_all_to_all.py"],
    type_checking = True,
    deps = [
        pypi_requirement("jax"),
        pypi_requirement("jax/extend"),
        pypi_requirement("jax/extend/mlir:ir"),
        pypi_requirement("jax/extend/mlir/dialects:stablehlo_dialect"),
    ],
)

py_library(
    name = "sc_gather",
    srcs = [
        "sc_gather.py",
        "sc_scatter.py",
    ],
    type_checking = True,
    deps = [
        pypi_requirement("jax"),
        pypi_requirement("jax/extend"),
        pypi_requirement("jax/extend/mlir:ir"),
        pypi_requirement("jax/extend/mlir/dialects:stablehlo_dialect"),
    ],
)

alias(
    name = "sc_scatter",
    actual = ":sc_gather",
)

py_library(
    name = "sc_bincount",
    srcs = ["sc_bincount.py"],
    type_checking = True,
    deps = [
        ":sc_scatter",
        pypi_requirement("jax"),
    ],
)

py_library(
    name = "sc_sparse_gather",
    srcs = ["sc_sparse_gather.py"],
    type_checking = True,
    deps = [
        pypi_requirement("jax"),
        pypi_requirement("jax/extend"),
        pypi_requirement("jax/extend/mlir/dialects:stablehlo_dialect"),
    ],
)

py_library(
    name = "sparse_map_row",
    srcs = ["sparse_map_row.py"],
    type_checking = True,
    deps = [
        pypi_requirement("jax"),
        pypi_requirement("jax/extend"),
        pypi_requirement("jax/extend:source_info_util"),
        pypi_requirement("jax/extend/mlir:ir"),
        pypi_requirement("jax/extend/mlir/dialects:func_dialect"),
        pypi_requirement("jax/extend/mlir/dialects:stablehlo_dialect"),
    ],
)

py_library(
    name = "sparse_iota",
    srcs = ["sparse_iota.py"],
    type_checking = True,
    deps = [
        pypi_requirement("jax"),
        pypi_requirement("jax/extend"),
    ],
)
