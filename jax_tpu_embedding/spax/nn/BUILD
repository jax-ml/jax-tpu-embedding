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
    name = "nn",
    srcs = ["__init__.py"],
    type_checking = True,
    visibility = ["//visibility:public"],
    deps = [
        ":collectives",
        ":combiner",
        ":core",
        ":sharding",
        ":strategy",
    ],
)

py_library(
    name = "quantization",
    srcs = ["quantization.py"],
    type_checking = True,
    deps = [
        "//jax_tpu_embedding/sparsecore/lib/nn:quantization_spec",
        pypi_requirement("jax"),
    ],
)

py_library(
    name = "sc_region",
    srcs = ["sc_region.py"],
    type_checking = True,
)

py_library(
    name = "collectives",
    srcs = ["collectives.py"],
    type_checking = True,
    deps = [
        ":sc_region",
        pypi_requirement("jax"),
    ],
)

py_library(
    name = "combiner",
    srcs = ["combiner.py"],
    type_checking = True,
)

py_library(
    name = "sharding",
    srcs = ["sharding.py"],
    type_checking = True,
    deps = [
        "//jax_tpu_embedding/spax/optimizer:base",
        "//jax_tpu_embedding/spax/primitives",
        pypi_requirement("jax"),
        pypi_requirement("numpy"),
    ],
)

alias(
    name = "strategy",
    actual = "//jax_tpu_embedding/spax/nn/strategy",
)

py_library(
    name = "core",
    srcs = ["core.py"],
    type_checking = True,
    deps = [
        ":combiner",
        ":quantization",
        ":sc_region",
        ":sharding",
        ":strategy",
        "//jax_tpu_embedding/sparsecore/lib/nn:quantization_spec",
        "//jax_tpu_embedding/spax/optimizer:base",
        pypi_requirement("jax"),
    ],
)
