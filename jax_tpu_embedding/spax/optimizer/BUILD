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
    name = "optimizer",
    srcs = ["__init__.py"],
    type_checking = True,
    visibility = ["//visibility:public"],
    deps = [
        ":adagrad",
        ":adam",
        ":base",
        ":ftrl",
        ":sgd",
    ],
)

py_library(
    name = "base",
    srcs = ["base.py"],
    type_checking = True,
    deps = [
        pypi_requirement("jax"),
    ],
)

py_library(
    name = "sgd",
    srcs = ["sgd.py"],
    type_checking = True,
    deps = [
        ":base",
        "//jax_tpu_embedding/spax/primitives",
        pypi_requirement("jax"),
    ],
)

py_library(
    name = "adagrad",
    srcs = ["adagrad.py"],
    type_checking = True,
    deps = [
        ":base",
        "//jax_tpu_embedding/spax/primitives",
        pypi_requirement("jax"),
    ],
)

py_library(
    name = "adam",
    srcs = ["adam.py"],
    type_checking = True,
    deps = [
        ":base",
        "//jax_tpu_embedding/spax/primitives",
        pypi_requirement("jax"),
    ],
)

py_library(
    name = "ftrl",
    srcs = ["ftrl.py"],
    type_checking = True,
    deps = [
        ":base",
        "//jax_tpu_embedding/spax/primitives",
        pypi_requirement("jax"),
    ],
)
