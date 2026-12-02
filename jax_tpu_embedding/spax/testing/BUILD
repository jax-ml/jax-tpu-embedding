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
    name = "testing",
    srcs = ["__init__.py"],
    type_checking = True,
    deps = [
        ":test_util",
    ],
)

py_library(
    name = "test_util",
    srcs = ["test_util.py"],
    type_checking = True,
    deps = [
        pypi_requirement("jax"),
        pypi_requirement("numpy"),
    ],
)

py_library(
    name = "serving_fixtures",
    srcs = ["serving_fixtures.py"],
    type_checking = True,
    deps = [
        pypi_requirement("jax"),
        pypi_requirement("jax/experimental:layout"),
        pypi_requirement("numpy"),
    ],
)
