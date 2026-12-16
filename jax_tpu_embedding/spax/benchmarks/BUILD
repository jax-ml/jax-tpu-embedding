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
load("//third_party/bazel/python:pytype.bzl", "py_binary", "py_library", "py_test")

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//jax_tpu_embedding/spax:__subpackages__"],
)

py_library(
    name = "serving_bench_lib",
    srcs = ["serving_bench.py"],
    type_checking = True,
    deps = [
        "//jax_tpu_embedding/spax/nn",
        "//jax_tpu_embedding/spax/testing:serving_fixtures",
        pypi_requirement("absl:app"),
        pypi_requirement("absl/flags"),
        pypi_requirement("absl/logging"),
        pypi_requirement("jax"),
        pypi_requirement("numpy"),
    ],
)

py_binary(
    name = "serving_bench",
    srcs = ["serving_bench.py"],
    type_checking = True,
    deps = [
        "//jax_tpu_embedding/spax/nn",
        "//jax_tpu_embedding/spax/testing:serving_fixtures",
        "//third_party/jax:tpu_support",
        pypi_requirement("absl:app"),
        pypi_requirement("absl/flags"),
        pypi_requirement("absl/logging"),
        pypi_requirement("jax"),
        pypi_requirement("numpy"),
    ],
)

py_test(
    name = "serving_bench_test",
    timeout = "short",
    srcs = ["serving_bench_test.py"],
    type_checking = True,
    deps = [
        ":serving_bench_lib",
        "//jax_tpu_embedding/spax/testing:serving_fixtures",
        pypi_requirement("absl/testing:absltest"),
        pypi_requirement("absl/testing:parameterized"),
    ],
)
