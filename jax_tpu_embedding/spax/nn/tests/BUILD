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
load("//jax_tpu_embedding/sparsecore:jax_tpu_embedding.bzl", "tpu_py_test")
load("//third_party/bazel/python:pypi.bzl", "pypi_requirement")
load("//third_party/bazel/python:pytype.bzl", "py_test")

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//jax_tpu_embedding/spax:__subpackages__"],
)

py_test(
    name = "combiner_test",
    timeout = "short",
    srcs = ["combiner_test.py"],
    type_checking = True,
    deps = [
        "//jax_tpu_embedding/spax/nn:combiner",
        pypi_requirement("absl/testing:absltest"),
    ],
)

py_test(
    name = "quantization_test",
    timeout = "short",
    srcs = ["quantization_test.py"],
    type_checking = True,
    deps = [
        "//jax_tpu_embedding/sparsecore/lib/nn:quantization_spec",
        "//jax_tpu_embedding/spax/nn:quantization",
        pypi_requirement("absl/testing:absltest"),
        pypi_requirement("absl/testing:parameterized"),
        pypi_requirement("jax"),
        pypi_requirement("numpy"),
    ],
)

py_test(
    name = "sharding_test",
    timeout = "short",
    srcs = ["sharding_test.py"],
    type_checking = True,
    deps = [
        "//jax_tpu_embedding/spax/nn:sharding",
        "//jax_tpu_embedding/spax/optimizer",
        pypi_requirement("absl/testing:absltest"),
        pypi_requirement("absl/testing:parameterized"),
        pypi_requirement("jax"),
        pypi_requirement("numpy"),
    ],
)

py_test(
    name = "strategy_context_test",
    timeout = "short",
    srcs = ["strategy_context_test.py"],
    type_checking = True,
    deps = [
        "//jax_tpu_embedding/spax/nn:strategy",
        pypi_requirement("absl/testing:absltest"),
        pypi_requirement("jax"),
    ],
)

py_test(
    name = "dense_test",
    timeout = "short",
    srcs = ["dense_test.py"],
    type_checking = True,
    deps = [
        "//jax_tpu_embedding/spax/nn:sharding",
        "//jax_tpu_embedding/spax/nn:strategy",
        "//jax_tpu_embedding/spax/optimizer:sgd",
        pypi_requirement("absl/testing:absltest"),
        pypi_requirement("jax"),
        pypi_requirement("numpy"),
    ],
)

py_test(
    name = "ragged_test",
    timeout = "short",
    srcs = ["ragged_test.py"],
    type_checking = True,
    deps = [
        "//jax_tpu_embedding/spax/nn:sharding",
        "//jax_tpu_embedding/spax/nn:strategy",
        "//jax_tpu_embedding/spax/optimizer:sgd",
        pypi_requirement("absl/testing:absltest"),
        pypi_requirement("jax"),
        pypi_requirement("numpy"),
    ],
)

py_test(
    name = "csr_test",
    timeout = "short",
    srcs = ["csr_test.py"],
    type_checking = True,
    deps = [
        "//jax_tpu_embedding/spax/nn:sharding",
        "//jax_tpu_embedding/spax/nn:strategy",
        "//jax_tpu_embedding/spax/nn/strategy:csr",
        "//jax_tpu_embedding/spax/optimizer",
        pypi_requirement("absl/testing:absltest"),
        pypi_requirement("absl/testing:parameterized"),
        pypi_requirement("jax"),
        pypi_requirement("numpy"),
    ],
)

py_test(
    name = "serving_test",
    timeout = "moderate",
    srcs = ["serving_test.py"],
    type_checking = True,
    deps = [
        "//jax_tpu_embedding/spax/nn",
        "//jax_tpu_embedding/spax/nn:sharding",
        "//jax_tpu_embedding/spax/nn:strategy",
        "//jax_tpu_embedding/spax/optimizer:sgd",
        pypi_requirement("absl/testing:absltest"),
        pypi_requirement("absl/testing:parameterized"),
        pypi_requirement("jax"),
        pypi_requirement("numpy"),
    ],
)

py_test(
    name = "serving_fixtures_test",
    timeout = "short",
    srcs = ["serving_fixtures_test.py"],
    type_checking = True,
    deps = [
        "//jax_tpu_embedding/spax/nn",
        "//jax_tpu_embedding/spax/testing:serving_fixtures",
        pypi_requirement("absl/testing:absltest"),
        pypi_requirement("absl/testing:parameterized"),
        pypi_requirement("jax"),
        pypi_requirement("numpy"),
    ],
)

tpu_py_test(
    name = "serving_tpu_test",
    srcs = ["serving_tpu_test.py"],
    shard_count = 4,
    deps = [
        "//jax_tpu_embedding/spax/nn",
        "//jax_tpu_embedding/spax/testing",
        "//jax_tpu_embedding/spax/testing:serving_fixtures",
        "//third_party/jax:tpu_support",
        pypi_requirement("absl/testing:absltest"),
        pypi_requirement("absl/testing:parameterized"),
        pypi_requirement("jax"),
        pypi_requirement("numpy"),
    ],
)

py_test(
    name = "pallas_serving_test",
    srcs = ["pallas_serving_test.py"],
    type_checking = True,
    deps = [
        "//jax_tpu_embedding/spax/nn",
        "//jax_tpu_embedding/spax/optimizer:sgd",
        pypi_requirement("absl/testing:absltest"),
        pypi_requirement("absl/testing:parameterized"),
        pypi_requirement("jax"),
        pypi_requirement("numpy"),
    ],
)

tpu_py_test(
    name = "pallas_serving_tpu_test",
    timeout = "short",
    srcs = ["pallas_serving_tpu_test.py"],
    deps = [
        "//jax_tpu_embedding/spax/nn",
        "//jax_tpu_embedding/spax/testing",
        "//jax_tpu_embedding/spax/testing:serving_fixtures",
        "//third_party/jax:tpu_support",
        pypi_requirement("absl/testing:absltest"),
        pypi_requirement("absl/testing:parameterized"),
        pypi_requirement("jax"),
        pypi_requirement("numpy"),
    ],
)

py_test(
    name = "core_test",
    timeout = "short",
    srcs = ["core_test.py"],
    type_checking = True,
    deps = [
        "//jax_tpu_embedding/sparsecore/lib/nn:quantization_spec",
        "//jax_tpu_embedding/spax/nn",
        "//jax_tpu_embedding/spax/optimizer",
        pypi_requirement("absl/testing:absltest"),
        pypi_requirement("jax"),
        pypi_requirement("numpy"),
    ],
)

py_test(
    name = "core_sharding_test",
    timeout = "short",
    srcs = ["core_sharding_test.py"],
    type_checking = True,
    deps = [
        "//jax_tpu_embedding/sparsecore/lib/nn:quantization_spec",
        "//jax_tpu_embedding/spax/nn",
        "//jax_tpu_embedding/spax/optimizer",
        pypi_requirement("absl/testing:absltest"),
        pypi_requirement("jax"),
        pypi_requirement("numpy"),
    ],
)

tpu_py_test(
    name = "sharded_embedding_test",
    srcs = ["sharded_embedding_test.py"],
    deps = [
        "//jax_tpu_embedding/spax/nn",
        "//jax_tpu_embedding/spax/optimizer",
        "//jax_tpu_embedding/spax/testing",
        "//third_party/jax:tpu_support",
        pypi_requirement("absl/testing:absltest"),
        pypi_requirement("jax"),
        pypi_requirement("jax/experimental:layout"),
        pypi_requirement("numpy"),
        pypi_requirement("optax"),
    ],
)

tpu_py_test(
    name = "sparse_map_embedding_test",
    timeout = "long",
    srcs = ["sparse_map_embedding_test.py"],
    # Each case compiles a sharded CSR lookup or update (~15-30 s); sharding
    # keeps every shard well under the default test timeout.
    shard_count = 4,
    deps = [
        "//jax_tpu_embedding/spax/examples/sharded:toy_model_sharded_sparse_map_row",
        "//jax_tpu_embedding/spax/nn",
        "//jax_tpu_embedding/spax/optimizer",
        "//jax_tpu_embedding/spax/testing",
        "//third_party/jax:tpu_support",
        pypi_requirement("absl/testing:absltest"),
        pypi_requirement("absl/testing:parameterized"),
        pypi_requirement("jax"),
        pypi_requirement("jax/experimental:layout"),
        pypi_requirement("numpy"),
    ],
)

tpu_py_test(
    name = "quantization_tpu_test",
    srcs = ["quantization_tpu_test.py"],
    deps = [
        "//jax_tpu_embedding/sparsecore/lib/nn:quantization_spec",
        "//jax_tpu_embedding/spax/examples/sharded:toy_model_sharded_sparse_map_row",
        "//jax_tpu_embedding/spax/nn",
        "//jax_tpu_embedding/spax/optimizer",
        "//jax_tpu_embedding/spax/testing",
        "//third_party/jax:tpu_support",
        pypi_requirement("absl/testing:absltest"),
        pypi_requirement("jax"),
        pypi_requirement("jax/experimental:layout"),
        pypi_requirement("numpy"),
    ],
)
