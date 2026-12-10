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
load("//jax_tpu_embedding/sparsecore:jax_tpu_embedding.bzl", "CORE_USERS", "EXTERNAL_USERS", "tpu_py_strict_test")
load("//third_party/bazel/python:pypi.bzl", "pypi_requirement")
load("//third_party/bazel/python:pytype.bzl", "py_binary", "py_library", "py_test")

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//visibility:private"],
)

py_test(
    name = "preprocess_sparse_dense_matmul_input_test",
    srcs = [
        "preprocess_sparse_dense_matmul_input_test.py",
    ],
    env = {"JAX_PLATFORMS": "cpu"},
    type_checking = True,
    deps = [
        "//jax_tpu_embedding/sparsecore/lib/core:input_preprocessing",
        "//jax_tpu_embedding/sparsecore/lib/core/tests:test_utils",
        "//jax_tpu_embedding/sparsecore/lib/nn:embedding",
        "//jax_tpu_embedding/sparsecore/lib/nn:embedding_spec",
        pypi_requirement("absl/testing:absltest"),
        pypi_requirement("absl/testing:parameterized"),
        pypi_requirement("jax"),
        pypi_requirement("numpy"),
    ],
)

py_binary(
    name = "preprocess_input_benchmarks",
    srcs = ["preprocess_input_benchmarks.py"],
    type_checking = True,
    visibility = CORE_USERS,
    deps = [
        "//jax_tpu_embedding/sparsecore/lib/core:pybind_input_preprocessing",
        "//jax_tpu_embedding/sparsecore/lib/nn:embedding",
        "//jax_tpu_embedding/sparsecore/lib/nn:embedding_spec",
        pypi_requirement("absl:app"),
        pypi_requirement("absl/flags"),
        pypi_requirement("google_benchmark"),
        pypi_requirement("numpy"),
        pypi_requirement("portpicker"),
    ],
)

# Verify that the benchmarks run for small values of (#features, #samples).
#
# (Uses default value for num_features and num_samples ignoring the args below.)
py_test(
    name = "preprocess_input_benchmarks_test",
    srcs = ["preprocess_input_benchmarks.py"],
    args = [
        "--num_features=5",
        "--num_samples=160",
    ],
    env = {"JAX_PLATFORMS": "cpu"},
    main = "preprocess_input_benchmarks.py",
    type_checking = True,
    deps = [
        "//jax_tpu_embedding/sparsecore/lib/core:pybind_input_preprocessing",
        "//jax_tpu_embedding/sparsecore/lib/nn:embedding",
        "//jax_tpu_embedding/sparsecore/lib/nn:embedding_spec",
        pypi_requirement("absl:app"),
        pypi_requirement("absl/flags"),
        pypi_requirement("google_benchmark"),
        pypi_requirement("numpy"),
        pypi_requirement("portpicker"),
    ],
)

py_library(
    name = "test_utils",
    testonly = 1,
    srcs = ["test_utils.py"],
    type_checking = True,
    visibility = EXTERNAL_USERS,
    deps = [
        "//jax_tpu_embedding/sparsecore/lib/nn:embedding_spec",
        pypi_requirement("absl/testing:absltest"),
        pypi_requirement("einops"),
        pypi_requirement("jax"),
        pypi_requirement("numpy"),
    ],
)

py_test(
    name = "test_utils_test",
    srcs = ["test_utils_test.py"],
    env = {"JAX_PLATFORMS": "cpu"},
    type_checking = True,
    deps = [
        ":test_utils",
        pypi_requirement("absl/testing:absltest"),
        pypi_requirement("absl/testing:parameterized"),
        pypi_requirement("einops"),
        pypi_requirement("jax"),
        pypi_requirement("numpy"),
    ],
)

py_test(
    name = "tpu_sparse_dense_matmul_test",
    srcs = [
        "tpu_sparse_dense_matmul_test.py",
    ],
    args = [
        # TPU chip configuration,
        "--xla_sc_pack_quantization_compute=true",
    ],
    main = "tpu_sparse_dense_matmul_test.py",
    tags = [
        "exclusive-if-local",
        "requires-tpu",
    ],
    type_checking = True,
    deps = [
        ":test_utils",
        "//jax_tpu_embedding/sparsecore/lib/nn:embedding",
        "//jax_tpu_embedding/sparsecore/lib/nn:embedding_spec",
        "//jax_tpu_embedding/sparsecore/utils",
        "//third_party/jax:tpu_support",
        pypi_requirement("absl/testing:absltest"),
        pypi_requirement("absl/testing:parameterized"),
        pypi_requirement("jax"),
        pypi_requirement("numpy"),
    ],
)

# copybara:uncomment_begin(internal)
# # Not exported: the test enables FDO statistic calculation with an internal TPU
# # compiler flag.
# py_test(
#     name = "tpu_sparse_dense_matmul_with_fdo_statistics_test",
#     srcs = [
#         "tpu_sparse_dense_matmul_with_fdo_statistics_test.py",
#     ],
#     args = [
#         # TPU chip configuration,
#         "--xla_tpu_sc_enable_fdo_statistic_calculation=true",
#     ],
#     main = "tpu_sparse_dense_matmul_with_fdo_statistics_test.py",
#     tags = [
#         "exclusive-if-local",
#         "requires-tpu",
#     ],
#     type_checking = True,
#     deps = [
#         ":test_utils",
#         "//jax_tpu_embedding/sparsecore/lib/nn:embedding",
#         "//jax_tpu_embedding/sparsecore/lib/nn:embedding_spec",
#         "//jax_tpu_embedding/sparsecore/utils",
#         "//third_party/jax:tpu_support",
#         pypi_requirement("absl/testing:absltest"),
#         pypi_requirement("absl/testing:parameterized"),
#         pypi_requirement("jax"),
#         pypi_requirement("numpy"),
#     ],
# )
# copybara:uncomment_end

py_test(
    name = "tpu_sparse_dense_matmul_grad_test",
    srcs = [
        "tpu_sparse_dense_matmul_grad_test.py",
    ],
    args = [
        # TPU chip configuration,
    ],
    main = "tpu_sparse_dense_matmul_grad_test.py",
    shard_count = 8,
    tags = [
        "exclusive-if-local",
        "requires-tpu",
    ],
    type_checking = True,
    deps = [
        ":test_utils",
        "//jax_tpu_embedding/sparsecore/lib/nn:embedding",
        "//jax_tpu_embedding/sparsecore/lib/nn:embedding_spec",
        "//jax_tpu_embedding/sparsecore/lib/nn:table_stacking",
        "//jax_tpu_embedding/sparsecore/utils",
        "//third_party/jax:tpu_support",
        pypi_requirement("absl/testing:absltest"),
        pypi_requirement("absl/testing:parameterized"),  # buildcleaner: keep
        pypi_requirement("jax"),
        pypi_requirement("numpy"),
    ],
)

tpu_py_strict_test(
    name = "embedding_test",
    srcs = [
        "embedding_test.py",
    ],
    deps = [
        ":test_utils",
        "//jax_tpu_embedding/sparsecore/lib/core/tests:test_utils",
        "//jax_tpu_embedding/sparsecore/lib/nn:embedding",
        "//jax_tpu_embedding/sparsecore/lib/nn:embedding_spec",
        "//jax_tpu_embedding/sparsecore/lib/proto:embedding_spec_py_pb2",
        "//jax_tpu_embedding/sparsecore/utils",
        "//third_party/jax:tpu_support",
        pypi_requirement("absl/testing:absltest"),
        pypi_requirement("absl/testing:parameterized"),
        pypi_requirement("google/protobuf"),
        pypi_requirement("jax"),
        pypi_requirement("numpy"),
    ],
)

tpu_py_strict_test(
    name = "table_stacking_test",
    srcs = [
        "table_stacking_test.py",
    ],
    deps = [
        ":test_utils",
        "//jax_tpu_embedding/sparsecore/lib/nn:embedding",
        "//jax_tpu_embedding/sparsecore/lib/nn:embedding_spec",
        "//jax_tpu_embedding/sparsecore/lib/nn:table_stacking",
        "//jax_tpu_embedding/sparsecore/utils",
        "//third_party/jax:tpu_support",
        pypi_requirement("absl/logging"),
        pypi_requirement("absl/testing:absltest"),
        pypi_requirement("absl/testing:parameterized"),
        pypi_requirement("chex"),
        pypi_requirement("jax"),
    ],
)

py_test(
    name = "embedding_spec_test",
    srcs = ["embedding_spec_test.py"],
    env = {"JAX_PLATFORMS": "cpu"},
    type_checking = True,
    deps = [
        "//jax_tpu_embedding/sparsecore/lib/core/primitives:sparse_dense_matmul_grad_with_adagrad",
        "//jax_tpu_embedding/sparsecore/lib/core/primitives:sparse_dense_matmul_grad_with_adagrad_momentum",
        "//jax_tpu_embedding/sparsecore/lib/core/primitives:sparse_dense_matmul_grad_with_f2a",
        "//jax_tpu_embedding/sparsecore/lib/core/primitives:sparse_dense_matmul_grad_with_ftrl",
        "//jax_tpu_embedding/sparsecore/lib/core/primitives:sparse_dense_matmul_grad_with_laprop",
        "//jax_tpu_embedding/sparsecore/lib/nn:embedding",
        "//jax_tpu_embedding/sparsecore/lib/nn:embedding_spec",
        "//jax_tpu_embedding/sparsecore/lib/proto:embedding_spec_py_pb2",
        pypi_requirement("absl/testing:absltest"),
        pypi_requirement("jax"),
        pypi_requirement("optax/schedules"),
    ],
)

py_test(
    name = "table_stacking_local_view_test",
    srcs = ["table_stacking_local_view_test.py"],
    env = {"JAX_PLATFORMS": "cpu"},
    type_checking = True,
    deps = [
        "//jax_tpu_embedding/sparsecore/lib/nn:embedding_spec",
        "//jax_tpu_embedding/sparsecore/lib/nn:table_stacking",
        pypi_requirement("absl/testing:absltest"),
        pypi_requirement("absl/testing:parameterized"),
        pypi_requirement("flax:core"),
        pypi_requirement("jax"),
        pypi_requirement("numpy"),
    ],
)

tpu_py_strict_test(
    name = "minibatching_test",
    srcs = ["minibatching_test.py"],
    deps = [
        ":test_utils",
        "//jax_tpu_embedding/sparsecore/lib/nn:embedding",
        "//jax_tpu_embedding/sparsecore/lib/nn:embedding_spec",
        "//jax_tpu_embedding/sparsecore/utils",
        "//third_party/jax:tpu_support",
        pypi_requirement("absl/testing:absltest"),
        pypi_requirement("jax"),
        pypi_requirement("numpy"),
        pypi_requirement("portpicker"),
    ],
)

py_test(
    name = "custom_optimizer_lowering_test",
    srcs = ["custom_optimizer_lowering_test.py"],
    env = {"JAX_PLATFORMS": "cpu"},
    type_checking = True,
    deps = [
        "//jax_tpu_embedding/sparsecore/lib/nn:custom_optimizer_lowering",
        pypi_requirement("absl/testing:absltest"),
        pypi_requirement("absl/testing:parameterized"),
        pypi_requirement("jax"),
    ],
)

py_test(
    name = "embedding_pipelining_utils_test",
    srcs = ["embedding_pipelining_utils_test.py"],
    env = {"JAX_PLATFORMS": "cpu"},
    type_checking = True,
    deps = [
        "//jax_tpu_embedding/sparsecore/lib/nn:embedding_pipelining_utils",
        pypi_requirement("absl/testing:absltest"),
        pypi_requirement("absl/testing:parameterized"),
        pypi_requirement("jax"),
        pypi_requirement("jax/experimental:layout"),
        pypi_requirement("numpy"),
    ],
)

py_test(
    name = "large_table_test",
    size = "large",
    timeout = "long",
    srcs = ["large_table_test.py"],
    args = [
        # TPU chip configuration,
    ],
    main = "large_table_test.py",
    shard_count = 8,
    tags = [
        "exclusive-if-local",
        "nopresubmit",
        "requires-accel-hbm",
        "requires-tpu",
    ],
    type_checking = True,
    deps = [
        "//jax_tpu_embedding/sparsecore/lib/nn:embedding",
        "//jax_tpu_embedding/sparsecore/lib/nn:embedding_spec",
        "//jax_tpu_embedding/sparsecore/utils",
        "//third_party/jax:tpu_support",
        pypi_requirement("absl/testing:absltest"),
        pypi_requirement("absl/testing:parameterized"),
        pypi_requirement("jax"),
        pypi_requirement("numpy"),
        pypi_requirement("orbax/checkpoint"),
    ],
)
