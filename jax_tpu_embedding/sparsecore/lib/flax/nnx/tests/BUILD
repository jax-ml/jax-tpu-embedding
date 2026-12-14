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

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//visibility:private"],
)

tpu_py_strict_test(
    name = "autograd_test",
    timeout = "short",
    srcs = [
        "autograd_test.py",
    ],
    deps = [
        "//jax_tpu_embedding/sparsecore/examples/models/shakespeare:config",
        "//jax_tpu_embedding/sparsecore/examples/models/shakespeare:flax_nnx_model",
        "//jax_tpu_embedding/sparsecore/lib/flax/nnx:embed",
        "//jax_tpu_embedding/sparsecore/lib/nn:embedding",
        "//third_party/jax:tpu_support",
        pypi_requirement("absl/flags"),
        pypi_requirement("absl/logging"),
        pypi_requirement("absl/testing:absltest"),
        pypi_requirement("flax/nnx:v1"),
        pypi_requirement("jax"),
        pypi_requirement("numpy"),
        pypi_requirement("optax"),
    ],
)

tpu_py_strict_test(
    name = "embed_test",
    srcs = ["embed_test.py"],
    deps = [
        "//jax_tpu_embedding/sparsecore/lib/flax/nnx:embed",
        "//jax_tpu_embedding/sparsecore/lib/nn:embedding",
        "//jax_tpu_embedding/sparsecore/lib/nn:embedding_spec",
        "//jax_tpu_embedding/sparsecore/lib/nn/tests:test_utils",
        "//jax_tpu_embedding/sparsecore/utils",
        "//third_party/jax:tpu_support",
        pypi_requirement("absl/testing:absltest"),
        pypi_requirement("absl/testing:parameterized"),
        pypi_requirement("flax/nnx:v1"),
        pypi_requirement("jax"),
        pypi_requirement("numpy"),
        pypi_requirement("portpicker"),
    ],
)

tpu_py_strict_test(
    name = "checkpoint_utils_test",
    timeout = "short",
    srcs = ["checkpoint_utils_test.py"],
    deps = [
        "//jax_tpu_embedding/sparsecore/lib/flax/nnx:checkpoint_utils",
        "//jax_tpu_embedding/sparsecore/lib/nn:embedding",
        "//jax_tpu_embedding/sparsecore/lib/nn:embedding_spec",
        "//jax_tpu_embedding/sparsecore/lib/nn:table_stacking",
        "//jax_tpu_embedding/sparsecore/lib/proto:embedding_spec_py_pb2",
        "//third_party/jax:tpu_support",  # buildcleaner: keep
        pypi_requirement("absl/flags"),
        pypi_requirement("absl/testing:absltest"),
        pypi_requirement("absl/testing:parameterized"),
        pypi_requirement("etils/epath"),
        pypi_requirement("jax"),
        pypi_requirement("orbax/checkpoint"),
    ],
)
