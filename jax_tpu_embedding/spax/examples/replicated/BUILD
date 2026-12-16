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
load("//third_party/bazel/python:pytype.bzl", "py_binary")

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//jax_tpu_embedding/spax:__subpackages__"],
)

tpu_py_strict_test(
    name = "toy_model_test",
    timeout = "short",
    srcs = ["toy_model.py"],
    args = [
        # "--vmodule=toy_model=1",
    ],
    main = "toy_model.py",
    deps = [
        "//jax_tpu_embedding/spax/nn",
        "//jax_tpu_embedding/spax/optimizer",
        "//third_party/jax:tpu_support",
        pypi_requirement("absl:app"),
        pypi_requirement("absl/logging"),
        pypi_requirement("jax"),
        pypi_requirement("jax/experimental:layout"),
    ],
)

tpu_py_strict_test(
    name = "toy_model_autograd_test",
    timeout = "short",
    srcs = ["toy_model_autograd.py"],
    args = [
        # "--vmodule=toy_model_autograd=1",
    ],
    main = "toy_model_autograd.py",
    deps = [
        "//jax_tpu_embedding/spax/nn",
        "//jax_tpu_embedding/spax/optimizer",
        "//third_party/jax:tpu_support",
        pypi_requirement("absl:app"),
        pypi_requirement("absl/logging"),
        pypi_requirement("jax"),
        pypi_requirement("jax/experimental:layout"),
    ],
)

tpu_py_strict_test(
    name = "toy_model_manualgrad_test",
    timeout = "short",
    srcs = ["toy_model_manualgrad.py"],
    args = [
        # "--vmodule=toy_model_manualgrad=1",
    ],
    main = "toy_model_manualgrad.py",
    deps = [
        "//jax_tpu_embedding/spax/nn",
        "//jax_tpu_embedding/spax/optimizer",
        "//third_party/jax:tpu_support",
        pypi_requirement("absl:app"),
        pypi_requirement("absl/logging"),
        pypi_requirement("jax"),
        pypi_requirement("jax/experimental:layout"),
    ],
)

tpu_py_strict_test(
    name = "toy_autograd_table_stacked_test",
    srcs = ["toy_autograd_table_stacked.py"],
    args = [
        # "--vmodule=toy_autograd_table_stacked=1",
    ],
    main = "toy_autograd_table_stacked.py",
    deps = [
        "//jax_tpu_embedding/sparsecore/lib/nn:embedding",
        "//jax_tpu_embedding/sparsecore/lib/nn:embedding_pipelining_utils",
        "//jax_tpu_embedding/sparsecore/lib/nn:embedding_spec",
        "//jax_tpu_embedding/spax/nn",
        "//jax_tpu_embedding/spax/optimizer",
        "//third_party/jax:tpu_support",
        pypi_requirement("absl:app"),
        pypi_requirement("absl/logging"),
        pypi_requirement("flax:core"),
        pypi_requirement("jax"),
        pypi_requirement("numpy"),
    ],
)

tpu_py_strict_test(
    name = "toy_rep_standard_test",
    timeout = "short",
    srcs = ["toy_rep_standard.py"],
    args = [
        # "--vmodule=toy_rep_standard=1",
    ],
    main = "toy_rep_standard.py",
    deps = [
        "//jax_tpu_embedding/sparsecore/lib/nn:embedding",
        "//jax_tpu_embedding/sparsecore/lib/nn:embedding_spec",
        "//jax_tpu_embedding/spax/nn",
        "//jax_tpu_embedding/spax/optimizer",
        "//third_party/jax:tpu_support",
        pypi_requirement("absl:app"),
        pypi_requirement("absl/logging"),
        pypi_requirement("flax:core"),
        pypi_requirement("jax"),
        pypi_requirement("numpy"),
    ],
)

tpu_py_strict_test(
    name = "toy_rep_standard_univalent_test",
    timeout = "short",
    srcs = ["toy_rep_standard_univalent.py"],
    args = [
        # "--vmodule=toy_rep_standard_univalent=1",
    ],
    main = "toy_rep_standard_univalent.py",
    deps = [
        "//jax_tpu_embedding/sparsecore/lib/nn:embedding",
        "//jax_tpu_embedding/sparsecore/lib/nn:embedding_spec",
        "//jax_tpu_embedding/spax/nn",
        "//jax_tpu_embedding/spax/optimizer",
        "//third_party/jax:tpu_support",
        pypi_requirement("absl:app"),
        pypi_requirement("absl/logging"),
        pypi_requirement("flax:core"),
        pypi_requirement("jax"),
        pypi_requirement("numpy"),
    ],
)

tpu_py_strict_test(
    name = "toy_rep_ragged_test",
    timeout = "short",
    srcs = ["toy_rep_ragged.py"],
    args = [
        # "--vmodule=toy_rep_ragged=1",
    ],
    main = "toy_rep_ragged.py",
    deps = [
        "//jax_tpu_embedding/sparsecore/lib/nn:embedding",
        "//jax_tpu_embedding/sparsecore/lib/nn:embedding_spec",
        "//jax_tpu_embedding/spax/nn",
        "//jax_tpu_embedding/spax/optimizer",
        "//third_party/jax:tpu_support",
        pypi_requirement("absl:app"),
        pypi_requirement("absl/logging"),
        pypi_requirement("flax:core"),
        pypi_requirement("jax"),
        pypi_requirement("numpy"),
    ],
)

py_binary(
    name = "toy_model",
    srcs = ["toy_model.py"],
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
    ],
)

py_binary(
    name = "toy_model_autograd",
    srcs = ["toy_model_autograd.py"],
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
    ],
)

py_binary(
    name = "toy_autograd_table_stacked",
    srcs = ["toy_autograd_table_stacked.py"],
    args = [
        "--alsologtostderr",
    ],
    type_checking = True,
    deps = [
        "//jax_tpu_embedding/sparsecore/lib/nn:embedding",
        "//jax_tpu_embedding/sparsecore/lib/nn:embedding_pipelining_utils",
        "//jax_tpu_embedding/sparsecore/lib/nn:embedding_spec",
        "//jax_tpu_embedding/spax/nn",
        "//jax_tpu_embedding/spax/optimizer",
        pypi_requirement("absl:app"),
        pypi_requirement("absl/logging"),
        pypi_requirement("flax:core"),
        pypi_requirement("jax"),
        pypi_requirement("numpy"),
    ],
)

py_binary(
    name = "toy_rep_standard",
    srcs = ["toy_rep_standard.py"],
    args = [
        "--alsologtostderr",
    ],
    type_checking = True,
    deps = [
        "//jax_tpu_embedding/sparsecore/lib/nn:embedding",
        "//jax_tpu_embedding/sparsecore/lib/nn:embedding_spec",
        "//jax_tpu_embedding/spax/nn",
        "//jax_tpu_embedding/spax/optimizer",
        pypi_requirement("absl:app"),
        pypi_requirement("absl/logging"),
        pypi_requirement("flax:core"),
        pypi_requirement("jax"),
        pypi_requirement("numpy"),
    ],
)

py_binary(
    name = "toy_rep_ragged",
    srcs = ["toy_rep_ragged.py"],
    args = [
        "--alsologtostderr",
    ],
    type_checking = True,
    deps = [
        "//jax_tpu_embedding/sparsecore/lib/nn:embedding",
        "//jax_tpu_embedding/sparsecore/lib/nn:embedding_spec",
        "//jax_tpu_embedding/spax/nn",
        "//jax_tpu_embedding/spax/optimizer",
        pypi_requirement("absl:app"),
        pypi_requirement("absl/logging"),
        pypi_requirement("flax:core"),
        pypi_requirement("jax"),
        pypi_requirement("numpy"),
    ],
)
