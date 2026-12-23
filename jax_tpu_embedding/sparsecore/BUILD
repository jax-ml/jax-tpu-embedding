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
load("//third_party/bazel/python:pytype.bzl", "py_library")

# copybara:uncomment load("//tools/build_defs/testing:bzl_library.bzl", "bzl_library")
load(":configure_file.bzl", "configure_file")

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//visibility:public"],
)

package_group(
    name = "internal",
    packages = [
        "//jax_tpu_embedding/sparsecore/...",
    ],
)

# Keep version_suffix and git_commit empty at build time so target-config hashes
# stay identical across builds; OSS wheel builds stamp version.py at runtime via
# //tools:build_wheel from version.py.in.
configure_file(
    name = "version",
    output = "version.py",
    substitutions = {
        "VERSION_SUFFIX": "",
        "GIT_COMMIT": "",
    },
    template = "version.py.in",
)

py_library(
    name = "sparsecore",
    srcs = [
        "__init__.py",
        ":version",
    ],
    type_checking = True,
    deps = [
        "//jax_tpu_embedding/sparsecore/lib",  # buildcleaner: keep
        "//jax_tpu_embedding/sparsecore/utils",  # buildcleaner: keep
    ],
)

exports_files(srcs = ["version.py.in"])

# copybara:uncomment_begin(internal)
# exports_files(srcs = ["METADATA"])
# copybara:uncomment_end

# copybara:uncomment_begin(internal)
# bzl_library(
#     name = "configure_file_bzl",
#     srcs = ["configure_file.bzl"],
#     parse_tests = False,
#     visibility = ["//visibility:private"],
#     deps = ["//third_party/bazel_skylib/rules:common_settings"],
# )
# copybara:uncomment_end
