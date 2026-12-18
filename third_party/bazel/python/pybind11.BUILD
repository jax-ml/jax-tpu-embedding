# Copyright 2026 The JAX SC Authors.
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
# ==============================================================================

# Override for pybind11 3.1.0: @xla//third_party:pybind11.BUILD targets 2.13.6
# and omits include/pybind11/conduit/ (included unconditionally in 3.1.0), the
# upstream tarball ships no BUILD.bazel, and @pybind11_bazel is loaded later in
# xla_workspace2() and does not define pybind11_eigen.
load("@rules_cc//cc:cc_library.bzl", "cc_library")

package(default_visibility = ["//visibility:public"])

_COPTS = select({
    ":msvc_compiler": [],
    "//conditions:default": [
        "-fexceptions",
        "-Wno-undefined-inline",
        "-Wno-pragma-once-outside-header",
    ],
})

cc_library(
    name = "pybind11",
    hdrs = glob(
        include = [
            "include/pybind11/**/*.h",
        ],
        exclude = [
            "include/pybind11/common.h",
            "include/pybind11/eigen.h",
            "include/pybind11/eigen/**/*.h",
        ],
    ),
    copts = _COPTS,
    includes = ["include"],
    strip_include_prefix = "include",
    deps = [
        "@xla//third_party/python_runtime:headers",
    ],
)

cc_library(
    name = "pybind11_eigen",
    hdrs = ["include/pybind11/eigen.h"] + glob([
        "include/pybind11/eigen/**/*.h",
    ]),
    copts = _COPTS,
    includes = ["include"],
    strip_include_prefix = "include",
    deps = [
        ":pybind11",
        "@eigen_archive//:eigen3",
    ],
)

# Needed by @pybind11_bazel//:build_defs.bzl.
config_setting(
    name = "msvc_compiler",
    flag_values = {"@bazel_tools//tools/cpp:compiler": "msvc-cl"},
    visibility = ["//visibility:public"],
)
