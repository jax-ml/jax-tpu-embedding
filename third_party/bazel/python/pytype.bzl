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
"""Default (OSS) build versions of Python pytype rules."""

load("@bazel_skylib//lib:collections.bzl", "collections")
load(
    "@rules_python//python:defs.bzl",
    _py_binary = "py_binary",
    _py_library = "py_library",
    _py_test = "py_test",
)

def _uniq_deps(deps):
    return collections.uniq(deps) if type(deps) == "list" else deps

def py_binary(
        name,
        deps = [],
        lazy_imports = None,
        pyi_deps = [],
        pyi_srcs = [],
        strict_deps = None,
        type_checking = None,
        **kwargs):
    _ = (lazy_imports, pyi_deps, pyi_srcs, strict_deps, type_checking)  # @unused
    _py_binary(name = name, deps = _uniq_deps(deps), **kwargs)

def py_library(
        name,
        deps = [],
        lazy_imports = None,
        pyi_deps = [],
        pyi_srcs = [],
        strict_deps = None,
        type_checking = None,
        **kwargs):
    _ = (lazy_imports, pyi_deps, pyi_srcs, strict_deps, type_checking)  # @unused
    _py_library(name = name, deps = _uniq_deps(deps), **kwargs)

def py_test(
        name,
        deps = [],
        lazy_imports = None,
        pyi_deps = [],
        pyi_srcs = [],
        strict_deps = None,
        type_checking = None,
        **kwargs):
    _ = (lazy_imports, pyi_deps, pyi_srcs, strict_deps, type_checking)  # @unused
    _py_test(name = name, deps = _uniq_deps(deps), **kwargs)
