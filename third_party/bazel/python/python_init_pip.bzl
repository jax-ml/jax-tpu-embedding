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
"""Hermetic Python initialization."""

load(
    "@python_version_repo//:py_version.bzl",
    "HERMETIC_PYTHON_VERSION",
    "HERMETIC_PYTHON_VERSION_KIND",
    "REQUIREMENTS_WITH_LOCAL_WHEELS",
)
load(
    "@rules_ml_toolchain//py:python_register_toolchain.bzl",
    "get_toolchain_name_per_python_version",
)
load("@rules_python//python:pip.bzl", "package_annotation", "pip_parse")

def python_init_pip():
    """Initializes the @pypi repository for the configured hermetic Python."""
    setuptools_annotations = {
        # We require the "Lorem ipsum.txt" file from the following directory,
        # but cannot depend directly on a filename containing spaces.
        "setuptools": package_annotation(
            data = [":site-packages/setuptools/_vendor/jaraco/text"],
        ),
    }

    extra_pip_args = []
    is_download_only = False
    if "ft" in HERMETIC_PYTHON_VERSION_KIND:
        version_num = HERMETIC_PYTHON_VERSION.split("-")[0].replace(".", "")
        extra_pip_args = ["--abi", "cp{}t".format(version_num)]
        is_download_only = True

    pip_parse(
        name = "pypi",
        annotations = setuptools_annotations,
        download_only = is_download_only,
        extra_pip_args = extra_pip_args,
        python_interpreter_target = "@{}_host//:python".format(
            get_toolchain_name_per_python_version("python"),
        ),
        requirements_lock = REQUIREMENTS_WITH_LOCAL_WHEELS,
    )
