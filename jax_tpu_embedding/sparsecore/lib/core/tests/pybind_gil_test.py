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
"""Tests that pybind_input_preprocessing keeps the GIL disabled.

Uses unittest instead of absltest on purpose. Loading an extension module that
does not support free threading enables the GIL, so this test must not import
anything that may load other extension modules before the check.
"""

import importlib
import sys
import sysconfig
import unittest


class PybindGilTest(unittest.TestCase):

  @unittest.skipUnless(
      sysconfig.get_config_var("Py_GIL_DISABLED"),
      "Requires a free-threaded Python build.",
  )
  def test_import_keeps_gil_disabled(self) -> None:
    # PYTHON_GIL and -X gil pin the GIL state, so importing a module that does
    # not declare free-threading support would no longer enable the GIL.
    # Use getattr so type checking targeting Python 3.12 (pre-PEP 703) passes.
    if getattr(sys.flags, "gil", None) is not None:
      self.skipTest(
          "PYTHON_GIL or -X gil pins the GIL state, so a missing"
          " free-threading declaration cannot be detected."
      )
    is_gil_enabled = getattr(sys, "_is_gil_enabled", None)
    if is_gil_enabled is None:
      self.skipTest("Requires Python 3.13+ with sys._is_gil_enabled().")
    if is_gil_enabled():
      self.skipTest(
          "An earlier import already enabled the GIL, so the effect of"
          " importing pybind_input_preprocessing cannot be observed."
      )
    importlib.import_module(
        "jax_tpu_embedding.sparsecore.lib.core.pybind_input_preprocessing"
    )
    self.assertFalse(
        is_gil_enabled(),
        "Importing pybind_input_preprocessing enabled the GIL.",
    )


if __name__ == "__main__":
  # Verbose output puts the test result and any skip reason in the test log.
  unittest.main(verbosity=2)
