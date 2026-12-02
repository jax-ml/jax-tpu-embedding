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
"""Unit tests for SPAX pooling combiners."""

from absl.testing import absltest
from jax_tpu_embedding.spax.nn import combiner as combiner_lib


class CombinerTest(absltest.TestCase):

  def test_combiner_scale(self):
    self.assertEqual(combiner_lib.get_combiner_scale("sum", valency=4), 1.0)
    self.assertEqual(
        combiner_lib.get_combiner_scale(combiner_lib.Combiner.SUM, valency=4),
        1.0,
    )
    self.assertEqual(combiner_lib.get_combiner_scale("mean", valency=4), 4.0)
    self.assertEqual(
        combiner_lib.get_combiner_scale(combiner_lib.Combiner.MEAN, valency=4),
        4.0,
    )
    self.assertEqual(combiner_lib.get_combiner_scale("sqrtn", valency=4), 2.0)
    self.assertEqual(
        combiner_lib.get_combiner_scale(combiner_lib.Combiner.SQRTN, valency=4),
        2.0,
    )
    with self.assertRaises(ValueError):
      combiner_lib.get_combiner_scale("invalid", valency=4)


if __name__ == "__main__":
  absltest.main()
