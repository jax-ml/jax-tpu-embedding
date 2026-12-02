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
"""Lowering tests for `sc_gather` / `sc_scatter` padding and scatter hints."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from jax_tpu_embedding.spax import primitives
import numpy as np

_INT32_MAX = np.iinfo(np.int32).max
_FILTER_ATTR = primitives.FILTER_INDEX_FRONTEND_ATTR


def _hlo_lines(lowered, op_name: str) -> list[str]:
  return [
      line
      for line in lowered.as_text("hlo").split("\n")
      if f" {op_name}(" in line
  ]


class ScPadValueLoweringTest(parameterized.TestCase):

  def test_sc_gather_pad_value_emits_filter_index_attr(self):
    table = jnp.zeros((8, 4), dtype=jnp.float32)
    ids = jnp.array([0, 1, 2], dtype=jnp.int32)

    lowered = jax.jit(
        lambda t, i: primitives.sc_gather(t, i, pad_value=_INT32_MAX)
    ).lower(table, ids)
    (gather_line,) = _hlo_lines(lowered, "gather")
    self.assertIn(f'{_FILTER_ATTR}="{_INT32_MAX}"', gather_line)

  def test_sc_gather_without_pad_value_has_no_filter_index_attr(self):
    table = jnp.zeros((8, 4), dtype=jnp.float32)
    ids = jnp.array([0, 1, 2], dtype=jnp.int32)

    lowered = jax.jit(primitives.sc_gather).lower(table, ids)
    (gather_line,) = _hlo_lines(lowered, "gather")
    self.assertNotIn(_FILTER_ATTR, gather_line)

  def test_sc_scatter_pad_value_and_unique_indices(self):
    buf = jnp.zeros((4, 2), dtype=jnp.float32)
    ids = jnp.array([0, 1, 2], dtype=jnp.int32)
    updates = jnp.ones((3, 2), dtype=jnp.float32)

    lowered = jax.jit(
        lambda b, i, u: primitives.sc_scatter(
            b,
            i,
            u,
            mode="overwrite",
            indices_are_sorted=True,
            unique_indices=True,
            pad_value=_INT32_MAX,
        )
    ).lower(buf, ids, updates)
    (scatter_line,) = _hlo_lines(lowered, "scatter")
    self.assertIn(f'{_FILTER_ATTR}="{_INT32_MAX}"', scatter_line)
    self.assertIn("unique_indices=true", scatter_line)
    self.assertIn("indices_are_sorted=true", scatter_line)

  def test_sc_scatter_defaults_keep_hints_off(self):
    buf = jnp.zeros((4, 2), dtype=jnp.float32)
    ids = jnp.array([0, 1, 2], dtype=jnp.int32)
    updates = jnp.ones((3, 2), dtype=jnp.float32)

    lowered = jax.jit(primitives.sc_scatter).lower(buf, ids, updates)
    (scatter_line,) = _hlo_lines(lowered, "scatter")
    self.assertNotIn(_FILTER_ATTR, scatter_line)
    # HLO text omits default (false) hint values.
    self.assertNotIn("unique_indices", scatter_line)
    self.assertNotIn("indices_are_sorted", scatter_line)

  @parameterized.named_parameters(
      dict(testcase_name="no_pad", pad_value=None),
      dict(testcase_name="with_pad", pad_value=_INT32_MAX),
  )
  def test_pad_value_is_annotation_only(self, pad_value):
    # `pad_value` must not change numerics of in-bounds gathers/scatters.
    table = jnp.arange(8.0, dtype=jnp.float32).reshape(4, 2)
    ids = jnp.array([3, 0, 3], dtype=jnp.int32)
    rows = primitives.sc_gather(table, ids, pad_value=pad_value)
    np.testing.assert_array_equal(rows, table[ids])

    buf = jnp.zeros((2, 2), dtype=jnp.float32)
    acts = primitives.sc_scatter(
        buf, jnp.array([0, 1, 0]), rows, mode="add", pad_value=pad_value
    )
    np.testing.assert_array_equal(acts, [[12.0, 14.0], [0.0, 1.0]])

  def test_pad_value_round_trips_through_autodiff(self):
    table = jnp.arange(8.0, dtype=jnp.float32).reshape(4, 2)
    ids = jnp.array([1, 1, 2], dtype=jnp.int32)

    def f(t):
      return primitives.sc_gather(t, ids, pad_value=_INT32_MAX).sum()

    grad = jax.grad(f)(table)
    np.testing.assert_array_equal(grad, [[0, 0], [2, 2], [1, 1], [0, 0]])


if __name__ == "__main__":
  absltest.main()
