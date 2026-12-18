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
"""Verifies `sc_gather` / `sc_scatter` pad_value numerics, autodiff, and hints."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from jax_tpu_embedding.spax import primitives
import numpy as np

_INT32_MAX = np.iinfo(np.int32).max


def _hlo_lines(lowered, op_name: str) -> list[str]:
  return [
      line
      for line in lowered.as_text("hlo").split("\n")
      if f" {op_name}(" in line
  ]


class ScPadValueTest(parameterized.TestCase):

  def test_sc_scatter_unique_and_sorted_indices(self):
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
    self.assertIn("unique_indices=true", scatter_line)
    self.assertIn("indices_are_sorted=true", scatter_line)

  def test_sc_scatter_defaults_keep_hints_off(self):
    buf = jnp.zeros((4, 2), dtype=jnp.float32)
    ids = jnp.array([0, 1, 2], dtype=jnp.int32)
    updates = jnp.ones((3, 2), dtype=jnp.float32)

    lowered = jax.jit(primitives.sc_scatter).lower(buf, ids, updates)
    (scatter_line,) = _hlo_lines(lowered, "scatter")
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

  @parameterized.named_parameters(
      dict(
          testcase_name="add_1d",
          mode="add",
          unique_indices=False,
          operand_shape=(5,),
          ids=(1, 3, 1),
          pad_value=None,
      ),
      dict(
          testcase_name="overwrite_1d",
          mode="overwrite",
          unique_indices=True,
          operand_shape=(5,),
          ids=(1, 3),
          pad_value=None,
      ),
      dict(
          testcase_name="overwrite_2d_with_pad",
          mode="overwrite",
          unique_indices=True,
          operand_shape=(4, 2),
          ids=(0, 2),
          pad_value=_INT32_MAX,
      ),
  )
  def test_sc_scatter_jvp_and_grad_match_reference(
      self, mode, unique_indices, operand_shape, ids, pad_value
  ):
    operand = jnp.arange(np.prod(operand_shape), dtype=jnp.float32).reshape(
        operand_shape
    )
    indices = jnp.array(ids, dtype=jnp.int32)
    updates_shape = (len(ids), *operand_shape[1:])
    updates = (
        jnp.arange(np.prod(updates_shape), dtype=jnp.float32).reshape(
            updates_shape
        )
        + 10.0
    )
    weights = (
        jnp.arange(1, np.prod(operand_shape) + 1, dtype=jnp.float32).reshape(
            operand_shape
        )
        * 0.5
    )
    g_operand = jnp.ones_like(operand) * 2.0
    g_updates = jnp.ones_like(updates) * 3.0

    def sc_fn(op, upd):
      return primitives.sc_scatter(
          op,
          indices,
          upd,
          mode=mode,
          unique_indices=unique_indices,
          pad_value=pad_value,
      )

    def ref_fn(op, upd):
      if mode == "overwrite":
        return op.at[indices].set(upd, unique_indices=unique_indices)
      return op.at[indices].add(upd)

    # JVP with both tangents, operand-only tangent, and updates-only tangent.
    for case_name, fn_sc, fn_ref, primals, tangents in (
        ("both", sc_fn, ref_fn, (operand, updates), (g_operand, g_updates)),
        (
            "operand_only",
            lambda op: sc_fn(op, updates),
            lambda op: ref_fn(op, updates),
            (operand,),
            (g_operand,),
        ),
        (
            "updates_only",
            lambda upd: sc_fn(operand, upd),
            lambda upd: ref_fn(operand, upd),
            (updates,),
            (g_updates,),
        ),
    ):
      with self.subTest(jvp_case=case_name):
        out, tangent = jax.jvp(fn_sc, primals, tangents)
        exp_out, exp_tangent = jax.jvp(fn_ref, primals, tangents)
        np.testing.assert_allclose(out, exp_out, rtol=1e-5)
        np.testing.assert_allclose(tangent, exp_tangent, rtol=1e-5)

    # Reverse-mode grad for both args, operand-only, and updates-only.
    def sc_loss(op, upd):
      return jnp.sum(sc_fn(op, upd) * weights)

    def ref_loss(op, upd):
      return jnp.sum(ref_fn(op, upd) * weights)

    for argnums in ((0, 1), 0, 1):
      with self.subTest(grad_argnums=argnums):
        actual = jax.grad(sc_loss, argnums=argnums)(operand, updates)
        expected = jax.grad(ref_loss, argnums=argnums)(operand, updates)
        for act_leaf, exp_leaf in zip(
            jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True
        ):
          np.testing.assert_allclose(act_leaf, exp_leaf, rtol=1e-5)

  def test_sc_scatter_overwrite_non_unique_autodiff_raises(self):
    operand = jnp.zeros((4, 2), dtype=jnp.float32)
    indices = jnp.array([1, 1], dtype=jnp.int32)
    updates = jnp.ones((2, 2), dtype=jnp.float32)

    def overwrite_fn(op, upd):
      return primitives.sc_scatter(op, indices, upd, mode="overwrite")

    with self.assertRaisesRegex(NotImplementedError, "unique_indices=True"):
      jax.jvp(
          overwrite_fn,
          (operand, updates),
          (jnp.ones_like(operand), jnp.ones_like(updates)),
      )
    with self.assertRaisesRegex(NotImplementedError, "unique_indices=True"):
      jax.grad(lambda op, upd: overwrite_fn(op, upd).sum(), argnums=(0, 1))(
          operand, updates
      )


if __name__ == "__main__":
  absltest.main()
