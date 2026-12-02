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
"""Tests for BoundedShapedArray and the BoundedArray host-side container."""

from absl.testing import absltest
import jax
import jax.numpy as jnp
from jax_tpu_embedding.spax.primitives.bounded_shape import BoundedArray
from jax_tpu_embedding.spax.primitives.bounded_shape import BoundedShapedArray
import numpy as np


class BoundedShapedArrayTest(absltest.TestCase):
  """Tests that BoundedShapedArray lowers to a bounded dynamic entry param."""

  def test_1d_entry_computation_is_bounded_dynamic(self):
    aval = BoundedShapedArray((16,), jnp.int32, bound=16)

    @jax.jit
    def f(x):
      return x

    mlir_text = f.lower(aval).as_text()
    self.assertIn("tensor<?xi32, #stablehlo.bounds<16>>", mlir_text)

    compiler_ir = f.lower(aval).compiler_ir(dialect="hlo")
    assert compiler_ir is not None
    hlo_text = compiler_ir.as_hlo_text()
    # The bound must reach the ENTRY parameter, not just an internal value.
    self.assertIn("s32[<=16]", hlo_text)
    self.assertIn("entry_computation_layout={(s32[<=16]", hlo_text)

  def test_2d_entry_computation_is_bounded_dynamic_on_dim_0(self):
    aval = BoundedShapedArray((16, 8), jnp.float32, bound=16)

    @jax.jit
    def f(x):
      return x

    mlir_text = f.lower(aval).as_text()
    # Dimension 0 is dynamic and bounded; dimension 1 stays static.
    self.assertIn("tensor<?x8xf32, #stablehlo.bounds<16, ?>>", mlir_text)

    compiler_ir = f.lower(aval).compiler_ir(dialect="hlo")
    assert compiler_ir is not None
    hlo_text = compiler_ir.as_hlo_text()
    self.assertIn("f32[<=16,8]", hlo_text)
    self.assertIn("entry_computation_layout={(f32[<=16,8]", hlo_text)

  def test_rank_and_bound_validation(self):
    """Only rank 1 and rank 2 are supported, with dim 0 always dynamic."""
    self.assertEqual(BoundedShapedArray((16,), jnp.int32).bound, 16)
    self.assertEqual(BoundedShapedArray((16, 8), jnp.float32).bound, 16)

    # Per-dimension bounds report None for the static trailing dims.
    self.assertEqual(BoundedShapedArray((16,), jnp.int32).bounds, (16,))
    self.assertEqual(
        BoundedShapedArray((16, 8), jnp.float32).bounds, (16, None)
    )

    with self.assertRaisesRegex(ValueError, "rank 1 and rank 2"):
      BoundedShapedArray((16, 8, 4), jnp.float32)

    # Bounding a trailing dimension is rejected; only dim 0 may be dynamic.
    with self.assertRaisesRegex(ValueError, "dimension 0"):
      BoundedShapedArray((16, 8), jnp.float32, bounds=(16, 4))

    with self.assertRaisesRegex(ValueError, "must equal the padded size"):
      BoundedShapedArray((16,), jnp.int32, bound=8)

  def test_equality_and_hashing_distinguish_from_shaped_array(self):
    bounded = BoundedShapedArray((16,), jnp.int32, bound=16)
    static = jax.core.ShapedArray((16,), jnp.int32)

    self.assertNotEqual(bounded, static)
    self.assertEqual(bounded, BoundedShapedArray((16,), jnp.int32, bound=16))
    self.assertEqual(
        hash(bounded), hash(BoundedShapedArray((16,), jnp.int32, bound=16))
    )


class BoundedArrayTest(absltest.TestCase):
  """Tests for the host-side (buffer, valid_size) container.

  `BoundedArray` is a host-side handle only. It is intentionally not passed
  into `jax.jit`: its leaves are ordinary `jax.Array`s, so doing so would
  produce static entry parameters and defeat bounded dynamism. It exists to
  carry the runtime size until a `device_put`-style API can build a buffer
  with a genuinely dynamic dimension 0.
  """

  def test_rank_1_container(self):
    indices_buf = jnp.array([10, 20, 30, 0, 0, 0], dtype=jnp.int32)
    bounded = BoundedArray(buffer=indices_buf, valid_size=jnp.int32(3))

    self.assertEqual(bounded.max_bound, 6)
    self.assertEqual(bounded.shape, (6,))
    self.assertEqual(bounded.dtype, jnp.int32)
    np.testing.assert_array_equal(bounded.valid_slice(), [10, 20, 30])
    np.testing.assert_array_equal(bounded[:3], [10, 20, 30])

  def test_rank_2_container_slices_rows(self):
    buf = jnp.arange(6 * 4, dtype=jnp.float32).reshape(6, 4)
    bounded = BoundedArray(buffer=buf, valid_size=jnp.int32(2))

    self.assertEqual(bounded.max_bound, 6)
    self.assertEqual(bounded.shape, (6, 4))
    # valid_size counts rows for a rank-2 buffer.
    np.testing.assert_array_equal(bounded.valid_slice(), buf[:2])

  def test_is_a_pytree(self):
    buf = jnp.array([1, 2, 3], dtype=jnp.int32)
    bounded = BoundedArray(buffer=buf, valid_size=jnp.int32(2))

    leaves, treedef = jax.tree_util.tree_flatten(bounded)
    self.assertLen(leaves, 2)
    rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)
    self.assertIsInstance(rebuilt, BoundedArray)
    np.testing.assert_array_equal(rebuilt.buffer, buf)
    self.assertEqual(int(rebuilt.valid_size), 2)


if __name__ == "__main__":
  absltest.main()
