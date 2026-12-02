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
"""Tests for the PreparedInputs and StrategyContext container contracts."""

import dataclasses

from absl.testing import absltest
import jax
import jax.numpy as jnp
from jax_tpu_embedding.spax.nn import strategy


class PreparedInputsTest(absltest.TestCase):

  def test_pytree_roundtrip(self):
    prep = strategy.PreparedInputs(
        indices=jnp.arange(4),
        segment_ids=jnp.array([0, 0, 1, 1]),
    )
    leaves, treedef = jax.tree_util.tree_flatten(prep)
    # `indices` and `segment_ids` are dynamic leaves; unset `init_buf` is an
    # empty subtree.
    self.assertLen(leaves, 2)
    restored = jax.tree_util.tree_unflatten(treedef, leaves)
    self.assertIsNone(restored.init_buf)
    self.assertEqual(restored.indices.tolist(), [0, 1, 2, 3])
    self.assertEqual(restored.segment_ids.tolist(), [0, 0, 1, 1])

  def test_pytree_survives_jit_boundary(self):
    @jax.jit
    def _scale(prep):
      self.assertIsNone(prep.init_buf)
      return prep.indices * 2

    prep = strategy.PreparedInputs(
        indices=jnp.arange(4),
        segment_ids=jnp.array([0, 0, 1, 1]),
    )
    self.assertEqual(_scale(prep).tolist(), [0, 2, 4, 6])

  def test_require(self):
    prep = strategy.PreparedInputs(
        indices=jnp.arange(4),
        segment_ids=jnp.array([0, 0, 1, 1]),
    )
    self.assertEqual(
        strategy.require(prep, "segment_ids").tolist(), [0, 0, 1, 1]
    )
    with self.assertRaisesRegex(ValueError, "'init_buf' must be present"):
      strategy.require(prep, "init_buf")


class StrategyContextTest(absltest.TestCase):

  def test_pytree_roundtrip(self):
    ctx = strategy.StrategyContext(
        sort_idx=jnp.arange(4),
        row_lengths=jnp.array([2, 2]),
    )
    leaves, treedef = jax.tree_util.tree_flatten(ctx)
    # Only populated array fields are leaves; unset `None` fields are empty.
    self.assertLen(leaves, 2)
    restored = jax.tree_util.tree_unflatten(treedef, leaves)
    self.assertEqual(restored.sort_idx.tolist(), [0, 1, 2, 3])
    self.assertEqual(restored.row_lengths.tolist(), [2, 2])
    self.assertIsNone(restored.gains)

  def test_subclass_pytree_and_jit(self):
    @jax.tree_util.register_dataclass
    @dataclasses.dataclass(eq=False)
    class CustomContext(strategy.StrategyContext):
      weights: jax.Array | None = None
      num_buckets: int | None = jax.tree.static(default=None)

    @jax.jit
    def _scale(ctx):
      self.assertEqual(ctx.num_buckets, 8)
      return ctx.weights * 2

    ctx = CustomContext(
        sort_idx=jnp.arange(4), weights=jnp.ones(2), num_buckets=8
    )
    self.assertLen(jax.tree_util.tree_leaves(ctx), 2)
    self.assertEqual(_scale(ctx).tolist(), [2.0, 2.0])


if __name__ == "__main__":
  absltest.main()
