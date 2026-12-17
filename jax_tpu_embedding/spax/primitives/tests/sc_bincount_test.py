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
"""Verifies SparseCore bincount for basic, sorted, and weighted inputs."""

from typing import override

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental import xla_metadata
import jax.numpy as jnp
from jax_tpu_embedding.spax.primitives.sc_bincount import sc_bincount
import numpy as np


@xla_metadata.xla_metadata_call(
    compute_type="tpu_embedding", inlineable="false"
)
def _sc_bincount(x):
  return sc_bincount(x, length=8)


def _sc_bincount_shard(x):
  return _sc_bincount(x[0])[None, :]


@xla_metadata.xla_metadata_call(
    compute_type="tpu_embedding", inlineable="false"
)
def _sc_bincount_sorted(x):
  return sc_bincount(x, length=8, indices_are_sorted=True)


def _sc_bincount_sorted_shard(x):
  return _sc_bincount_sorted(x[0])[None, :]


@xla_metadata.xla_metadata_call(
    compute_type="tpu_embedding", inlineable="false"
)
def _sc_bincount_with_weights(x, w):
  return sc_bincount(x, weights=w, length=8)


def _sc_bincount_with_weights_shard(x, w):
  return _sc_bincount_with_weights(x[0], w[0])[None, :]


class SCBincountTest(parameterized.TestCase):

  @override
  def setUp(self):
    super().setUp()
    devices = jax.devices()
    self.num_devices = len(devices)
    self.mesh = jax.sharding.Mesh(devices, axis_names=("i",))

  def _run_shard_map(self, fn, in_specs, out_specs, *args):
    return jax.jit(
        jax.shard_map(
            fn,
            mesh=self.mesh,
            in_specs=in_specs,
            out_specs=out_specs,
        )
    )(*args)

  @parameterized.named_parameters(
      (
          "basic",
          _sc_bincount_shard,
          [1, 2, 2, 4, 4, 4, 7, 0],
      ),
      (
          "sorted",
          _sc_bincount_sorted_shard,
          [0, 1, 2, 2, 4, 4, 4, 7],
      ),
  )
  def test_sc_bincount(self, sc_fn, indices):
    x_row = jnp.array(indices, dtype=jnp.int32)
    x = jnp.tile(x_row, (self.num_devices, 1))  # [num_devices, 8]

    result = self._run_shard_map(
        sc_fn,
        jax.sharding.PartitionSpec("i", None),
        jax.sharding.PartitionSpec("i", None),
        x,
    )

    expected_row = jnp.bincount(x_row, length=8)  # [8]
    expected = jnp.tile(expected_row, (self.num_devices, 1))  # [num_devices, 8]

    self.assertEqual(result.shape, expected.shape)
    np.testing.assert_array_equal(result, expected)

  def test_sc_bincount_with_weights(self):
    x_row = jnp.array([1, 2, 2, 4, 4, 4, 7, 0], dtype=jnp.int32)
    w_row = jnp.array(
        [0.5, 1.0, 2.0, 0.25, 0.75, 1.0, 3.0, 1.5], dtype=jnp.float32
    )
    x = jnp.tile(x_row, (self.num_devices, 1))
    w = jnp.tile(w_row, (self.num_devices, 1))

    result = self._run_shard_map(
        _sc_bincount_with_weights_shard,
        (
            jax.sharding.PartitionSpec("i", None),
            jax.sharding.PartitionSpec("i", None),
        ),
        jax.sharding.PartitionSpec("i", None),
        x,
        w,
    )

    expected_row = jnp.bincount(x_row, weights=w_row, length=8)
    expected = jnp.tile(expected_row, (self.num_devices, 1))

    self.assertEqual(result.shape, expected.shape)
    np.testing.assert_allclose(result, expected, rtol=1e-5)


if __name__ == "__main__":
  absltest.main()
