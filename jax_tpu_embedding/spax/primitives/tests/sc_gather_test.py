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
"""Tests for sc_gather primitive."""

import logging

from absl.testing import absltest
import jax
from jax.experimental import layout
from jax.experimental.scheduling_groups import xla_metadata_call
import jax.numpy as jnp
from jax_tpu_embedding.spax import primitives

sc_gather_p = primitives.sc_gather_p


@xla_metadata_call(compute_type="tpu_embedding", inlineable="false")
def sc_gather(operand, indices):
  return sc_gather_p.bind(
      operand,
      indices,
  )


class SCGatherTest(absltest.TestCase):
  """Tests for sc_gather primitive."""

  def test_sc_gather(self):
    """Tests sc_gather primitive."""
    mesh = jax.sharding.Mesh(jax.devices(), axis_names=("i",))
    # Definining the sharding such that the inputs use T(8) tiling.
    operand_sharding = layout.Format(
        layout.Layout(
            major_to_minor=(0, 1),
            tiling=((8,),),
        ),
        jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()),
    )
    indices_sharding = layout.Format(
        layout.Layout(
            major_to_minor=(0,),
            tiling=((8,),),
        ),
        jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()),
    )

    # Setup dummy data
    operand = jnp.repeat(jnp.arange(128, dtype=jnp.float32), 8).reshape(128, 8)
    indices = jnp.arange(16)

    logging.info("operand is %s", operand)
    logging.info("indices is %s", indices)

    @jax.jit(
        # Ensure the output has T(8) tiling.
        out_shardings=operand_sharding,
    )
    def gather_jit_func(operand, indices):
      return jax.shard_map(
          sc_gather,
          mesh=mesh,
          in_specs=(
              jax.sharding.PartitionSpec(),
              jax.sharding.PartitionSpec(),
          ),
          out_specs=jax.sharding.PartitionSpec(),
      )(operand, indices)

    operand = jax.device_put(operand, operand_sharding)
    indices = jax.device_put(indices, indices_sharding)

    result = gather_jit_func(operand, indices)

    expected_result = jnp.repeat(jnp.arange(16, dtype=jnp.float32), 8).reshape(
        16, 8
    )

    self.assertEqual(result.shape, expected_result.shape)
    self.assertEqual(result.tolist(), expected_result.tolist())

  def test_sc_gather_1d(self):
    """Tests sc_gather on a 1D operand (element gather)."""
    mesh = jax.sharding.Mesh(jax.devices(), axis_names=("i",))
    sharding = layout.Format(
        layout.Layout(major_to_minor=(0,), tiling=((8,),)),
        jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()),
    )

    operand = jnp.arange(128, dtype=jnp.int32) * 3
    indices = jnp.array([0, 5, 5, 127, 64, 1, 8, 9], dtype=jnp.int32)

    @jax.jit(out_shardings=sharding)
    def gather_jit_func(operand, indices):
      return jax.shard_map(
          sc_gather,
          mesh=mesh,
          in_specs=(
              jax.sharding.PartitionSpec(),
              jax.sharding.PartitionSpec(),
          ),
          out_specs=jax.sharding.PartitionSpec(),
      )(operand, indices)

    operand = jax.device_put(operand, sharding)
    indices = jax.device_put(indices, sharding)

    result = gather_jit_func(operand, indices)

    self.assertEqual(result.shape, (8,))
    self.assertEqual(result.tolist(), [0, 15, 15, 381, 192, 3, 24, 27])


if __name__ == "__main__":
  absltest.main()
