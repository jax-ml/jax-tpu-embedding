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
import logging

from absl.testing import absltest
import jax
from jax import lax
from jax.experimental import layout
from jax.experimental.scheduling_groups import xla_metadata_call
import jax.numpy as jnp
from jax_tpu_embedding.spax import primitives
import numpy as np

sc_scatter_p = primitives.sc_scatter_p


class SCScatterTest(absltest.TestCase):

  def test_sc_scatter(self):
    mesh = jax.sharding.Mesh(jax.devices(), axis_names=("i",))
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
    updates_sharding = layout.Format(
        layout.Layout(
            major_to_minor=(0, 1),
            tiling=((8,),),
        ),
        jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()),
    )

    # Setup dummy data
    operand = jnp.ones((128, 8), dtype=jnp.float32)
    indices = jnp.arange(16)
    updates = jnp.arange(16 * 8, dtype=jnp.float32).reshape(16, 8)
    scatter_dnums = lax.ScatterDimensionNumbers(
        update_window_dims=(1,),
        inserted_window_dims=(0,),
        scatter_dims_to_operand_dims=(0,),
    )

    @xla_metadata_call(compute_type="tpu_embedding", inlineable="false")
    def sc_scatter(operand, indices, updates):
      # Call scatter with frontend attributes
      return sc_scatter_p.bind(
          operand,
          indices,
          updates,
          mode="add",
      )

    def tc_scatter(operand, indices, updates):
      indices = indices[:, None]
      return lax.scatter_add(operand, indices, updates, scatter_dnums)

    @jax.jit(
        # Ensure the output has T(8) tiling.
        out_shardings=operand_sharding,
    )
    def scatter_jit_func(operand, indices, updates):
      return jax.shard_map(
          sc_scatter,
          # tc_scatter,
          mesh=mesh,
          in_specs=(
              jax.sharding.PartitionSpec(),
              jax.sharding.PartitionSpec(),
              jax.sharding.PartitionSpec(),
          ),
          out_specs=jax.sharding.PartitionSpec(),
      )(operand, indices, updates)

    expected = tc_scatter(operand, indices, updates)

    operand = jax.device_put(operand, operand_sharding)
    indices = jax.device_put(indices, indices_sharding)
    updates = jax.device_put(updates, updates_sharding)

    result = scatter_jit_func(operand, indices, updates)
    logging.info("result is %s", result)
    logging.info("expected is %s", expected)

    np.testing.assert_allclose(result, expected, rtol=1e-5)

  def test_sc_scatter_1d(self):
    mesh = jax.sharding.Mesh(jax.devices(), axis_names=("i",))
    operand_sharding = layout.Format(
        layout.Layout(
            major_to_minor=(0,),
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
    updates_sharding = layout.Format(
        layout.Layout(
            major_to_minor=(0,),
            tiling=((8,),),
        ),
        jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()),
    )

    # Setup dummy data
    operand = jnp.ones((128,), dtype=jnp.float32)
    indices = jnp.arange(16)
    updates = jnp.arange(16, dtype=jnp.float32)
    scatter_dnums = lax.ScatterDimensionNumbers(
        update_window_dims=(),
        inserted_window_dims=(0,),
        scatter_dims_to_operand_dims=(0,),
    )

    @xla_metadata_call(compute_type="tpu_embedding", inlineable="false")
    def sc_scatter(operand, indices, updates):
      # Call scatter with frontend attributes
      return sc_scatter_p.bind(
          operand,
          indices,
          updates,
          mode="add",
      )

    def tc_scatter(operand, indices, updates):
      indices = indices[:, None]
      return lax.scatter_add(operand, indices, updates, scatter_dnums)

    @jax.jit(
        # Ensure the output has T(8) tiling.
        out_shardings=operand_sharding,
    )
    def scatter_jit_func(operand, indices, updates):
      return jax.shard_map(
          sc_scatter,
          mesh=mesh,
          in_specs=(
              jax.sharding.PartitionSpec(),
              jax.sharding.PartitionSpec(),
              jax.sharding.PartitionSpec(),
          ),
          out_specs=jax.sharding.PartitionSpec(),
      )(operand, indices, updates)

    expected = tc_scatter(operand, indices, updates)

    operand = jax.device_put(operand, operand_sharding)
    indices = jax.device_put(indices, indices_sharding)
    updates = jax.device_put(updates, updates_sharding)

    result = scatter_jit_func(operand, indices, updates)
    logging.info("result is %s", result)
    logging.info("expected is %s", expected)

    np.testing.assert_allclose(result, expected, rtol=1e-5)


if __name__ == "__main__":
  absltest.main()
