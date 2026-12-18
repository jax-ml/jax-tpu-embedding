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
"""Verifies 1D and 2D `sc_scatter` execution on TPU SparseCore."""

from absl.testing import absltest
import jax
from jax import lax
from jax.experimental import layout
from jax.experimental import xla_metadata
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

    @xla_metadata.xla_metadata_call(
        compute_type="tpu_embedding", inlineable="false"
    )
    def sc_scatter(operand, indices, updates):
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

    @xla_metadata.xla_metadata_call(
        compute_type="tpu_embedding", inlineable="false"
    )
    def sc_scatter(operand, indices, updates):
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

    np.testing.assert_allclose(result, expected, rtol=1e-5)

  def test_sc_scatter_overwrite_and_vjp(self):
    mesh = jax.sharding.Mesh(jax.devices(), axis_names=("i",))
    table_sharding = layout.Format(
        layout.Layout(major_to_minor=(0, 1), tiling=((8,),)),
        jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()),
    )
    indices_sharding = layout.Format(
        layout.Layout(major_to_minor=(0,), tiling=((8,),)),
        jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()),
    )

    operand = jnp.ones((128, 8), dtype=jnp.float32)
    indices = jnp.arange(16, dtype=jnp.int32) * 2
    updates = jnp.arange(16 * 8, dtype=jnp.float32).reshape(16, 8)
    cotangent = jnp.arange(1, 128 * 8 + 1, dtype=jnp.float32).reshape(128, 8)

    @xla_metadata.xla_metadata_call(
        compute_type="tpu_embedding", inlineable="false"
    )
    def sc_overwrite_fwd_and_vjp(op, idx, upd, ct):
      def sc_overwrite(op_val, upd_val):
        return primitives.sc_scatter(
            op_val, idx, upd_val, mode="overwrite", unique_indices=True
        )

      out, vjp_fn = jax.vjp(sc_overwrite, op, upd)
      grad_op, grad_upd = vjp_fn(ct)
      return out, grad_op, grad_upd

    def tc_overwrite(op, upd):
      return op.at[indices].set(upd, unique_indices=True)

    expected_out, tc_vjp_fn = jax.vjp(tc_overwrite, operand, updates)
    expected_grad_op, expected_grad_upd = tc_vjp_fn(cotangent)

    @jax.jit(
        out_shardings=(table_sharding, table_sharding, table_sharding),
    )
    def run_sc(op, idx, upd, ct):
      return jax.shard_map(
          sc_overwrite_fwd_and_vjp,
          mesh=mesh,
          in_specs=(
              jax.sharding.PartitionSpec(),
              jax.sharding.PartitionSpec(),
              jax.sharding.PartitionSpec(),
              jax.sharding.PartitionSpec(),
          ),
          out_specs=(
              jax.sharding.PartitionSpec(),
              jax.sharding.PartitionSpec(),
              jax.sharding.PartitionSpec(),
          ),
      )(op, idx, upd, ct)

    out, grad_op, grad_upd = run_sc(
        jax.device_put(operand, table_sharding),
        jax.device_put(indices, indices_sharding),
        jax.device_put(updates, table_sharding),
        jax.device_put(cotangent, table_sharding),
    )
    np.testing.assert_allclose(out, expected_out, rtol=1e-5)
    np.testing.assert_allclose(grad_op, expected_grad_op, rtol=1e-5)
    np.testing.assert_allclose(grad_upd, expected_grad_upd, rtol=1e-5)


if __name__ == "__main__":
  absltest.main()
