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
"""Tests for SparseCore combined gather and scatter in a `tpu_embedding` region."""

from absl.testing import absltest
import jax
from jax.experimental import layout
from jax.experimental import scheduling_groups
import jax.numpy as jnp
from jax_tpu_embedding.spax import primitives
from jax_tpu_embedding.spax import testing
import numpy as np

sc_gather_p = primitives.sc_gather_p
sc_scatter_p = primitives.sc_scatter_p
jtu = testing.test_util


class SCGatherScatterTest(absltest.TestCase):

  def test_gather_scatter_in_one_calculation(self):
    if not (
        jax.devices()[0].device_kind == "TPU v5"
        or jtu.is_device_tpu_at_least(6)
    ):
      self.skipTest("Does not have a sparsecore present")
    embedding_dim = 128
    gather_dnums = jax.lax.GatherDimensionNumbers(
        offset_dims=(1,), collapsed_slice_dims=(0,), start_index_map=(0,)
    )
    slice_sizes = (1, embedding_dim)
    scatter_dnums = jax.lax.ScatterDimensionNumbers(
        update_window_dims=(1,),
        inserted_window_dims=(0,),
        scatter_dims_to_operand_dims=(0,),
    )

    @jax.jit
    def f_tc(table, gather_ids, scatter_ids, buffer):
      """Reference implementation on TensorCore."""
      rows = jax.lax.gather(table, gather_ids, gather_dnums, slice_sizes)
      return jax.lax.scatter_add(buffer, scatter_ids, rows, scatter_dnums)

    @scheduling_groups.xla_metadata_call(
        compute_type="tpu_embedding", inlineable="false"
    )
    def do_gather_scatter(table, gather_ids, buffer, scatter_ids):
      rows = sc_gather_p.bind(table, gather_ids)
      return sc_scatter_p.bind(buffer, scatter_ids, rows, mode="add")

    def f_sc(table, gather_ids, scatter_ids, buffer):
      """Defused serving path on SparseCore."""
      return do_gather_scatter(
          table, gather_ids.squeeze(), buffer, scatter_ids.squeeze()
      )

    num_embeddings = 1024
    num_lookups = 512
    batch_size = 256
    table = (
        np.linspace(0, 1, num_embeddings * embedding_dim)
        .reshape(num_embeddings, embedding_dim)
        .astype(np.float32)
    )
    gather_ids = (
        np.linspace(0, num_embeddings - 1, num_lookups)
        .astype(np.int32)
        .reshape(num_lookups, 1)
    )
    scatter_ids = (
        np.linspace(0, batch_size - 1, num_lookups)
        .astype(np.int32)
        .reshape(num_lookups, 1)
    )
    buffer = np.zeros((batch_size, embedding_dim), dtype=np.float32)
    expected = f_tc(table, gather_ids, scatter_ids, buffer)
    mesh = jax.sharding.Mesh(jax.devices(), axis_names=("i",))
    # SparseCore tiling (T(8)) is required for SparseCore serving paths.
    sc_layout = layout.Layout(major_to_minor=(0, 1), tiling=((8,),))
    sharding = layout.Format(
        sc_layout,
        jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()),
    )
    table = jax.device_put(table, sharding)
    gather_ids = jax.device_put(gather_ids, sharding)
    scatter_ids = jax.device_put(scatter_ids, sharding)
    buffer = jax.device_put(buffer, sharding)

    @jax.jit
    def f_sc_jit_func(table, gather_ids, scatter_ids, buffer):
      return jax.shard_map(
          f_sc,
          mesh=mesh,
          in_specs=(
              jax.sharding.PartitionSpec(),
              jax.sharding.PartitionSpec(),
              jax.sharding.PartitionSpec(),
              jax.sharding.PartitionSpec(),
          ),
          out_specs=jax.sharding.PartitionSpec(),
      )(table, gather_ids, scatter_ids, buffer)

    result = f_sc_jit_func(table, gather_ids, scatter_ids, buffer)
    np.testing.assert_allclose(
        expected,
        result,
        rtol=1e-5,
    )

  def test_gather_scatter_backward_in_one_calculation(self):
    if not (
        jax.devices()[0].device_kind == "TPU v5"
        or jtu.is_device_tpu_at_least(6)
    ):
      self.skipTest("Does not have a sparsecore present")
    embedding_dim = 128
    num_embeddings = 1024
    num_lookups = 512
    batch_size = 256

    @jax.custom_vjp
    @scheduling_groups.xla_metadata_call(
        compute_type="tpu_embedding", inlineable="false"
    )
    def forward_sc(table, gather_ids, scatter_ids, buffer):
      rows = sc_gather_p.bind(table, gather_ids)
      return sc_scatter_p.bind(buffer, scatter_ids, rows, mode="add")

    def forward_sc_fwd(table, gather_ids, scatter_ids, buffer):
      return forward_sc(table, gather_ids, scatter_ids, buffer), (
          table,
          gather_ids,
          scatter_ids,
      )

    def forward_sc_bwd(res, g):
      table, gather_ids, scatter_ids = res
      # Manual VJP for the SparseCore primitives.
      # Squeeze indices for hardware compatibility in transposition.
      grad_rows = sc_gather_p.bind(g, scatter_ids.squeeze())
      grad_table = sc_scatter_p.bind(
          jnp.zeros_like(table), gather_ids.squeeze(), grad_rows, mode="add"
      )
      return grad_table, None, None, None

    forward_sc.defvjp(forward_sc_fwd, forward_sc_bwd)

    @jax.jit(static_argnums=(3,))
    def backward_manual_tc(grad_output, scatter_ids, gather_ids, table_shape):
      """Manual backward pass on TensorCore."""
      grad_rows = grad_output[scatter_ids]
      grad_table = jnp.zeros(table_shape)
      return grad_table.at[gather_ids].add(grad_rows)

    @scheduling_groups.xla_metadata_call(
        compute_type="tpu_embedding", inlineable="false"
    )
    def do_backward_autograd_sc(
        table, gather_ids, scatter_ids, buffer, grad_output
    ):
      """Backward pass using JAX autograd fused for SparseCore."""
      _, vjp_fn = jax.vjp(forward_sc, table, gather_ids, scatter_ids, buffer)
      return vjp_fn(grad_output)[0]

    def f_sc(table, gather_ids, scatter_ids, buffer, grad_output):
      """Wrapper for fused backward pass on SparseCore."""
      return do_backward_autograd_sc(
          table,
          gather_ids.squeeze(),
          scatter_ids.squeeze(),
          buffer,
          grad_output,
      )

    mesh = jax.sharding.Mesh(jax.devices(), axis_names=("i",))
    sc_layout = layout.Layout(major_to_minor=(0, 1), tiling=((8,),))
    sharding = layout.Format(
        sc_layout,
        jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()),
    )

    grad_output = np.random.normal(size=(batch_size, embedding_dim)).astype(
        np.float32
    )
    gather_ids = np.random.randint(
        0, num_embeddings, size=(num_lookups, 1)
    ).astype(np.int32)
    scatter_ids = np.random.randint(
        0, batch_size, size=(num_lookups, 1)
    ).astype(np.int32)
    table_dummy = np.random.normal(size=(num_embeddings, embedding_dim)).astype(
        np.float32
    )
    buffer_dummy = np.zeros((batch_size, embedding_dim), dtype=np.float32)

    expected = backward_manual_tc(
        grad_output, scatter_ids, gather_ids, table_dummy.shape
    )

    table_dummy = jax.device_put(table_dummy, sharding)
    grad_output = jax.device_put(grad_output, sharding)
    gather_ids = jax.device_put(gather_ids, sharding)
    scatter_ids = jax.device_put(scatter_ids, sharding)
    buffer_dummy = jax.device_put(buffer_dummy, sharding)

    @jax.jit
    def run_sc(table, gather_ids, scatter_ids, buffer, grad_output):
      return jax.shard_map(
          f_sc,
          mesh=mesh,
          in_specs=(
              jax.sharding.PartitionSpec(),
              jax.sharding.PartitionSpec(),
              jax.sharding.PartitionSpec(),
              jax.sharding.PartitionSpec(),
              jax.sharding.PartitionSpec(),
          ),
          out_specs=jax.sharding.PartitionSpec(),
          check_vma=False,
      )(table, gather_ids, scatter_ids, buffer, grad_output)

    result = run_sc(
        table_dummy, gather_ids, scatter_ids, buffer_dummy, grad_output
    )

    np.testing.assert_allclose(
        expected,
        result,
        rtol=1e-5,
        atol=1e-5,
    )


if __name__ == "__main__":
  absltest.main()
