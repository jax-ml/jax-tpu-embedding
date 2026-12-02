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
from jax.experimental import layout
import jax.numpy as jnp
from jax_tpu_embedding.spax import primitives
import numpy as np


class DynamicSliceCsrTest(absltest.TestCase):

  def test_dynamic_slice_csr_jit(self):
    num_devices = len(jax.devices())
    num_scs = num_devices * 4

    num_minibatches = 2
    csr_pointer_size = 4 * num_scs
    row_ptr_size = 8

    mesh = jax.sharding.Mesh(jax.devices(), axis_names=("i",))
    sharding = layout.Format(
        layout.Layout(
            major_to_minor=(0,),
            tiling=((8,),),
        ),
        jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()),
    )

    logging.info("Running on mesh %s", mesh)

    def _dynamic_slice_csr(ptrs, offset, size):
      ptrs, begin, end = primitives.dynamic_slice_csr(
          ptrs, offset, size, num_minibatches
      )
      return (ptrs, begin, end)

    @jax.jit(
        out_shardings=(sharding, None, None),
    )
    def run_op(ptrs, offset, size):
      return jax.shard_map(
          _dynamic_slice_csr,
          mesh=mesh,
          in_specs=(
              jax.sharding.PartitionSpec(),
              jax.sharding.PartitionSpec(),
              jax.sharding.PartitionSpec(),
          ),
          out_specs=(
              jax.sharding.PartitionSpec(),
              jax.sharding.PartitionSpec(),
              jax.sharding.PartitionSpec(),
          ),
          check_vma=False,
      )(ptrs, offset, size)

    # Minibatch 0
    row_ptrs_arr = [
        (i + 1) * row_ptr_size
        for i in range(csr_pointer_size * num_minibatches)
    ]

    row_ptrs = jnp.array(row_ptrs_arr, dtype=jnp.int32)
    res_ptrs, begin, end = run_op(row_ptrs, 0, csr_pointer_size)

    expected_ptrs_arr = [
        (i + 1) * row_ptr_size for i in range(csr_pointer_size)
    ]
    expected_ptrs = np.asarray(expected_ptrs_arr, dtype=jnp.int32)
    np.testing.assert_array_equal(np.asarray(res_ptrs), expected_ptrs)
    self.assertEqual(begin.item(), 0)
    self.assertEqual(end.item(), csr_pointer_size * row_ptr_size)

    # Minibatch 1

    res_ptrs2, begin2, end2 = run_op(
        row_ptrs, csr_pointer_size, csr_pointer_size
    )

    expected_ptrs_arr = [
        (i + 1) * row_ptr_size for i in range(csr_pointer_size)
    ]
    expected_ptrs = np.asarray(expected_ptrs_arr, dtype=jnp.int32)
    np.testing.assert_array_equal(np.asarray(res_ptrs2), expected_ptrs)
    self.assertEqual(begin2.item(), csr_pointer_size * row_ptr_size)
    self.assertEqual(end2.item(), csr_pointer_size * 2 * row_ptr_size)

  def test_lowering_to_custom_call(self):
    """Verifies that the JAXPR contains the correct CustomCall target."""
    row_ptrs = jnp.zeros((10,), dtype=jnp.int32)
    dynamic_slice_csr_fn = (
        lambda ptrs, offset, size: primitives.dynamic_slice_csr(
            ptrs, offset, size, num_minibatches=1
        )
    )
    jaxpr = jax.make_jaxpr(dynamic_slice_csr_fn)(row_ptrs, 0, 5)

    logging.info("jaxpr is %s", jaxpr)

    # Check for the custom call target string in the jaxpr
    self.assertIn("dynamic_slice_csr", str(jaxpr))


if __name__ == "__main__":
  absltest.main()
