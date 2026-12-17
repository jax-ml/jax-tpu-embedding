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
"""Verifies numerical execution and shape validation of `sc_all_to_all`."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental import layout
from jax.experimental import xla_metadata
import jax.numpy as jnp
from jax_tpu_embedding.spax import primitives
import numpy as np


class SCAllToAllTest(parameterized.TestCase):

  def test_sc_all_to_all(self):
    num_devices = len(jax.devices())
    mesh = jax.sharding.Mesh(jax.devices(), axis_names=("data",))
    data_sharding = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec("data")
    )
    operand_sharding = layout.Format(
        layout.Layout(
            major_to_minor=(0,),
            tiling=((8,),),
        ),
        data_sharding,
    )
    metadata_sharding = layout.Format(
        layout.Layout(
            major_to_minor=(0,),
            tiling=((8,),),
        ),
        data_sharding,
    )

    rows_per_pair = 256
    elems = 8
    local_len = num_devices * rows_per_pair * elems

    operand_3d = np.arange(num_devices * local_len, dtype=np.int32).reshape(
        num_devices, num_devices, rows_per_pair * elems
    )
    operand = jnp.asarray(operand_3d.reshape(-1))

    row_id = np.arange(num_devices * rows_per_pair, dtype=np.int32)
    starts_per_src = row_id * elems
    limits_per_src = (row_id + 1) * elems
    local_r = row_id % rows_per_pair

    starts = jnp.asarray(np.tile(starts_per_src, num_devices))
    limits = jnp.asarray(np.tile(limits_per_src, num_devices))
    dst_offsets = jnp.asarray(
        np.concatenate([
            (src * rows_per_pair + local_r) * elems
            for src in range(num_devices)
        ])
    )

    @xla_metadata.xla_metadata_call(
        compute_type="tpu_embedding", inlineable="false"
    )
    def sc_all_to_all_fn(operand, starts, limits, dst_offsets):
      return primitives.sc_all_to_all(
          operand,
          starts,
          limits,
          dst_offsets,
      )

    @jax.jit(out_shardings=operand_sharding)
    def all_to_all_jit_func(operand, starts, limits, dst_offsets):
      return jax.shard_map(
          sc_all_to_all_fn,
          mesh=mesh,
          in_specs=(
              jax.sharding.PartitionSpec("data"),
              jax.sharding.PartitionSpec("data"),
              jax.sharding.PartitionSpec("data"),
              jax.sharding.PartitionSpec("data"),
          ),
          out_specs=jax.sharding.PartitionSpec("data"),
      )(operand, starts, limits, dst_offsets)

    starts = jax.device_put(starts, metadata_sharding)
    limits = jax.device_put(limits, metadata_sharding)
    dst_offsets = jax.device_put(dst_offsets, metadata_sharding)
    operand = jax.device_put(operand, operand_sharding)

    result = all_to_all_jit_func(operand, starts, limits, dst_offsets)

    expected = operand_3d.transpose(1, 0, 2).reshape(-1)
    np.testing.assert_array_equal(result, expected)

  @parameterized.named_parameters(
      ("scalar_operand", (), (8,), (8,), (8,), "rank 1 or 2"),
      ("rank3_operand", (2, 4, 8), (8,), (8,), (8,), "rank 1 or 2"),
      ("rank2_starts", (16,), (2, 4), (8,), (8,), "must be 1D"),
      ("mismatched_metadata", (16,), (8,), (16,), (8,), "same shape"),
  )
  def test_invalid_shapes_raise_value_error(
      self,
      operand_shape,
      starts_shape,
      limits_shape,
      dst_offsets_shape,
      error_regex,
  ):
    with self.assertRaisesRegex(ValueError, error_regex):
      jax.eval_shape(
          primitives.sc_all_to_all,
          jax.ShapeDtypeStruct(operand_shape, jnp.int32),
          jax.ShapeDtypeStruct(starts_shape, jnp.int32),
          jax.ShapeDtypeStruct(limits_shape, jnp.int32),
          jax.ShapeDtypeStruct(dst_offsets_shape, jnp.int32),
      )


if __name__ == "__main__":
  absltest.main()
