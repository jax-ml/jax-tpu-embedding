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
import functools
import math

from absl.testing import absltest
import jax
from jax.experimental import layout
import jax.numpy as jnp
from jax_tpu_embedding.spax import primitives
import numpy as np

PAD_WIDTH = 8
INT_MAX = 2**31 - 1


def pad_length(arr: list[int]) -> list[int]:
  """Pads the array to the nearest multiple of PAD_WIDTH."""
  pad_len = (PAD_WIDTH - len(arr)) % PAD_WIDTH
  assert 0 <= pad_len < PAD_WIDTH
  assert (len(arr) + pad_len) % PAD_WIDTH == 0
  return arr + [INT_MAX] * pad_len


def round_up(x: int, y: int) -> int:
  """Rounds up x to the nearest multiple of y."""
  return math.ceil(x / y) * y


def build_csr(rows: list[list[int]]) -> tuple[jnp.ndarray, jnp.ndarray]:
  """Builds CSR row_ptrs and indices from a list of lists (COO format)."""
  row_ptrs_list = []
  indices_list = []
  curr_row_end = 0
  for row in rows:
    curr_row_end += len(row)
    padded_row = pad_length(row)
    indices_list.extend(padded_row)
    row_ptrs_list.append(curr_row_end)
    curr_row_end = round_up(curr_row_end, PAD_WIDTH)

  return (
      jnp.array(row_ptrs_list, dtype=jnp.int32),
      jnp.array(indices_list, dtype=jnp.int32),
  )


class SCSparseGatherTest(absltest.TestCase):

  def test_sc_sparse_gather(self):
    mesh = jax.sharding.Mesh(jax.devices(), axis_names=("data",))
    operand_sharding = layout.Format(
        layout.Layout(
            major_to_minor=(0, 1),
            tiling=((8,),),
        ),
        jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()),
    )
    row_ptrs_sharding = indices_sharding = layout.Format(
        layout.Layout(
            major_to_minor=(0,),
            tiling=((8,),),
        ),
        jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()),
    )
    # Setup dummy data
    table_depth = 4096
    table_width = 7
    # operand = [[0, 0, 0, 0, 0, 0, 0],
    #            [1, 1, 1, 1, 1, 1, 1],
    #            [2, 2, 2, 2, 2, 2, 2],
    #            ...,
    #            [4095, 4095, 4095, 4095, 4095, 4095, 4095]]
    operand = jnp.arange(0, table_depth).reshape(table_depth, 1) * jnp.ones(
        table_width, dtype=jnp.float32
    )
    # Generate `num_rows` random rows. Each row has between `1` and
    # `max_non_zeroes_per_row` indices, with indices ranging from `0` to
    # `table_depth - 1`.
    num_rows = 256
    max_non_zeroes_per_row = 1024
    coos = []
    np.random.seed(123)
    for _ in range(num_rows):
      row_size = np.random.randint(
          1, math.floor(max_non_zeroes_per_row / 2) + 1
      )
      row_indices = np.random.randint(0, table_depth, size=row_size).tolist()
      coos.append(row_indices)
    row_ptrs, indices = build_csr(coos)
    indices = jnp.pad(
        indices,
        (0, num_rows * max_non_zeroes_per_row - len(indices)),
        constant_values=INT_MAX,
    )

    @jax.named_call
    def sc_sparse_gather_fn(row_ptrs, indices, operand, max_non_zeroes_per_row):
      return primitives.sc_sparse_gather(
          operand,
          row_ptrs,
          indices,
          max_non_zeroes_per_row=max_non_zeroes_per_row,
      )

    @jax.jit(
        out_shardings=(
            layout.Format(
                layout.Layout(
                    major_to_minor=(0, 1),
                    tiling=((8,),),
                ),
                jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()),
            )
        ),
    )
    def gather_jit_func(row_ptrs, indices, operand):
      return jax.shard_map(
          functools.partial(
              sc_sparse_gather_fn, max_non_zeroes_per_row=max_non_zeroes_per_row
          ),
          mesh=mesh,
          in_specs=(
              jax.sharding.PartitionSpec(),
              jax.sharding.PartitionSpec(),
              jax.sharding.PartitionSpec(),
          ),
          out_specs=(jax.sharding.PartitionSpec()),
      )(row_ptrs, indices, operand)

    row_ptrs = jax.device_put(row_ptrs, row_ptrs_sharding)
    indices = jax.device_put(indices, indices_sharding)
    operand = jax.device_put(operand, operand_sharding)

    result = gather_jit_func(row_ptrs, indices, operand)

    all_indices = []
    for row in coos:
      all_indices.extend(row)
    expected = operand[jnp.array(all_indices)]
    np.testing.assert_allclose(result[: expected.shape[0]], expected)


if __name__ == "__main__":
  absltest.main()
