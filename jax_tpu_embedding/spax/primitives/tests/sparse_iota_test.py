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
from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental import xla_metadata
import jax.numpy as jnp
from jax_tpu_embedding.spax import primitives
import numpy as np

sparse_iota = primitives.sparse_iota
set_xla_metadata = xla_metadata.set_xla_metadata


def compute_expected_sparse_iota(row_sizes, pad_size, pad_value):
  expected_output = []
  offset = 0
  for size in row_sizes:
    cols = list(range(offset, offset + size))
    # Round up to multiple of pad_size
    padded_size = ((size + pad_size - 1) // pad_size) * pad_size
    num_pads = padded_size - size
    if num_pads < 0:
      num_pads = 0

    pads = [pad_value] * int(num_pads)
    expected_output.extend(cols)
    expected_output.extend(pads)
    offset += size
  return expected_output


def get_test_cases():
  cases = []
  # 1. All rows max size
  cases.append(([256] * 16, 8))
  cases.append(([256] * 16, 16))
  # 2. All rows empty
  cases.append(([0] * 8, 8))
  # 3. Corner cases
  cases.append(([0, 2, 24, 0, 0, 0, 0, 0], 8))
  # 4. Monotonically increasing (Existing)
  cases.append(([1, 2, 3, 4, 5, 6, 7, 8], 8))
  # 5. Constant non-zero size
  cases.append(([15] * 8, 8))
  # 6. Random-looking hand-selected
  cases.append(([7, 14, 20, 0, 24, 0, 13, 0], 8))
  # 7. Large cases triggering wrap-around
  base_7 = [256, 128, 256, 256, 256, 64, 32, 256]
  cases.append((base_7 * 2, 8))
  # 8. Large cases with off-by-one-like sizes
  base_8 = [253, 123, 249, 255, 253, 59, 25, 256]
  cases.append((base_8 * 2, 8))

  expanded_cases = []
  for row_sizes, pad_size in cases:
    padded_row_sizes = [
        ((size + pad_size - 1) // pad_size) * pad_size for size in row_sizes
    ]
    cumsum_padded = [0] + list(np.cumsum(padded_row_sizes)[:-1])
    row_pointers = [cumsum_padded[i] + size for i, size in enumerate(row_sizes)]
    expanded_cases.append((row_sizes, pad_size, row_pointers))

  return expanded_cases


class SparseIotaTest(parameterized.TestCase):

  def _run_sparse_iota(
      self,
      row_pointers,
      max_non_zeroes,
      max_non_zeroes_per_row,
      pad_value,
      max_pad_per_row,
  ):

    @jax.jit
    def test_func(ptrs):
      with xla_metadata.set_xla_metadata(_xla_compute_type="sparse"):
        return sparse_iota(
            ptrs,
            max_non_zeroes=max_non_zeroes,
            max_non_zeroes_per_row=max_non_zeroes_per_row,
            pad_value=pad_value,
            max_pad_per_row=max_pad_per_row,
        )

    return test_func(row_pointers)

  @parameterized.parameters(get_test_cases())
  def test_sparse_iota(self, row_sizes, pad_size, row_pointers):
    pad_value = np.iinfo(np.int32).max

    max_non_zeroes_per_row = 256
    max_non_zeroes = max(2048, max_non_zeroes_per_row * len(row_sizes))
    max_pad_per_row = pad_size

    expected_output = compute_expected_sparse_iota(
        row_sizes, pad_size, pad_value
    )

    # Pad expected_output with zeros up to max_non_zeroes.
    if len(expected_output) < max_non_zeroes:
      expected_output.extend([0] * (max_non_zeroes - len(expected_output)))

    res = self._run_sparse_iota(
        jnp.array(row_pointers, dtype=np.int32),
        max_non_zeroes=max_non_zeroes,
        max_non_zeroes_per_row=max_non_zeroes_per_row,
        pad_value=pad_value,
        max_pad_per_row=max_pad_per_row,
    )

    res = res[0]  # unpack the multiple_results tuple

    np.testing.assert_array_equal(
        res, np.array(expected_output, dtype=np.int32)
    )


if __name__ == "__main__":
  absltest.main()
