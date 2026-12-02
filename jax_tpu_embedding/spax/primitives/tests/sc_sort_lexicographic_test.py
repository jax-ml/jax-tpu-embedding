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
"""Tests for SparseCore SortLexicographic primitive."""

from absl.testing import absltest
import jax
from jax.experimental.scheduling_groups import xla_metadata_call
import jax.numpy as jnp
from jax_tpu_embedding.spax import primitives
import numpy as np

_INT32_MAX = 2147483647
_NUM_ROWS = 4
_PADDED_ROW_COUNT = 16
_BUF_SIZE = 64


def _lower_sort_lexicographic(
    row_ptrs: jax.Array,
    local_ids: jax.Array,
    sample_ids: jax.Array,
    gains: jax.Array,
) -> tuple[jax.Array, ...]:
  return primitives.sc_sort_lexicographic(
      row_ptrs,
      local_ids,
      sample_ids,
      gains,
      num_rows=4,
      max_non_zeroes_per_row=256,
      key_bitwidth=6,
      is_input_padded=True,
      enable_megacore=True,
  )


@jax.jit
@xla_metadata_call(compute_type="tpu_embedding", inlineable="false")
def _run_sort_lexicographic_on_sc(
    row_ptrs: jax.Array,
    local_ids: jax.Array,
    sample_ids: jax.Array,
    gains: jax.Array,
) -> tuple[jax.Array, ...]:
  return primitives.sc_sort_lexicographic(
      row_ptrs,
      local_ids,
      sample_ids,
      gains,
      num_rows=_NUM_ROWS,
      max_non_zeroes_per_row=_BUF_SIZE,
      key_bitwidth=4,
      is_input_padded=True,
      enable_megacore=True,
  )


class ScSortLexicographicTest(absltest.TestCase):

  def test_lowering_emits_expected_custom_call(self):
    row_ptrs = jnp.zeros((16,), dtype=jnp.int32)
    local_ids = jnp.zeros((256,), dtype=jnp.int32)
    sample_ids = jnp.zeros((256,), dtype=jnp.int32)
    gains = jnp.ones((256,), dtype=jnp.float32)

    hlo_text = (
        jax.jit(_lower_sort_lexicographic)
        .lower(row_ptrs, local_ids, sample_ids, gains)
        .as_text(dialect="hlo")
    )
    self.assertIn('custom_call_target="SortLexicographic"', hlo_text)
    self.assertIn('"enable_megacore": true', hlo_text.lower())

  def test_sort_lexicographic_megacore(self):
    rows_local = [
        np.array([9, 3, 9, 1, 3], dtype=np.int32),
        np.array([7, 4, 7, 2], dtype=np.int32),
        np.array([5, 5, 2, 1, 5, 2], dtype=np.int32),
        np.array([8, 2, 1, 8], dtype=np.int32),
    ]
    rows_sample = [
        np.array([10, 11, 12, 13, 14], dtype=np.int32),
        np.array([20, 21, 22, 23], dtype=np.int32),
        np.array([30, 31, 32, 33, 34, 35], dtype=np.int32),
        np.array([40, 41, 42, 43], dtype=np.int32),
    ]
    rows_gains = [
        np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32),
        np.array([0.5, 1.5, 2.5, 3.5], dtype=np.float32),
        np.array([1.25, 2.25, 3.25, 4.25, 5.25, 6.25], dtype=np.float32),
        np.array([0.25, 0.75, 1.75, 2.75], dtype=np.float32),
    ]

    row_ptrs_np = np.zeros((_PADDED_ROW_COUNT,), dtype=np.int32)
    local_ids_np = np.full((_BUF_SIZE,), _INT32_MAX, dtype=np.int32)
    sample_ids_np = np.full((_BUF_SIZE,), _INT32_MAX, dtype=np.int32)
    gains_np = np.zeros((_BUF_SIZE,), dtype=np.float32)

    offset = 0
    for row_idx in range(_PADDED_ROW_COUNT):
      if row_idx < _NUM_ROWS:
        count = len(rows_local[row_idx])
        local_ids_np[offset : offset + count] = rows_local[row_idx]
        sample_ids_np[offset : offset + count] = rows_sample[row_idx]
        gains_np[offset : offset + count] = rows_gains[row_idx]
        row_ptrs_np[row_idx] = offset + count
        offset += (count + 7) & ~7
      else:
        row_ptrs_np[row_idx] = offset

    (
        out_ptrs,
        sorted_local_ids,
        sorted_sample_ids,
        sorted_gains,
    ) = _run_sort_lexicographic_on_sc(
        jnp.asarray(row_ptrs_np),
        jnp.asarray(local_ids_np),
        jnp.asarray(sample_ids_np),
        jnp.asarray(gains_np),
    )

    offset = 0
    for row_idx in range(_NUM_ROWS):
      order = np.argsort(rows_local[row_idx], kind="stable")
      exp_local = rows_local[row_idx][order]
      exp_sample = rows_sample[row_idx][order]
      exp_gains = rows_gains[row_idx][order]
      count = len(exp_local)

      self.assertEqual(int(out_ptrs[row_idx]), offset + count)
      np.testing.assert_array_equal(
          sorted_local_ids[offset : offset + count], exp_local
      )
      np.testing.assert_array_equal(
          sorted_sample_ids[offset : offset + count], exp_sample
      )
      np.testing.assert_allclose(
          sorted_gains[offset : offset + count], exp_gains, atol=1e-6
      )
      offset += (count + 7) & ~7


if __name__ == "__main__":
  absltest.main()
