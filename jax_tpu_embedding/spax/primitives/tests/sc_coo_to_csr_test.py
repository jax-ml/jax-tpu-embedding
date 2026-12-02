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
"""Tests for SparseCore CooToCsr primitive."""

from absl.testing import absltest
import jax
from jax.experimental.scheduling_groups import xla_metadata_call
import jax.numpy as jnp
from jax_tpu_embedding.spax import primitives
import numpy as np

_INT32_MAX = 2147483647
_NUM_ROWS = 4
_PADDED_ROW_COUNT = 16
_ACTIVE_LEN = 32
_BUF_SIZE = 256


def _lower_coo_to_csr(
    row_ids: jax.Array,
    local_ids: jax.Array,
    sample_ids: jax.Array,
    gains: jax.Array,
) -> tuple[jax.Array, ...]:
  dyn_size = jnp.int32(32)
  return primitives.sc_coo_to_csr(
      row_ids,
      local_ids,
      sample_ids,
      gains,
      num_rows=4,
      padded_row_count=16,
      max_non_zeroes_per_row=256,
      dynamic_size=dyn_size,
      is_input_padded=True,
      enable_megacore=True,
  )


@jax.jit
@xla_metadata_call(compute_type="tpu_embedding", inlineable="false")
def _run_coo_to_csr_on_sc(
    row_ids: jax.Array,
    local_ids: jax.Array,
    sample_ids: jax.Array,
    gains: jax.Array,
) -> tuple[jax.Array, ...]:
  dyn_size = jnp.int32(_ACTIVE_LEN)
  return primitives.sc_coo_to_csr(
      row_ids,
      local_ids,
      sample_ids,
      gains,
      num_rows=_NUM_ROWS,
      padded_row_count=_PADDED_ROW_COUNT,
      max_non_zeroes_per_row=_BUF_SIZE,
      dynamic_size=dyn_size,
      is_input_padded=True,
      enable_megacore=True,
  )


class ScCooToCsrTest(absltest.TestCase):

  def test_lowering_emits_expected_custom_calls(self):
    row_ids = jnp.zeros((256,), dtype=jnp.int32)
    local_ids = jnp.zeros((256,), dtype=jnp.int32)
    sample_ids = jnp.zeros((256,), dtype=jnp.int32)
    gains = jnp.ones((256,), dtype=jnp.float32)

    hlo_text = (
        jax.jit(_lower_coo_to_csr)
        .lower(row_ids, local_ids, sample_ids, gains)
        .as_text(dialect="hlo")
    )
    self.assertIn('custom_call_target="ConvertStaticToDynamic"', hlo_text)
    self.assertIn('custom_call_target="CooToCsr"', hlo_text)
    self.assertIn('"enable_megacore": true', hlo_text.lower())

  def test_coo_to_csr_megacore(self):
    # Active prefix [0:32] with some INT_MAX padded entries.
    active_row_ids = np.array(
        [
            2,
            0,
            3,
            1,
            0,
            2,
            _INT32_MAX,
            1,
            3,
            0,
            2,
            1,
            0,
            _INT32_MAX,
            2,
            3,
            1,
            0,
            2,
            3,
            1,
            0,
            2,
            1,
            _INT32_MAX,
            0,
            3,
            2,
            1,
            0,
            2,
            3,
        ],
        dtype=np.int32,
    )
    active_local_ids = np.array(
        [
            5,
            9,
            2,
            7,
            3,
            5,
            0,
            4,
            1,
            9,
            2,
            7,
            1,
            0,
            5,
            2,
            4,
            3,
            1,
            8,
            2,
            9,
            5,
            4,
            0,
            1,
            1,
            2,
            7,
            3,
            1,
            8,
        ],
        dtype=np.int32,
    )
    active_sample_ids = np.arange(_ACTIVE_LEN, dtype=np.int32) // 4
    active_gains = (np.arange(_ACTIVE_LEN, dtype=np.float32) + 1.0) * 0.25

    row_ids_np = np.full((_BUF_SIZE,), _INT32_MAX, dtype=np.int32)
    local_ids_np = np.full((_BUF_SIZE,), _INT32_MAX, dtype=np.int32)
    sample_ids_np = np.full((_BUF_SIZE,), _INT32_MAX, dtype=np.int32)
    gains_np = np.zeros((_BUF_SIZE,), dtype=np.float32)

    row_ids_np[:_ACTIVE_LEN] = active_row_ids
    local_ids_np[:_ACTIVE_LEN] = active_local_ids
    sample_ids_np[:_ACTIVE_LEN] = active_sample_ids
    gains_np[:_ACTIVE_LEN] = active_gains

    row_ptrs, csr_local_ids, csr_sample_ids, csr_gains = _run_coo_to_csr_on_sc(
        jnp.asarray(row_ids_np),
        jnp.asarray(local_ids_np),
        jnp.asarray(sample_ids_np),
        jnp.asarray(gains_np),
    )

    offset = 0
    for row_idx in range(_NUM_ROWS):
      mask = active_row_ids == row_idx
      exp_local = active_local_ids[mask]
      exp_sample = active_sample_ids[mask]
      exp_gains = active_gains[mask]

      count = len(exp_local)
      self.assertEqual(int(row_ptrs[row_idx]), offset + count)
      np.testing.assert_array_equal(
          csr_local_ids[offset : offset + count], exp_local
      )
      np.testing.assert_array_equal(
          csr_sample_ids[offset : offset + count], exp_sample
      )
      np.testing.assert_allclose(
          csr_gains[offset : offset + count], exp_gains, atol=1e-6
      )
      aligned_end = (offset + count + 7) & ~7
      np.testing.assert_array_equal(
          csr_local_ids[offset + count : aligned_end],
          np.full(
              (aligned_end - (offset + count),), _INT32_MAX, dtype=np.int32
          ),
      )
      offset = aligned_end


if __name__ == "__main__":
  absltest.main()
