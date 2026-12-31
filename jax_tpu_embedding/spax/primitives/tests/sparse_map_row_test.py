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
"""Verifies `sparse_map_row` execution across CSR and ELL patterns on TPU."""

from absl.testing import absltest
import jax
from jax.experimental import xla_metadata
import jax.numpy as jnp
from jax_tpu_embedding.spax import primitives
import numpy as np

sparse_map_row = primitives.sparse_map_row
sc_gather = primitives.sc_gather
sc_scatter = primitives.sc_scatter

_MAX_IDS_PER_ROW = 16
_MAX_UNIQUE_IDS_PER_ROW = 8
_PAD_VALUE = int(jnp.iinfo(jnp.int32).max)


def _add_bounded_row(unused_row_idx, unused_nnz, cols, vals, s):
  """Adds `s` to `vals` after verifying that row buffers have length 8."""
  if cols.shape != (8,) or vals.shape != (8,):
    raise ValueError(
        f"Expected (8,) row buffers, got {cols.shape}, {vals.shape}"
    )
  return cols, vals + s


def _reduce_duplicates_row(unused_row_idx, unused_nnz, local_ids):
  """Packs distinct ids of `local_ids` into an `_MAX_UNIQUE_IDS_PER_ROW` row."""
  if local_ids.shape != (_MAX_IDS_PER_ROW,):
    raise ValueError(
        f"Expected ({_MAX_IDS_PER_ROW},) row buffer, got {local_ids.shape}"
    )
  valid = local_ids != _PAD_VALUE
  previous_ids = jax.lax.pad(
      local_ids,
      jnp.array(_PAD_VALUE, dtype=local_ids.dtype),
      ((1, -1, 0),),
  )
  uniques_mask = jnp.where(
      valid, (local_ids != previous_ids).astype(jnp.int32), 0
  )
  unique_slots = jnp.where(
      uniques_mask == 1,
      jnp.cumsum(uniques_mask) - 1,
      _PAD_VALUE,
  )
  unique_ids = sc_scatter(
      jnp.full((_MAX_UNIQUE_IDS_PER_ROW,), _PAD_VALUE, dtype=local_ids.dtype),
      unique_slots,
      local_ids,
      mode="overwrite",
  )
  return (unique_ids,)


def _add_offset_row(unused_row_idx, unused_nnz, cols, row_vals, offset):
  return cols, row_vals + offset


def _scale_values_row(unused_row_idx, unused_nnz, cols, row_vals, factor):
  return cols, row_vals * factor


@xla_metadata.xla_metadata_call(
    compute_type="tpu_embedding", inlineable="false"
)
def _two_sparse_map_rows(csr_row_ptrs, csr_indices, csr_values, scalar):
  step1_row_ptrs, step1_indices, step1_values = sparse_map_row(
      _add_offset_row, (csr_row_ptrs, csr_indices, csr_values), scalar
  )
  return sparse_map_row(
      _scale_values_row,
      (step1_row_ptrs, step1_indices, step1_values),
      scalar,
  )


class SparseMapRowTest(absltest.TestCase):

  def _run_sparse_map_row(self, map_fn, csrs, *args, **kwargs):
    """Helper to wrap jitting and XLA metadata for sparse_map_row."""

    @jax.jit
    @xla_metadata.xla_metadata_call(
        compute_type="tpu_embedding", inlineable="false"
    )
    def test_func(c, *a):
      return sparse_map_row(map_fn, c, *a, **kwargs)

    return test_func(csrs, *args)

  def _get_dummy_padded_csr(self, dtype=jnp.float32):
    """Returns hardware-padded dummy CSR arrays for testing."""
    # Return row pointers aligned to 8 elements. The scatter operation expects
    # this format.
    row_ptrs = jnp.array([0, 8, 16, 16, 16, 16, 16, 16], dtype=jnp.int32)
    indices = jnp.array(
        [0, 1, 1, 2, 2, 3, 4, -1, 0, 1, 1, 2, 2, 3, 4, -1], dtype=jnp.int32
    )
    values = jnp.array(
        [10, 20, 30, 40, 50, 60, 70, -1, 90, 100, 110, 120, 130, 140, 150, -1],
        dtype=dtype,
    )
    return row_ptrs, indices, values

  def test_sparse_map_row_add(self):
    row_ptrs, indices, values = self._get_dummy_padded_csr(dtype=jnp.int32)
    scalar = jnp.array(42, dtype=jnp.int32)

    def simple_add(unused_row_idx, unused_nnz, cols, vals, s):
      return cols, vals + s

    res_row_ptrs, res_indices, res_values = self._run_sparse_map_row(
        simple_add, (row_ptrs, indices, values), scalar
    )

    expected_values = values + scalar

    np.testing.assert_array_equal(res_row_ptrs, row_ptrs)
    np.testing.assert_array_equal(res_indices, indices)
    np.testing.assert_array_equal(res_values, expected_values)

  def test_sparse_map_row_max_non_zeroes_per_row(self):
    """Bounds the per-row buffers seen by the mapped function."""
    row_ptrs, indices, values = self._get_dummy_padded_csr(dtype=jnp.int32)
    scalar = jnp.array(42, dtype=jnp.int32)

    res_row_ptrs, res_indices, res_values = self._run_sparse_map_row(
        _add_bounded_row,
        (row_ptrs, indices, values),
        scalar,
        max_non_zeroes_per_row=8,
    )

    np.testing.assert_array_equal(res_row_ptrs, row_ptrs)
    np.testing.assert_array_equal(res_indices, indices)
    np.testing.assert_array_equal(res_values, values + scalar)

  def test_sparse_map_row_reduce_duplicates_ell(self):
    """Reduces duplicates into an ELL table narrower than the input rows."""
    row_ptrs = jnp.array([16, 32, 32, 32, 32, 32, 32, 32], dtype=jnp.int32)
    indices = jnp.array(
        [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7]
        + [1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, _PAD_VALUE, _PAD_VALUE],
        dtype=jnp.int32,
    )

    row_sizes, unique_ids_tbl = self._run_sparse_map_row(
        _reduce_duplicates_row,
        (row_ptrs, indices),
        max_non_zeroes_per_row=_MAX_IDS_PER_ROW,
        output_format="ell",
    )

    self.assertEqual(
        unique_ids_tbl.shape, (row_ptrs.shape[0], _MAX_UNIQUE_IDS_PER_ROW)
    )
    np.testing.assert_array_equal(row_sizes, [8, 2, 0, 0, 0, 0, 0, 0])
    # Only the rows that produced elements are written.
    np.testing.assert_array_equal(unique_ids_tbl[0], [0, 1, 2, 3, 4, 5, 6, 7])
    np.testing.assert_array_equal(
        unique_ids_tbl[1],
        [
            1,
            2,
            _PAD_VALUE,
            _PAD_VALUE,
            _PAD_VALUE,
            _PAD_VALUE,
            _PAD_VALUE,
            _PAD_VALUE,
        ],
    )

  def test_sparse_map_row_multiply(self):
    row_ptrs, indices, values = self._get_dummy_padded_csr(dtype=jnp.int32)
    scale = jnp.array(2, dtype=jnp.int32)

    def complex_op(unused_row_idx, unused_nnz, cols, vals, s):
      res = (vals * s) + cols
      return cols, jnp.maximum(res, 30)

    res_row_ptrs, res_indices, res_values = self._run_sparse_map_row(
        complex_op, (row_ptrs, indices, values), scale
    )

    res_expected = (values * scale) + indices
    expected_values = jnp.maximum(res_expected, 30)

    np.testing.assert_array_equal(res_row_ptrs, row_ptrs)
    np.testing.assert_array_equal(res_indices, indices)
    np.testing.assert_array_equal(res_values, expected_values)

  def test_sparse_map_row_mixed_args(self):
    """Tests sparse_map_row with a CSR matrix and mixed scalar arguments.

    Maps over one CSR matrix with two trailing scalar arguments (int32 and
    float32).
    """
    row_ptrs, indices, values = self._get_dummy_padded_csr(dtype=jnp.float32)
    scalar_int = jnp.array(5, dtype=jnp.int32)
    scalar_float = jnp.array(2.5, dtype=jnp.float32)

    def mixed_op(unused_row_idx, unused_nnz, cols, vals, s_int, s_float):
      return cols + s_int, vals + s_float

    res_row_ptrs, res_indices, res_values = self._run_sparse_map_row(
        mixed_op, (row_ptrs, indices, values), scalar_int, scalar_float
    )

    expected_indices = indices + scalar_int
    expected_values = values + scalar_float
    np.testing.assert_array_equal(res_row_ptrs, row_ptrs)
    np.testing.assert_array_equal(res_indices, expected_indices)
    np.testing.assert_allclose(res_values, expected_values)

  def test_sparse_map_row_add_two_csrs(self):
    """Tests sparse_map_row with multiple CSR operands."""
    row_ptrs1, indices1, values1 = self._get_dummy_padded_csr(dtype=jnp.float32)
    row_ptrs2, indices2, values2 = self._get_dummy_padded_csr(dtype=jnp.float32)

    # This sums the values because we pass equal column indices for both CSRs.
    # This is not a true general sparse row addition.
    def map_fn(
        unused_row_idx,
        unused_nnz1,
        cols1,
        vals1,
        unused_nnz2,
        unused_cols2,
        vals2,
    ):
      return cols1, vals1 + vals2

    res_row_ptrs, res_indices, res_values = self._run_sparse_map_row(
        map_fn,
        [
            (row_ptrs1, indices1, values1),
            (row_ptrs2, indices2, values2),
        ],
    )

    expected_values = values1 + values2

    np.testing.assert_array_equal(res_row_ptrs, row_ptrs1)
    np.testing.assert_array_equal(res_indices, indices1)
    np.testing.assert_allclose(res_values, expected_values)

  def test_sparse_map_row_calculate_reverse_index(self):
    """Tests reverse index calculation using sparse_map_row."""
    row_ptrs, indices, values = self._get_dummy_padded_csr(dtype=jnp.int32)

    def rev_idx_map_fn(unused_row_idx, unused_nnz, local_ids, unused_weights):
      # Calculate reverse index for unique elements assuming locally sorted IDs
      # by comparing with the previous element.
      valid_mask = local_ids != -1
      shifted = jax.lax.pad(
          local_ids,
          jnp.array(jnp.iinfo(local_ids.dtype).max, dtype=local_ids.dtype),
          ((1, -1, 0),),
      )
      uniques_mask = (local_ids != shifted).astype(jnp.int32)
      rev_idx = jnp.where(valid_mask, jnp.cumsum(uniques_mask) - 1, -1)
      return local_ids, rev_idx

    res_row_ptrs, res_indices, reverse_index_map_values = (
        self._run_sparse_map_row(rev_idx_map_fn, (row_ptrs, indices, values))
    )

    # Each non-empty row holds [0, 1, 1, 2, 2, 3, 4, -1] ->
    # rev_idx [0, 1, 1, 2, 2, 3, 4, -1].
    expected_rev_idx = []
    for i, start in enumerate(row_ptrs[:-1]):
      end = row_ptrs[i + 1]
      if start < end:
        row_indices = indices[start:end]
        mask = np.concatenate([[True], row_indices[1:] != row_indices[:-1]])
        valid_mask = row_indices != -1
        rev = np.where(valid_mask, np.cumsum(mask) - 1, -1)
        expected_rev_idx.extend(rev.tolist())
    expected_values = jnp.array(expected_rev_idx, dtype=jnp.int32)

    np.testing.assert_array_equal(res_row_ptrs, row_ptrs)
    np.testing.assert_array_equal(res_indices, indices)
    np.testing.assert_array_equal(reverse_index_map_values, expected_values)

  def test_sparse_map_row_reduce_duplicates(self):
    """Tests reduce duplicates using sparse_map_row."""
    row_ptrs, indices, values = self._get_dummy_padded_csr(dtype=jnp.int32)

    def reduce_duplicates_fn_sim(
        unused_row_idx, unused_nnz, local_ids, unused_weights
    ):
      """Reduces duplicate `local_ids` within a single row."""
      valid_mask = local_ids != -1
      shifted = jax.lax.pad(
          local_ids,
          jnp.array(jnp.iinfo(local_ids.dtype).max, dtype=local_ids.dtype),
          ((1, -1, 0),),
      )
      uniques_mask = jnp.where(
          valid_mask, (local_ids != shifted).astype(jnp.int32), 0
      )
      rev_idx = jnp.cumsum(uniques_mask) - 1

      unique_rev_idx = jnp.where(
          uniques_mask == 1, rev_idx, jnp.iinfo(rev_idx.dtype).max
      )
      reduced_ids = jnp.full((local_ids.shape[0],), -1, dtype=local_ids.dtype)
      reduced_ids_1d = sc_scatter(
          reduced_ids, unique_rev_idx, local_ids, mode="overwrite"
      )
      return local_ids, reduced_ids_1d

    res_row_ptrs, res_indices, res_reduced_ids = self._run_sparse_map_row(
        reduce_duplicates_fn_sim,
        (row_ptrs, indices, values),
    )

    expected_reduced_ids = np.full(indices.shape, -1, dtype=indices.dtype)
    for i, start in enumerate(row_ptrs[:-1]):
      end = row_ptrs[i + 1]
      if start < end:
        row_indices = indices[start:end]
        valid_mask = row_indices != -1
        mask = np.where(
            valid_mask,
            np.concatenate([[True], row_indices[1:] != row_indices[:-1]]),
            False,
        )
        uniques = row_indices[mask]
        expected_reduced_ids[start : start + len(uniques)] = uniques

    np.testing.assert_array_equal(res_row_ptrs, row_ptrs)
    np.testing.assert_array_equal(res_indices, indices)
    np.testing.assert_array_equal(res_reduced_ids, expected_reduced_ids)

  def test_sparse_map_row_local_gradient_reduction(self):
    """Tests local gradient reduction using sparse_map_row."""
    row_ptrs, indices, sample_ids = self._get_dummy_padded_csr(dtype=jnp.int32)
    key = jax.random.PRNGKey(0)
    key1, unused_key2 = jax.random.split(key)
    sample_count = 256
    vector_dim = 8

    # gains data
    gains = jnp.arange(indices.shape[0], dtype=jnp.float32)
    gradient_vectors = jax.random.normal(
        key1, (sample_count, vector_dim), dtype=jnp.float32
    )

    # Gather local gradient vectors. Executed on default device.
    local_gradient_vectors = sc_gather(gradient_vectors, sample_ids)

    def reduce_local_gradients_fn_sim(
        unused_row_idx,
        unused_nnz,
        local_ids,
        unused_sample_ids,
        gradient_vectors,
        gains,
        rev_idx,
    ):

      # Apply gains to gradient vectors.
      broadcasted_gains = jax.lax.broadcast_in_dim(
          gains, gradient_vectors.shape, broadcast_dimensions=(0,)
      )
      scaled_gradient_vectors = gradient_vectors * broadcasted_gains

      # Initialize the 2D reduced gradient vectors.
      reduced_gradient_vectors = jnp.full(
          (local_ids.shape[0], vector_dim), 0, dtype=gradient_vectors.dtype
      )

      # scatter to reduce local gradient vectors.
      reduced_gradient_vectors = sc_scatter(
          reduced_gradient_vectors,
          rev_idx,
          scaled_gradient_vectors,
          mode="add",
      )

      return local_ids, reduced_gradient_vectors

    # Simulated reverse index mask for testing.
    rev_idx = jnp.array(
        [0, 1, 1, 2, 2, 3, 4, -1, 0, 1, 1, 2, 2, 3, 4, -1], dtype=jnp.int32
    )

    res_row_ptrs, res_indices, res_reduced_gradient_vectors = (
        self._run_sparse_map_row(
            reduce_local_gradients_fn_sim,
            (
                row_ptrs,
                indices,
                sample_ids,
                local_gradient_vectors,
                gains,
                rev_idx,
            ),
        )
    )

    expected_reduced_gradient_vectors = np.zeros(
        (res_indices.shape[0], vector_dim), dtype=gradient_vectors.dtype
    )

    for i, start in enumerate(row_ptrs[:-1]):
      end = row_ptrs[i + 1]
      if start < end:
        reverse_indices = rev_idx[start:end]
        gains_2d = gains[start:end].reshape(-1, 1)
        gradient_vectors_2d = local_gradient_vectors[start:end]
        scaled_gradient_vectors = gradient_vectors_2d * gains_2d

        _expected_reduced_gradient_vectors = np.zeros(
            (len(reverse_indices), vector_dim), dtype=gradient_vectors.dtype
        )
        for j, rev_idx_val in enumerate(reverse_indices):
          if rev_idx_val != -1:
            _expected_reduced_gradient_vectors[
                rev_idx_val
            ] += scaled_gradient_vectors[j]
        expected_reduced_gradient_vectors[
            start : start + len(reverse_indices)
        ] = _expected_reduced_gradient_vectors

    np.testing.assert_array_equal(res_row_ptrs, row_ptrs)
    np.testing.assert_array_equal(res_indices, indices)
    np.testing.assert_array_equal(
        res_reduced_gradient_vectors, expected_reduced_gradient_vectors
    )

  def test_sparse_map_row_gather_activations(self):
    """Tests sparse_map_row with gather operations."""
    csr_row_ptrs, indices, _ = self._get_dummy_padded_csr(dtype=jnp.int32)
    key = jax.random.PRNGKey(0)
    key1, unused_key2 = jax.random.split(key)
    num_vectors = 16
    vector_dim = 8

    # gains and activation vectors.
    gains = jnp.arange(indices.shape[0], dtype=jnp.float32)
    activation_vectors = jax.random.normal(
        key1, (num_vectors, vector_dim), dtype=jnp.float32
    )

    def gather_fn(
        unused_row,
        unused_nz1,
        indices,
        reverse_index,
        gains,
        unused_nz2,
        unused_unique_ids,
        activation_vectors,
    ):
      # Guard padded -1 indices before gathering and zero their outputs.
      valid_mask = reverse_index != -1
      safe_reverse_index = jnp.where(valid_mask, reverse_index, 0)
      # Gather activation vectors.
      gathered_vectors = sc_gather(activation_vectors, safe_reverse_index)
      # Apply gains to activation vectors.
      broadcasted_gains = jax.lax.broadcast_in_dim(
          gains, gathered_vectors.shape, broadcast_dimensions=(0,)
      )
      broadcasted_mask = jax.lax.broadcast_in_dim(
          valid_mask, gathered_vectors.shape, broadcast_dimensions=(0,)
      )
      weighted_vectors = jnp.where(
          broadcasted_mask, gathered_vectors * broadcasted_gains, 0.0
      )
      return indices, weighted_vectors

    # Simulated reverse index for testing.
    rev_idx = jnp.array(
        [0, 1, 1, 2, 2, 3, 4, -1, 0, 1, 1, 2, 2, 3, 4, -1], dtype=jnp.int32
    )
    unique_local_id = jnp.array(
        [0, 1, 2, 3, 4, -1, -1, -1, 0, 1, 2, 3, 4, -1, -1, -1], dtype=jnp.int32
    )

    # activation row pointers also need to be correctly set up for the
    # mapped function.
    activation_row_ptrs = jnp.array(
        [0, 8, 16, 16, 16, 16, 16, 16],
        dtype=jnp.int32,
    )

    sparse_csr = (csr_row_ptrs, indices, rev_idx, gains)
    vectors_csr = (activation_row_ptrs, unique_local_id, activation_vectors)
    res_row_ptrs, res_indices, res_weighted_vectors = self._run_sparse_map_row(
        gather_fn,
        [sparse_csr, vectors_csr],
    )

    expected_weighted_vectors = np.zeros(
        (res_indices.shape[0], activation_vectors.shape[1]),
        dtype=activation_vectors.dtype,
    )

    for i, start in enumerate(res_row_ptrs[:-1]):
      end = res_row_ptrs[i + 1]
      if start < end:
        reverse_indices = rev_idx[start:end]
        gains_2d = gains[start:end].reshape(-1, 1)
        activation_vectors_2d = activation_vectors[start:end]

        valid_mask = reverse_indices != -1
        safe_indices = np.where(valid_mask, reverse_indices, 0)

        gathered = activation_vectors_2d[safe_indices]
        weighted = gathered * gains_2d

        # Set padded entries to 0.0
        expected_weighted_vectors[start:end] = np.where(
            valid_mask[:, np.newaxis], weighted, 0.0
        )

    np.testing.assert_array_equal(res_row_ptrs, csr_row_ptrs)
    np.testing.assert_array_equal(res_indices, indices)
    np.testing.assert_allclose(
        res_weighted_vectors,
        expected_weighted_vectors,
        atol=1e-5,
    )

  def test_sparse_map_row_deterministic_wrapper_symbols(self):
    row_ptrs, indices, values = self._get_dummy_padded_csr(dtype=jnp.int32)
    scalar = jnp.array(5, dtype=jnp.int32)

    jitted_first = jax.jit(_two_sparse_map_rows)
    jitted_second = jax.jit(_two_sparse_map_rows)
    mlir_first = jitted_first.lower(row_ptrs, indices, values, scalar).as_text(
        "stablehlo"
    )
    mlir_second = jitted_second.lower(
        row_ptrs, indices, values, scalar
    ).as_text("stablehlo")
    self.assertEqual(mlir_first, mlir_second)
    self.assertIn("func.func private @sparse_map_row_wrapper(", mlir_first)
    self.assertIn("func.func private @sparse_map_row_wrapper_0(", mlir_first)
    self.assertIn("called_computations = [@sparse_map_row_wrapper]", mlir_first)
    self.assertIn(
        "called_computations = [@sparse_map_row_wrapper_0]", mlir_first
    )

    res_row_ptrs, res_indices, res_values = jitted_first(
        row_ptrs, indices, values, scalar
    )
    np.testing.assert_array_equal(res_row_ptrs, row_ptrs)
    np.testing.assert_array_equal(res_indices, indices)
    np.testing.assert_array_equal(res_values, (values + scalar) * scalar)

  def test_sparse_map_row_reused_jaxpr_avoids_symbol_collision(self):
    row_ptrs, indices, values = self._get_dummy_padded_csr(dtype=jnp.int32)
    closed_jaxpr = jax.make_jaxpr(
        lambda unused_row_idx, unused_nnz, cols, row_vals: (cols, row_vals + 1)
    )(
        jax.ShapeDtypeStruct((), jnp.int32),
        jax.ShapeDtypeStruct((), jnp.int32),
        jax.ShapeDtypeStruct(indices.shape, indices.dtype),
        jax.ShapeDtypeStruct(values.shape, values.dtype),
    )

    @jax.jit
    @xla_metadata.xla_metadata_call(
        compute_type="tpu_embedding", inlineable="false"
    )
    def run_reused_jaxpr(csr_row_ptrs, csr_indices, csr_values):
      step1_row_ptrs, step1_indices, step1_values = (
          primitives.sparse_map_row_p.bind(
              csr_row_ptrs,
              csr_indices,
              csr_values,
              jaxpr=closed_jaxpr,
              num_consts=0,
              csr_lengths=(3,),
              max_non_zeroes_per_row=None,
              output_format="csr",
              pad_value=_PAD_VALUE,
          )
      )
      return primitives.sparse_map_row_p.bind(
          step1_row_ptrs,
          step1_indices,
          step1_values,
          jaxpr=closed_jaxpr,
          num_consts=0,
          csr_lengths=(3,),
          max_non_zeroes_per_row=None,
          output_format="csr",
          pad_value=-1,
      )

    mlir_text = run_reused_jaxpr.lower(row_ptrs, indices, values).as_text(
        "stablehlo"
    )
    self.assertIn("func.func private @sparse_map_row_wrapper(", mlir_text)
    self.assertIn("func.func private @sparse_map_row_wrapper_0(", mlir_text)
    self.assertIn("called_computations = [@sparse_map_row_wrapper]", mlir_text)
    self.assertIn(
        "called_computations = [@sparse_map_row_wrapper_0]", mlir_text
    )


if __name__ == "__main__":
  absltest.main()
