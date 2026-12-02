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
"""Verifies numerical parity and SparseCore kernel offload for sc_pallas_lookup."""

import functools
import math
from typing import override

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental import layout
import jax.numpy as jnp
from jax_tpu_embedding.spax import kernels
from jax_tpu_embedding.spax import testing
import numpy as np


def _numpy_lookup(
    table: np.ndarray,
    indices: np.ndarray,
    row_splits: np.ndarray | None = None,
    combiner: str = "sum",
    *,
    gains: np.ndarray | None = None,
    pad_value: int | None = None,
    oob_policy: str = "unchecked",
) -> np.ndarray:
  vocab_size = table.shape[0]
  valid = np.ones(indices.shape, dtype=bool)
  if pad_value is not None:
    valid &= indices != pad_value
  if oob_policy == "zero":
    valid &= (indices >= 0) & (indices < vocab_size)
  safe_indices = (
      np.clip(indices, 0, vocab_size - 1)
      if oob_policy == "clamp"
      else np.where(valid, indices, 0)
  )
  if row_splits is None:
    vectors = table[safe_indices]
    if gains is not None:
      vectors = (
          vectors.astype(np.float32) * gains.astype(np.float32)[:, None]
      ).astype(table.dtype)
    return np.where(valid[:, None], vectors, np.zeros((), dtype=table.dtype))
  vectors = table[safe_indices].astype(np.float32)
  if gains is not None:
    vectors = vectors * gains.astype(np.float32)[:, None]
  vectors = np.where(valid[:, None], vectors, np.float32(0.0))
  num_rows = row_splits.shape[0] - 1
  output = np.zeros((num_rows, table.shape[1]), dtype=np.float32)
  for batch_idx in range(num_rows):
    start = int(row_splits[batch_idx])
    end = int(row_splits[batch_idx + 1])
    if end > start:
      count = float(np.count_nonzero(valid[start:end]))
      if count == 0.0:
        continue
      if combiner == "mean":
        scale = count
      elif combiner == "sqrtn":
        scale = math.sqrt(count)
      else:
        scale = 1.0
      output[batch_idx] = vectors[start:end].sum(axis=0) / scale
  return output


class ScPallasLookupTest(parameterized.TestCase):

  @override
  def setUp(self) -> None:
    super().setUp()
    if not testing.test_util.has_sparsecore():
      self.skipTest("Does not have a SparseCore present.")

  def _put_table(self, arr: np.ndarray, use_tc_tiling: bool) -> jax.Array:
    sharding = jax.sharding.SingleDeviceSharding(jax.devices()[0])
    if use_tc_tiling:
      return jax.device_put(arr, sharding)
    tile = 16 if np.dtype(arr.dtype) == np.dtype(jnp.bfloat16) else 8
    sc_format = layout.Format(
        layout.Layout((0, 1), tiling=((tile,),)), sharding
    )
    return jax.device_put(arr, sc_format)

  def _put_1d(self, arr: np.ndarray) -> jax.Array:
    return jax.device_put(
        arr, jax.sharding.SingleDeviceSharding(jax.devices()[0])
    )

  @parameterized.product(
      combiner=("sum", "mean", "sqrtn"),
      use_tc_tiling=(False, True),
      batch_size=(1, 13),
  )
  def test_single_table_ragged_and_univalent(
      self, combiner: str, use_tc_tiling: bool, batch_size: int
  ) -> None:
    rng = np.random.default_rng(17 + batch_size)
    table_np = rng.uniform(-1.0, 1.0, size=(64, 128)).astype(np.float32)
    lengths = [
        0 if row_idx % 4 == 1 else (row_idx % 5) + 1
        for row_idx in range(batch_size)
    ]
    splits_np = np.concatenate([[0], np.cumsum(lengths, dtype=np.int32)])
    ids_np = np.concatenate([
        rng.integers(0, 64, size=(int(splits_np[-1]),), dtype=np.int32),
        np.array([63, 0, 7, 19], dtype=np.int32),
    ])
    uni_np = rng.integers(0, 64, size=(batch_size,), dtype=np.int32)

    table = self._put_table(table_np, use_tc_tiling)
    ragged_fn = jax.jit(
        functools.partial(
            kernels.sc_pallas_lookup,
            combiners=(combiner,),
            use_tc_tiling_on_sc=use_tc_tiling,
        )
    )
    (out_ragged,) = ragged_fn(
        (table,), (self._put_1d(ids_np),), (self._put_1d(splits_np),)
    )
    np.testing.assert_allclose(
        np.asarray(out_ragged),
        _numpy_lookup(table_np, ids_np, splits_np, combiner),
        rtol=1e-5,
        atol=1e-5,
    )
    (out_univalent,) = jax.jit(
        functools.partial(
            kernels.sc_pallas_lookup, use_tc_tiling_on_sc=use_tc_tiling
        )
    )((table,), (self._put_1d(uni_np),))
    np.testing.assert_allclose(
        np.asarray(out_univalent), table_np[uni_np], rtol=1e-5
    )

  @parameterized.parameters(False, True)
  def test_multi_table_fused_sparsecore_offload(self, use_tc: bool) -> None:
    rng = np.random.default_rng(99)
    table0 = rng.uniform(-1.0, 1.0, size=(256, 256)).astype(np.float32)
    table1 = rng.uniform(-1.0, 1.0, size=(128, 256)).astype(np.float32)
    table2 = rng.uniform(-1.0, 1.0, size=(64, 128)).astype(np.float32)
    ids0 = rng.integers(0, 256, size=(5,), dtype=np.int32)
    splits1 = np.array(
        [0, 3, 3, 5, 8, 8, 9, 12, 14, 14, 15, 19, 20, 22], np.int32
    )
    ids1 = np.concatenate([
        rng.integers(0, 128, size=(22,), dtype=np.int32),
        np.array([127, 127], np.int32),
    ])
    ids2 = rng.integers(0, 64, size=(13,), dtype=np.int32)

    tables = tuple(
        self._put_table(arr, use_tc) for arr in (table0, table1, table2)
    )
    indices = tuple(self._put_1d(arr) for arr in (ids0, ids1, ids2))
    splits = (None, self._put_1d(splits1), None)
    fused_fn = jax.jit(
        functools.partial(
            kernels.sc_pallas_lookup,
            combiners=("sum", "mean", "sum"),
            use_tc_tiling_on_sc=use_tc,
        )
    )
    act0, act1, act2 = fused_fn(tables, indices, splits)
    np.testing.assert_allclose(np.asarray(act0), table0[ids0], rtol=1e-5)
    np.testing.assert_allclose(
        np.asarray(act1),
        _numpy_lookup(table1, ids1, splits1, "mean"),
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(np.asarray(act2), table2[ids2], rtol=1e-5)

    compiled_hlo = fused_fn.lower(tables, indices, splits).compile().as_text()
    self.assertIsNotNone(compiled_hlo)
    if compiled_hlo is None:
      self.fail("Compiled executable has no HLO text.")
    self.assertLen(testing.test_util.entry_sparsecore_offloads(compiled_hlo), 1)
    self.assertEqual(
        compiled_hlo.count('custom_call_target="tpu_custom_call"'), 1
    )
    self.assertNotRegex(
        compiled_hlo,
        r"f32\[(256,256|128,256|64,128)\][^\n]*=\s*f32\[[^\]]+\]\s*copy\(",
    )

  def test_empty_indices_returns_zeros(self) -> None:
    f32_table = self._put_table(np.ones((16, 128), dtype=np.float32), False)
    bf16_table = self._put_table(np.ones((16, 128), dtype=jnp.bfloat16), False)
    out_f32_csr, out_bf16_uni, out_bf16_csr = jax.jit(kernels.sc_pallas_lookup)(
        (f32_table, bf16_table, bf16_table),
        (
            self._put_1d(np.zeros((0,), np.int32)),
            self._put_1d(np.zeros((0,), np.int32)),
            self._put_1d(np.zeros((0,), np.int32)),
        ),
        (
            self._put_1d(np.zeros((5,), np.int32)),
            None,
            self._put_1d(np.zeros((3,), np.int32)),
        ),
    )
    self.assertEqual(out_f32_csr.dtype, jnp.float32)
    self.assertEqual(out_bf16_uni.dtype, jnp.bfloat16)
    self.assertEqual(out_bf16_csr.dtype, jnp.float32)
    np.testing.assert_array_equal(
        np.asarray(out_f32_csr), np.zeros((4, 128), np.float32)
    )
    self.assertEqual(out_bf16_uni.shape, (0, 128))
    np.testing.assert_array_equal(
        np.asarray(out_bf16_csr), np.zeros((2, 128), np.float32)
    )

  @parameterized.product(
      combiner=("sum", "mean", "sqrtn"),
      use_tc_tiling=(False, True),
  )
  def test_bfloat16_univalent_csr_and_mixed_dtypes(
      self, combiner: str, use_tc_tiling: bool
  ) -> None:
    rng = np.random.default_rng(109)
    # Odd vocab size exercises arbitrary vocab under SC tiling while TC bitcast
    # requires even vocab_size.
    vocab_uni = 16 if use_tc_tiling else 15
    bf16_dtype = np.dtype(jnp.bfloat16)
    table0_np = rng.uniform(-1.0, 1.0, size=(32, 128)).astype(bf16_dtype)
    table1_np = rng.uniform(-1.0, 1.0, size=(vocab_uni, 128)).astype(bf16_dtype)
    table2_np = rng.uniform(-1.0, 1.0, size=(12, 128)).astype(bf16_dtype)
    table3_np = rng.uniform(-1.0, 1.0, size=(10, 128)).astype(np.float32)
    table4_np = rng.uniform(-1.0, 1.0, size=(8, 128)).astype(bf16_dtype)

    pad = -99
    splits0_np = np.array([0, 9, 9, 11, 14], dtype=np.int32)
    ids0_np = np.array(
        [0, pad, 7, 31, -2, 35, 3, 5, 19, 2, pad, 10, 11, pad, 4, 5],
        dtype=np.int32,
    )
    gains0_np = rng.uniform(0.25, 1.5, size=ids0_np.shape).astype(np.float32)

    # Univalent with gains, pad_value, and clamp (odd + even indices across
    # chunk boundaries).
    ids1_np = np.array(
        [-5, 0, pad, 1, 99, 2, 3, pad, 7, 4, 8, 5], dtype=np.int32
    )
    gains1_np = rng.uniform(0.25, 1.5, size=ids1_np.shape).astype(np.float32)

    # Pure univalent without gains or mask (tests raw bit-exact unpack/pack).
    ids2_np = np.array([11, 0, 6, 1, 10, 3, 2, 9, 5], dtype=np.int32)
    # Mixed float32 CSR table fused in the same call.
    splits3_np = np.array([0, 2, 3, 5], dtype=np.int32)
    ids3_np = np.array([0, 9, 4, 1, 7], dtype=np.int32)
    # Single-block univalent bf16 (<= 8 rows -> padded_count=8).
    ids4_np = np.array([7, 0, 5, 2], dtype=np.int32)

    act0, act1, act2, act3, act4 = jax.jit(
        functools.partial(
            kernels.sc_pallas_lookup,
            combiners=(combiner, "sum", "sum", combiner, "sum"),
            pad_values=(pad, pad, None, None, None),
            oob_policies=(
                "zero",
                "clamp",
                "unchecked",
                "unchecked",
                "unchecked",
            ),
            use_tc_tiling_on_sc=use_tc_tiling,
        )
    )(
        (
            self._put_table(table0_np, use_tc_tiling),
            self._put_table(table1_np, use_tc_tiling),
            self._put_table(table2_np, use_tc_tiling),
            self._put_table(table3_np, use_tc_tiling),
            self._put_table(table4_np, use_tc_tiling),
        ),
        (
            self._put_1d(ids0_np),
            self._put_1d(ids1_np),
            self._put_1d(ids2_np),
            self._put_1d(ids3_np),
            self._put_1d(ids4_np),
        ),
        (
            self._put_1d(splits0_np),
            None,
            None,
            self._put_1d(splits3_np),
            None,
        ),
        gains=(
            self._put_1d(gains0_np),
            self._put_1d(gains1_np),
            None,
            None,
            None,
        ),
    )

    self.assertEqual(act0.dtype, jnp.float32)
    self.assertEqual(act1.dtype, jnp.bfloat16)
    self.assertEqual(act2.dtype, jnp.bfloat16)
    self.assertEqual(act3.dtype, jnp.float32)
    self.assertEqual(act4.dtype, jnp.bfloat16)

    exp0 = _numpy_lookup(
        table0_np,
        ids0_np,
        splits0_np,
        combiner,
        gains=gains0_np,
        pad_value=pad,
        oob_policy="zero",
    )
    exp1 = _numpy_lookup(
        table1_np,
        ids1_np,
        None,
        gains=gains1_np,
        pad_value=pad,
        oob_policy="clamp",
    )
    exp2 = _numpy_lookup(table2_np, ids2_np, None)
    exp3 = _numpy_lookup(table3_np, ids3_np, splits3_np, combiner)
    exp4 = _numpy_lookup(table4_np, ids4_np, None)

    np.testing.assert_allclose(np.asarray(act0), exp0, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(
        np.asarray(act1, dtype=np.float32),
        exp1.astype(np.float32),
        rtol=2e-2,
        atol=2e-2,
    )
    np.testing.assert_array_equal(np.asarray(act1)[ids1_np == pad], 0)
    np.testing.assert_array_equal(
        np.asarray(act2).view(np.uint16), exp2.view(np.uint16)
    )
    np.testing.assert_allclose(np.asarray(act3), exp3, rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(
        np.asarray(act4).view(np.uint16), exp4.view(np.uint16)
    )

  def test_bfloat16_invalid_shape_raises(self) -> None:
    bf16_sc_unaligned = self._put_table(
        np.ones((8, 8), dtype=jnp.bfloat16), True
    )
    ids = self._put_1d(np.array([0, 1], dtype=np.int32))
    with self.assertRaisesRegex(ValueError, "divisible by 16"):
      kernels.sc_pallas_lookup(
          (bf16_sc_unaligned,), (ids,), use_tc_tiling_on_sc=False
      )
    odd_vocab_tc = self._put_table(np.ones((15, 128), dtype=jnp.bfloat16), True)
    with self.assertRaisesRegex(ValueError, "divisible by 2"):
      kernels.sc_pallas_lookup(
          (odd_vocab_tc,), (ids,), use_tc_tiling_on_sc=True
      )

  @parameterized.product(
      combiner=("sum", "mean", "sqrtn"),
      use_tc_tiling=(False, True),
  )
  def test_gains_pad_value_and_oob_policies(
      self, combiner: str, use_tc_tiling: bool
  ) -> None:
    rng = np.random.default_rng(73)
    table0_np = rng.uniform(-1.0, 1.0, size=(32, 128)).astype(np.float32)
    table1_np = rng.uniform(-1.0, 1.0, size=(16, 128)).astype(np.float32)
    pad = 2**31 - 1
    # Include >8 entries in sample 0 (crossing a chunk boundary) plus an
    # all-masked sample, negative OOB, >=vocab OOB, and pad sentinels.
    splits0_np = np.array([0, 10, 12, 12, 15], dtype=np.int32)
    ids0_np = np.array(
        [1, pad, 5, -3, 40, 2, 7, pad, 9, 11, -1, 99, 0, pad, 8, pad, pad],
        dtype=np.int32,
    )
    gains0_np = rng.uniform(0.2, 2.0, size=ids0_np.shape).astype(np.float32)

    # Univalent lookup with pad_value=-1 and oob_policy="clamp": -1 must stay
    # masked while -5 clamps to 0 and 50 clamps to 15.
    ids1_np = np.array([0, -1, -5, 50, 3, -1, 15, 2, 7], dtype=np.int32)
    gains1_np = rng.uniform(0.2, 2.0, size=ids1_np.shape).astype(np.float32)

    table0 = self._put_table(table0_np, use_tc_tiling)
    table1 = self._put_table(table1_np, use_tc_tiling)
    act0, act1 = jax.jit(
        functools.partial(
            kernels.sc_pallas_lookup,
            combiners=(combiner, "sum"),
            pad_values=(pad, -1),
            oob_policies=("zero", "clamp"),
            use_tc_tiling_on_sc=use_tc_tiling,
        )
    )(
        (table0, table1),
        (self._put_1d(ids0_np), self._put_1d(ids1_np)),
        (self._put_1d(splits0_np), None),
        gains=(self._put_1d(gains0_np), self._put_1d(gains1_np)),
    )
    expected0 = _numpy_lookup(
        table0_np,
        ids0_np,
        splits0_np,
        combiner,
        gains=gains0_np,
        pad_value=pad,
        oob_policy="zero",
    )
    expected1 = _numpy_lookup(
        table1_np,
        ids1_np,
        None,
        gains=gains1_np,
        pad_value=-1,
        oob_policy="clamp",
    )
    np.testing.assert_allclose(
        np.asarray(act0), expected0, rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        np.asarray(act1), expected1, rtol=1e-5, atol=1e-5
    )


if __name__ == "__main__":
  absltest.main()
