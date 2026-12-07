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
"""Verifies SPAX quantization config validation, numerics, and STE gradients."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental.scheduling_groups import xla_metadata_call
import jax.numpy as jnp
from jax_tpu_embedding.spax.nn import quantization
import numpy as np


def _fixed_fake_quant_np(
    values: np.ndarray, min_value: float, max_value: float, num_buckets: int
) -> np.ndarray:
  """NumPy reference matching fixed-range simulated quantization in float32."""
  x = np.asarray(values, dtype=np.float32)
  lo = np.float32(min_value)
  hi = np.float32(max_value)
  steps = np.float32(num_buckets - 1)
  q_range = hi - lo
  clamped = np.clip(x, lo, hi)
  q = np.floor((clamped - lo) * (steps / q_range) + np.float32(0.5))
  return (q * (q_range / steps) + lo).astype(np.float32)


def _absmax_fake_quant_np(values: np.ndarray, num_buckets: int) -> np.ndarray:
  """NumPy reference matching sparsecore absmax simulated quantization."""
  x = np.asarray(values, dtype=np.float32)
  bound = np.float32(np.floor((num_buckets - 1) / 2))
  m = np.maximum(np.max(np.abs(x), axis=-1, keepdims=True), np.float32(1e-7))
  q = np.floor(x * (bound / m) + np.float32(0.5))
  return (q * (m * (np.float32(1.0) / bound))).astype(np.float32)


def _absmax_test_table(vocab_size: int, dim: int) -> np.ndarray:
  """Returns a `[vocab_size, dim]` absmax test table."""
  if dim < 7:
    raise ValueError(f"dim must be >= 7, got {dim}.")
  rows = np.arange(1, vocab_size + 1, dtype=np.float32)[:, None]
  cols = (np.arange(dim) % 7 + 1).astype(np.float32)[None, :]
  return rows * cols / np.float32(7.0)


class QuantizationTest(parameterized.TestCase):

  def test_fixed_config_spec_and_equality(self):
    cfg1 = quantization.FixedQuantizationConfig(
        min_value=0.0, max_value=1.0, num_buckets=256
    )
    cfg2 = quantization.FixedQuantizationConfig(min_value=0.0, max_value=1.0)
    cfg3 = quantization.FixedQuantizationConfig(
        min_value=0.0, max_value=1.0, num_buckets=16
    )
    absmax = quantization.AbsmaxQuantizationConfig(num_buckets=256)
    self.assertEqual(cfg1.min_value, 0.0)
    self.assertEqual(cfg1.max_value, 1.0)
    self.assertEqual(cfg1.num_buckets, 256)
    self.assertEqual(cfg1, cfg2)
    self.assertNotEqual(cfg1, cfg3)
    self.assertNotEqual(cfg1, absmax)
    self.assertTrue(cfg1.supports_scalar_embeddings)
    cfg1.validate_table(embedding_dim=1, table_name="scalar_table")
    self.assertEqual(jax.tree.leaves(cfg1), [cfg1])

  @parameterized.named_parameters(
      ("equal_bounds", 5.0, 5.0, 256, "min_value < max_value"),
      ("inverted_bounds", 2.0, -2.0, 256, "min_value < max_value"),
      ("num_buckets_too_small", 0.0, 1.0, 1, "num_buckets must be >= 2"),
      ("nan_min", float("nan"), 1.0, 256, "finite"),
      ("inf_max", 0.0, float("inf"), 256, "finite"),
  )
  def test_fixed_config_validation(
      self, min_value, max_value, num_buckets, error_regex
  ):
    with self.assertRaisesRegex(ValueError, error_regex):
      quantization.FixedQuantizationConfig(
          min_value=min_value, max_value=max_value, num_buckets=num_buckets
      )

  def test_absmax_config_spec_and_validation(self):
    cfg = quantization.AbsmaxQuantizationConfig(num_buckets=256)
    self.assertEqual(cfg.num_buckets, 256)
    self.assertEqual(cfg, quantization.AbsmaxQuantizationConfig())
    self.assertNotEqual(
        cfg,
        quantization.FixedQuantizationConfig(
            min_value=-1.0, max_value=1.0, num_buckets=256
        ),
    )
    self.assertFalse(cfg.supports_scalar_embeddings)
    self.assertEqual(jax.tree.leaves(cfg), [cfg])
    cfg.validate_table(embedding_dim=8, table_name="valid_table")

    for num_buckets in (1, 2):
      with self.subTest(num_buckets=num_buckets):
        with self.assertRaisesRegex(ValueError, "num_buckets must be >= 3"):
          quantization.AbsmaxQuantizationConfig(num_buckets=num_buckets)
    min_cfg = quantization.AbsmaxQuantizationConfig(num_buckets=3)
    self.assertEqual(min_cfg.num_buckets, 3)

    with self.assertRaisesRegex(
        ValueError,
        r"Dynamic quantization.*not supported for 1D scalar embeddings"
        r" \(table 'table_1d' has embedding_dim=1\)",
    ):
      cfg.validate_table(embedding_dim=1, table_name="table_1d")

  def test_fixed_simulate_exact_values(self):
    cfg_v1 = quantization.FixedQuantizationConfig(
        min_value=0.0, max_value=15.0, num_buckets=256
    )
    row_id_table = np.broadcast_to(
        np.arange(32, dtype=np.float32)[:, None], (32, 8)
    ).copy()
    actual_v1 = jax.jit(cfg_v1.simulate)(jnp.asarray(row_id_table))
    expected_v1 = np.clip(row_id_table, 0.0, 15.0)
    np.testing.assert_allclose(actual_v1, expected_v1, rtol=1e-6, atol=1e-6)
    self.assertFalse(np.allclose(actual_v1, row_id_table, atol=1e-3))

    cfg_4bit = quantization.FixedQuantizationConfig(
        min_value=-8.0 / 7.0, max_value=1.0, num_buckets=16
    )
    probe = np.array(
        [[
            -5.0,
            -8.0 / 7.0,
            -7.5 / 7.0,
            0.0,
            0.5 / 7.0,
            6.25 / 7.0,
            1.0,
            5.0,
        ]],
        dtype=np.float32,
    )
    expected_4bit = np.array(
        [[
            -8.0 / 7.0,
            -8.0 / 7.0,
            -1.0,
            0.0,
            1.0 / 7.0,
            6.0 / 7.0,
            1.0,
            1.0,
        ]],
        dtype=np.float32,
    )
    actual_4bit = jax.jit(cfg_4bit.simulate)(jnp.asarray(probe))
    np.testing.assert_allclose(actual_4bit, expected_4bit, rtol=1e-6, atol=1e-6)

    scalar_table = np.array([[-2.0], [0.0], [7.5], [20.0]], dtype=np.float32)
    actual_scalar = jax.jit(cfg_v1.simulate)(jnp.asarray(scalar_table))
    expected_scalar = np.array(
        [[0.0], [0.0], [128.0 / 17.0], [15.0]], dtype=np.float32
    )
    np.testing.assert_allclose(
        actual_scalar, expected_scalar, rtol=1e-6, atol=1e-6
    )

  @parameterized.named_parameters(
      ("v1_range_neg5_pos5_256", -5.0, 5.0, 256),
      ("int8_symmetric", -1.0, 1.0, 256),
      ("int4_exact_zero", -8.0 / 7.0, 1.0, 16),
      ("asymmetric_range", 0.0, 15.0, 256),
      ("two_buckets", -2.0, 2.0, 2),
  )
  def test_fixed_simulate_numerics(self, min_value, max_value, num_buckets):
    cfg = quantization.FixedQuantizationConfig(
        min_value=min_value, max_value=max_value, num_buckets=num_buckets
    )
    rng = np.random.default_rng(0)
    raw = rng.normal(
        loc=0.5 * (min_value + max_value),
        scale=max(1.0, 0.5 * (max_value - min_value)),
        size=(32, 16),
    ).astype(np.float32)
    actual = jax.jit(cfg.simulate)(jnp.asarray(raw))
    expected = _fixed_fake_quant_np(raw, min_value, max_value, num_buckets)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
    self.assertFalse(np.allclose(actual, raw, atol=1e-3))

  def test_absmax_simulate_exact_values(self):
    cfg = quantization.AbsmaxQuantizationConfig(num_buckets=256)
    raw = np.array(
        [
            [2.0, -1.0, 0.5, -0.25],
            [0.0, 0.0, 0.0, 0.0],
            [1e-9, -1e-9, 1e-9, 0.0],
        ],
        dtype=np.float32,
    )
    expected = np.array(
        [
            [2.0, -126.0 / 127.0, 64.0 / 127.0, -32.0 / 127.0],
            [0.0, 0.0, 0.0, 0.0],
            [1e-7 / 127.0, -1e-7 / 127.0, 1e-7 / 127.0, 0.0],
        ],
        dtype=np.float32,
    )
    actual = jax.jit(cfg.simulate)(jnp.asarray(raw))
    np.testing.assert_allclose(actual[:2], expected[:2], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(actual[2], expected[2], rtol=1e-5, atol=0.0)

    cfg_4bit = quantization.AbsmaxQuantizationConfig(num_buckets=16)
    actual_4bit = jax.jit(cfg_4bit.simulate)(jnp.asarray(raw[:2]))
    expected_4bit = np.array(
        [[2.0, -6.0 / 7.0, 4.0 / 7.0, -2.0 / 7.0], [0.0, 0.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    np.testing.assert_allclose(actual_4bit, expected_4bit, rtol=1e-5, atol=1e-5)

  @parameterized.parameters(8, 16, 32, 50, 64, 128)
  def test_absmax_simulate_feature_widths(self, feature_width):
    cfg = quantization.AbsmaxQuantizationConfig(num_buckets=256)
    table = _absmax_test_table(vocab_size=32, dim=feature_width)
    actual = jax.jit(cfg.simulate)(jnp.asarray(table))
    expected = _absmax_fake_quant_np(table, num_buckets=256)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
    self.assertFalse(np.allclose(actual, table, atol=1e-3))

  @parameterized.parameters(3, 64, 256)
  def test_absmax_simulate_num_buckets(self, num_buckets):
    cfg = quantization.AbsmaxQuantizationConfig(num_buckets=num_buckets)
    table = _absmax_test_table(vocab_size=32, dim=32)
    actual = jax.jit(cfg.simulate)(jnp.asarray(table))
    expected = _absmax_fake_quant_np(table, num_buckets=num_buckets)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
    self.assertFalse(np.allclose(actual, table, atol=1e-3))

  def test_absmax_simulate_rejects_invalid_shapes(self):
    cfg = quantization.AbsmaxQuantizationConfig(num_buckets=256)
    with self.assertRaisesRegex(ValueError, "requires 2D vectors"):
      cfg.simulate(jnp.ones((8,), dtype=jnp.float32))
    with self.assertRaisesRegex(ValueError, "1D scalar embeddings"):
      cfg.simulate(jnp.ones((8, 1), dtype=jnp.float32))

  @parameterized.named_parameters(
      (
          "fixed",
          quantization.FixedQuantizationConfig(
              min_value=-1.0, max_value=1.0, num_buckets=16
          ),
      ),
      ("absmax", quantization.AbsmaxQuantizationConfig(num_buckets=256)),
  )
  def test_simulate_straight_through_estimator_grad(self, cfg):
    weights = jnp.array(
        [[1.0, 2.0, -3.0, 0.5], [4.0, -1.5, 0.25, 2.0]], dtype=jnp.float32
    )
    vectors = jnp.array(
        [[-2.5, -0.3, 0.0, 1.8], [0.4, -0.7, 0.9, 0.1]], dtype=jnp.float32
    )

    def loss_fn(x):
      return jnp.sum(cfg.simulate(x) * weights)

    grad = jax.jit(jax.grad(loss_fn))(vectors)
    self.assertEqual(grad.dtype, jnp.float32)
    np.testing.assert_allclose(grad, weights, rtol=1e-6, atol=1e-6)

  @parameterized.named_parameters(
      (
          "fixed_bfloat16",
          quantization.FixedQuantizationConfig(
              min_value=-1.0, max_value=1.0, num_buckets=16
          ),
          jnp.bfloat16,
          "Quantization is not supported for bfloat16",
      ),
      (
          "absmax_bfloat16",
          quantization.AbsmaxQuantizationConfig(num_buckets=256),
          jnp.bfloat16,
          "Quantization is not supported for bfloat16",
      ),
      (
          "fixed_float16",
          quantization.FixedQuantizationConfig(
              min_value=-1.0, max_value=1.0, num_buckets=16
          ),
          jnp.float16,
          "only supported for float32",
      ),
      (
          "absmax_float16",
          quantization.AbsmaxQuantizationConfig(num_buckets=256),
          jnp.float16,
          "only supported for float32",
      ),
  )
  def test_simulate_rejects_non_float32_dtype(self, cfg, dtype, error_regex):
    vectors = jnp.ones((4, 8), dtype=dtype)
    with self.assertRaisesRegex(ValueError, error_regex):
      cfg.simulate(vectors)

    def loss_fn(x):
      return jnp.sum(cfg.simulate(x))

    with self.assertRaisesRegex(ValueError, error_regex):
      jax.grad(loss_fn)(vectors)

  @parameterized.named_parameters(
      (
          "fixed",
          quantization.FixedQuantizationConfig(
              min_value=-1.0, max_value=1.0, num_buckets=256
          ),
          ("clamp(", "floor("),
      ),
      (
          "absmax",
          quantization.AbsmaxQuantizationConfig(num_buckets=256),
          ("reduce(", "broadcast(", "dimensions={0}", "floor("),
      ),
  )
  def test_simulate_hlo_inside_tpu_embedding_has_no_reshape(
      self, cfg, expected_ops
  ):
    @jax.jit
    def quantized_fn(vectors):
      return xla_metadata_call(
          cfg.simulate,
          compute_type="tpu_embedding",
          inlineable="false",
      )(vectors)

    hlo_text = quantized_fn.lower(
        jax.ShapeDtypeStruct((16, 8), jnp.float32)
    ).as_text("hlo")
    self.assertIn("xla_metadata_call", hlo_text)
    for op in expected_ops:
      self.assertIn(op, hlo_text)
    self.assertNotIn("reshape(", hlo_text)


if __name__ == "__main__":
  absltest.main()
