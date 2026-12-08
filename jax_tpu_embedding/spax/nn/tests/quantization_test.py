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
"""Verifies SPAX simulated quantization numerics, STE gradients, and HLO."""

import functools
from typing import NoReturn, override

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental.scheduling_groups import xla_metadata_call
import jax.numpy as jnp
from jax_tpu_embedding.sparsecore.lib.nn import quantization_spec
from jax_tpu_embedding.spax.nn import quantization
import numpy as np


def _fixed_fake_quant_np(
    values: np.ndarray, min_value: float, max_value: float, num_buckets: int
) -> np.ndarray:
  """NumPy reference matching fixed-range simulated quantization in float32."""
  x = np.asarray(values, dtype=np.float32)
  lo, hi = np.float32(min_value), np.float32(max_value)
  steps = np.float32(num_buckets - 1)
  q_range = hi - lo
  q = np.floor((np.clip(x, lo, hi) - lo) * (steps / q_range) + np.float32(0.5))
  return (q * (q_range / steps) + lo).astype(np.float32)


def _absmax_fake_quant_np(values: np.ndarray, num_buckets: int) -> np.ndarray:
  """NumPy reference matching absmax simulated quantization in float32."""
  x = np.asarray(values, dtype=np.float32)
  bound = np.float32(np.floor((num_buckets - 1) / 2))
  m = np.maximum(np.max(np.abs(x), axis=-1, keepdims=True), np.float32(1e-7))
  q = np.floor(x * (bound / m) + np.float32(0.5))
  return (q * (m * (np.float32(1.0) / bound))).astype(np.float32)


class _UnsupportedConfig(quantization_spec.QuantizationConfig):

  @override
  def validate_table(
      self, embedding_dim: int, table_name: str | None = None
  ) -> None:
    del embedding_dim, table_name

  @override
  def to_backend_config(self) -> NoReturn:
    raise NotImplementedError


class QuantizationTest(parameterized.TestCase):

  def test_fixed_simulate_exact_values(self):
    cfg_4bit = quantization_spec.FixedQuantizationConfig(
        min_value=-8.0 / 7.0, max_value=1.0, num_buckets=16
    )
    probe = np.array(
        [[-5.0, -8.0 / 7.0, -7.5 / 7.0, 0.0, 0.5 / 7.0, 6.25 / 7.0, 1.0, 5.0]],
        dtype=np.float32,
    )
    expected = np.array(
        [[-8.0 / 7.0, -8.0 / 7.0, -1.0, 0.0, 1.0 / 7.0, 6.0 / 7.0, 1.0, 1.0]],
        dtype=np.float32,
    )
    actual = jax.jit(functools.partial(quantization.simulate, cfg_4bit))(
        jnp.asarray(probe)
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)

    cfg_scalar = quantization_spec.FixedQuantizationConfig(
        min_value=0.0, max_value=15.0, num_buckets=256
    )
    scalar = np.array([[-2.0], [0.0], [7.5], [20.0]], dtype=np.float32)
    actual_scalar = jax.jit(
        functools.partial(quantization.simulate, cfg_scalar)
    )(jnp.asarray(scalar))
    expected_scalar = np.array(
        [[0.0], [0.0], [128.0 / 17.0], [15.0]], dtype=np.float32
    )
    np.testing.assert_allclose(
        actual_scalar, expected_scalar, rtol=1e-6, atol=1e-6
    )

  @parameterized.named_parameters(
      ("v1_range", -5.0, 5.0, 256),
      ("int8_symmetric", -1.0, 1.0, 256),
      ("int4_exact_zero", -8.0 / 7.0, 1.0, 16),
      ("asymmetric", 0.0, 15.0, 256),
      ("two_buckets", -2.0, 2.0, 2),
  )
  def test_fixed_simulate_numerics(self, min_value, max_value, num_buckets):
    cfg = quantization_spec.FixedQuantizationConfig(
        min_value=min_value, max_value=max_value, num_buckets=num_buckets
    )
    raw = (
        np.random.default_rng(0)
        .normal(
            loc=0.5 * (min_value + max_value),
            scale=max(1.0, 0.5 * (max_value - min_value)),
            size=(32, 16),
        )
        .astype(np.float32)
    )
    actual = jax.jit(functools.partial(quantization.simulate, cfg))(
        jnp.asarray(raw)
    )
    expected = _fixed_fake_quant_np(raw, min_value, max_value, num_buckets)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
    self.assertFalse(np.allclose(actual, raw, atol=1e-3))

  def test_absmax_simulate_exact_values(self):
    raw = np.array(
        [
            [2.0, -1.0, 0.5, -0.25],
            [0.0, 0.0, 0.0, 0.0],
            [1e-9, -1e-9, 1e-9, 0.0],
        ],
        dtype=np.float32,
    )
    cfg_256 = quantization_spec.AbsmaxQuantizationConfig(num_buckets=256)
    actual = jax.jit(functools.partial(quantization.simulate, cfg_256))(
        jnp.asarray(raw)
    )
    expected = np.array(
        [
            [2.0, -126.0 / 127.0, 64.0 / 127.0, -32.0 / 127.0],
            [0.0, 0.0, 0.0, 0.0],
            [1e-7 / 127.0, -1e-7 / 127.0, 1e-7 / 127.0, 0.0],
        ],
        dtype=np.float32,
    )
    np.testing.assert_allclose(actual[:2], expected[:2], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(actual[2], expected[2], rtol=1e-5, atol=0.0)

    cfg_16 = quantization_spec.AbsmaxQuantizationConfig(num_buckets=16)
    actual_16 = jax.jit(functools.partial(quantization.simulate, cfg_16))(
        jnp.asarray(raw[:2])
    )
    expected_16 = np.array(
        [[2.0, -6.0 / 7.0, 4.0 / 7.0, -2.0 / 7.0], [0.0, 0.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    np.testing.assert_allclose(actual_16, expected_16, rtol=1e-5, atol=1e-5)

  @parameterized.parameters(
      (8, 256), (16, 256), (32, 3), (32, 64), (50, 256), (64, 256), (128, 256)
  )
  def test_absmax_simulate_widths_and_buckets(self, width, num_buckets):
    rows = np.arange(1, 33, dtype=np.float32)[:, None]
    table = rows * (np.arange(width) % 7 + 1).astype(np.float32) / np.float32(7)
    cfg = quantization_spec.AbsmaxQuantizationConfig(num_buckets=num_buckets)
    actual = jax.jit(functools.partial(quantization.simulate, cfg))(
        jnp.asarray(table)
    )
    expected = _absmax_fake_quant_np(table, num_buckets)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
    self.assertFalse(np.allclose(actual, table, atol=1e-3))

  @parameterized.named_parameters(
      (
          "fixed",
          quantization_spec.FixedQuantizationConfig(
              min_value=-1.0, max_value=1.0, num_buckets=16
          ),
      ),
      ("absmax", quantization_spec.AbsmaxQuantizationConfig(num_buckets=256)),
  )
  def test_simulate_straight_through_estimator_grad(self, cfg):
    weights = jnp.array(
        [[1.0, 2.0, -3.0, 0.5], [4.0, -1.5, 0.25, 2.0]], dtype=jnp.float32
    )
    vectors = jnp.array(
        [[-2.5, -0.3, 0.0, 1.8], [0.4, -0.7, 0.9, 0.1]], dtype=jnp.float32
    )

    def loss_fn(x):
      return jnp.sum(quantization.simulate(cfg, x) * weights)

    grad = jax.jit(jax.grad(loss_fn))(vectors)
    self.assertEqual(grad.dtype, jnp.float32)
    np.testing.assert_allclose(grad, weights, rtol=1e-6, atol=1e-6)

    primal_out, tangent_out = jax.jit(
        lambda x, t: jax.jvp(
            functools.partial(quantization.simulate, cfg), (x,), (t,)
        )
    )(vectors, weights)
    np.testing.assert_allclose(
        primal_out, quantization.simulate(cfg, vectors), rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(tangent_out, weights, rtol=1e-6, atol=1e-6)

  @parameterized.named_parameters(
      (
          "nan_min",
          quantization_spec.FixedQuantizationConfig(
              min_value=float("nan"), max_value=1.0
          ),
          (4, 8),
          jnp.float32,
          "finite",
      ),
      (
          "inf_max",
          quantization_spec.FixedQuantizationConfig(
              min_value=0.0, max_value=float("inf")
          ),
          (4, 8),
          jnp.float32,
          "finite",
      ),
      (
          "fixed_bfloat16",
          quantization_spec.FixedQuantizationConfig(
              min_value=-1.0, max_value=1.0
          ),
          (4, 8),
          jnp.bfloat16,
          "only supported for float32.*bfloat16",
      ),
      (
          "absmax_float16",
          quantization_spec.AbsmaxQuantizationConfig(),
          (4, 8),
          jnp.float16,
          "only supported for float32.*float16",
      ),
      (
          "fixed_1d_input",
          quantization_spec.FixedQuantizationConfig(
              min_value=-1.0, max_value=1.0
          ),
          (8,),
          jnp.float32,
          "requires 2D vectors",
      ),
      (
          "absmax_1d_input",
          quantization_spec.AbsmaxQuantizationConfig(),
          (8,),
          jnp.float32,
          "requires 2D vectors",
      ),
      (
          "absmax_scalar_width",
          quantization_spec.AbsmaxQuantizationConfig(),
          (8, 1),
          jnp.float32,
          "1D scalar embeddings",
      ),
      (
          "unsupported_config",
          _UnsupportedConfig(),
          (4, 8),
          jnp.float32,
          "Unsupported quantization config",
      ),
  )
  def test_simulate_validation_errors(self, cfg, shape, dtype, error_regex):
    vectors = jnp.ones(shape, dtype=dtype)
    with self.assertRaisesRegex(ValueError, error_regex):
      quantization.simulate(cfg, vectors)
    with self.assertRaisesRegex(ValueError, error_regex):
      jax.grad(lambda x: jnp.sum(quantization.simulate(cfg, x)))(vectors)

  @parameterized.named_parameters(
      (
          "fixed",
          quantization_spec.FixedQuantizationConfig(
              min_value=-1.0, max_value=1.0
          ),
          ("clamp(", "floor("),
      ),
      (
          "absmax",
          quantization_spec.AbsmaxQuantizationConfig(),
          ("reduce(", "broadcast(", "dimensions={0}", "floor("),
      ),
  )
  def test_simulate_hlo_inside_tpu_embedding_has_no_reshape(
      self, cfg, expected_ops
  ):
    @jax.jit
    def quantized_fn(vectors):
      return xla_metadata_call(
          functools.partial(quantization.simulate, cfg),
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
