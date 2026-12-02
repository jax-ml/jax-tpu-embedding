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
"""Verifies the SPAX serving benchmark harness on CPU across per-table and fused modes."""

from absl.testing import absltest
from absl.testing import parameterized
from jax_tpu_embedding.spax.benchmarks import serving_bench
from jax_tpu_embedding.spax.testing import serving_fixtures


class ServingBenchTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(testcase_name="per_table", fused=False, expected_rows=4),
      dict(testcase_name="fused_multi_table", fused=True, expected_rows=1),
  )
  def test_run_benchmark_and_format_markdown(self, fused, expected_rows):
    configs = serving_fixtures.synthetic_serving_tables(
        num_tables=4, num_univalent=2, vocab_cap=1024, seed=1
    )
    rows = serving_bench.run_benchmark(
        configs, steps=1, warmup=1, fused=fused, pad=True, check=True
    )
    self.assertLen(rows, expected_rows)
    for row in rows:
      self.assertGreaterEqual(row.us_per_step, 0.0)
      self.assertLess(row.max_err, 1e-4)

    table_md = serving_bench.format_markdown(rows)
    self.assertIn("| name | vocab | dim |", table_md)
    self.assertIn(f"Total: {expected_rows} lookups", table_md)

  def test_run_benchmark_rejects_empty_configs(self):
    with self.assertRaisesRegex(ValueError, "configs must be non-empty"):
      serving_bench.run_benchmark(())


if __name__ == "__main__":
  absltest.main()
