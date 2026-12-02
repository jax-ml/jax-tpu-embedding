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
"""Checks that SparseCore frontend attributes reach the compiled backend_config.

`sc_gather` / `sc_scatter` `pad_value` is emitted as the `_xla_sc_filter_index`
frontend attribute, and `_xla_sc_key_bitwidth` can be attached to a sort. Shardy
drops `backend_config` during its StableHLO round trip, so the TPU compiler
must rematerialize `gather_config` / `scatter_config.filter_index` and
`sort_config.key_bitwidth` from those attributes. These tests compile real
SparseCore regions and inspect the optimized HLO.
"""

from collections.abc import Callable
import functools
import re
from typing import override

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental import layout
from jax.experimental import scheduling_groups
from jax.experimental import xla_metadata
import jax.numpy as jnp
from jax_tpu_embedding.spax import primitives
from jax_tpu_embedding.spax import testing
import numpy as np

jtu = testing.test_util

_INT32_MAX = int(np.iinfo(np.int32).max)
_PAD_VALUES = (
    dict(testcase_name="pad_minus_one", pad=-1),
    dict(testcase_name="pad_int32_max", pad=_INT32_MAX),
)
_EMBEDDING_DIM = 128


def _has_sparsecore() -> bool:
  return jax.devices()[0].device_kind == "TPU v5" or jtu.is_device_tpu_at_least(
      6
  )


def _op_lines(hlo_text: str, opcode: str) -> list[str]:
  return [
      line for line in hlo_text.split("\n") if re.search(rf" {opcode}\(", line)
  ]


def _sc_sharding(mesh: jax.sharding.Mesh) -> layout.Format:
  # SparseCore tiling (T(8)) is required for the embedding paths.
  return layout.Format(
      layout.Layout(major_to_minor=(0, 1), tiling=((8,),)),
      jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()),
  )


def _compile_in_sc_region(
    fn: Callable[..., jax.Array], *args: jax.Array
) -> tuple[Callable[..., jax.Array], list[jax.Array], str]:
  """Compiles `fn` as a SparseCore region under a replicated `shard_map`.

  Args:
    fn: The function to run inside the SparseCore region.
    *args: Example arguments; rank-2 arrays are placed with SparseCore tiling.

  Returns:
    The jitted function, the placed arguments, and the optimized HLO text.
  """
  mesh = jax.sharding.Mesh(jax.devices(), axis_names=("i",))
  sc_fn = scheduling_groups.xla_metadata_call(
      compute_type="tpu_embedding", inlineable="false"
  )(fn)
  spec = jax.sharding.PartitionSpec()

  @jax.jit
  def run(*run_args):
    return jax.shard_map(
        sc_fn, mesh=mesh, in_specs=(spec,) * len(run_args), out_specs=spec
    )(*run_args)

  sharding = _sc_sharding(mesh)
  placed = [jax.device_put(x, sharding) if x.ndim == 2 else x for x in args]
  hlo = run.lower(*placed).compile().as_text()
  if hlo is None:
    raise ValueError("The compiled executable has no HLO text.")
  return run, placed, hlo


def _gather_then_scatter(
    table: jax.Array,
    gather_ids: jax.Array,
    buf: jax.Array,
    scatter_ids: jax.Array,
    *,
    pad_value: int | None = None,
) -> jax.Array:
  rows = primitives.sc_gather(table, gather_ids, pad_value=pad_value)
  return primitives.sc_scatter(
      buf, scatter_ids, rows, mode="add", pad_value=pad_value
  )


def _sorted_scatter(
    buf: jax.Array, ids: jax.Array, updates: jax.Array, *, pad_value: int
) -> jax.Array:
  return primitives.sc_scatter(
      buf,
      ids,
      updates,
      mode="add",
      indices_are_sorted=True,
      pad_value=pad_value,
  )


def _sort_with_key_bitwidth(keys: jax.Array) -> jax.Array:
  with xla_metadata.set_xla_metadata(_xla_sc_key_bitwidth="8"):
    return jax.lax.sort(keys)


class ScFrontendAttrBackendConfigTest(parameterized.TestCase):

  @override
  def setUp(self):
    super().setUp()
    if not _has_sparsecore():
      self.skipTest("Does not have a SparseCore present.")

  @parameterized.named_parameters(*_PAD_VALUES)
  def test_gather_scatter_pad_value_sets_filter_index(self, pad):
    table = jnp.ones((64, _EMBEDDING_DIM), dtype=jnp.float32)
    buf = jnp.zeros((16, _EMBEDDING_DIM), dtype=jnp.float32)
    gather_ids = jnp.arange(32, dtype=jnp.int32)
    scatter_ids = jnp.arange(32, dtype=jnp.int32) % 16

    _, _, hlo = _compile_in_sc_region(
        functools.partial(_gather_then_scatter, pad_value=pad),
        table,
        gather_ids,
        buf,
        scatter_ids,
    )

    gathers = [line for line in _op_lines(hlo, "gather") if "sc_gather" in line]
    scatters = [
        line for line in _op_lines(hlo, "scatter") if "sc_scatter" in line
    ]
    self.assertNotEmpty(gathers, hlo)
    self.assertNotEmpty(scatters, hlo)
    for line in gathers:
      self.assertRegex(
          line, rf'"gather_config":\{{[^}}]*"filter_index":"{pad}"'
      )
    for line in scatters:
      self.assertRegex(
          line, rf'"scatter_config":\{{[^}}]*"filter_index":"{pad}"'
      )

  def test_gather_scatter_without_pad_value_has_no_filter_index(self):
    table = jnp.ones((64, _EMBEDDING_DIM), dtype=jnp.float32)
    buf = jnp.zeros((16, _EMBEDDING_DIM), dtype=jnp.float32)
    gather_ids = jnp.arange(32, dtype=jnp.int32)
    scatter_ids = jnp.arange(32, dtype=jnp.int32) % 16

    _, _, hlo = _compile_in_sc_region(
        _gather_then_scatter, table, gather_ids, buf, scatter_ids
    )

    for line in _op_lines(hlo, "gather") + _op_lines(hlo, "scatter"):
      self.assertNotIn('"filter_index"', line)

  @parameterized.named_parameters(*_PAD_VALUES)
  def test_scatter_pad_value_skips_padded_updates(self, pad):
    # Padded indices must be skipped, not clamped or wrapped into a row.
    buf = jnp.zeros((16, _EMBEDDING_DIM), dtype=jnp.float32)
    ids = np.full((32,), pad, dtype=np.int32)
    # Keep the indices sorted: -1 padding goes first, INT32_MAX padding last.
    real = slice(16, 32) if pad < 0 else slice(0, 16)
    ids[real] = np.arange(16, dtype=np.int32)
    updates = jnp.ones((32, _EMBEDDING_DIM), dtype=jnp.float32)

    run, placed, _ = _compile_in_sc_region(
        functools.partial(_sorted_scatter, pad_value=pad),
        buf,
        jnp.asarray(ids),
        updates,
    )
    np.testing.assert_array_equal(
        run(*placed), np.ones((16, _EMBEDDING_DIM), dtype=np.float32)
    )

  def test_sort_key_bitwidth_attr_sets_sort_config(self):
    keys = jnp.arange(256, dtype=jnp.int32)[::-1]

    _, _, hlo = _compile_in_sc_region(_sort_with_key_bitwidth, keys)

    sorts = _op_lines(hlo, "sort")
    self.assertNotEmpty(sorts, hlo)
    for line in sorts:
      self.assertRegex(line, r'"sort_config":\{[^}]*"key_bitwidth":"8"')


if __name__ == "__main__":
  absltest.main()
