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
"""Tests for `table_stacking.LocalTableView`.

Each test stacks tables with `table_stacking.stack_and_shard_tables`, places the
stack on a mesh of simulated CPU devices, runs `slice` and `locate` in one
`jax.shard_map` and compares with `table_stacking.unshard_and_unstack_tables`.
"""

import functools

from absl.testing import absltest
from absl.testing import parameterized
from flax import struct
import jax
import jax.numpy as jnp
from jax_tpu_embedding.sparsecore.lib.nn import embedding_spec
from jax_tpu_embedding.sparsecore.lib.nn import table_stacking
import numpy as np

_NUM_DEVICES = 8
jax.config.update("jax_num_cpu_devices", _NUM_DEVICES)

P = jax.sharding.PartitionSpec

# Vocabulary sizes are not multiples of the number of SparseCores, and the
# embedding dims need padding to a multiple of 8.
_VOCABULARY_SIZES = {"table_a": 100, "table_b": 37, "table_c": 260}
_EMBEDDING_DIMS = {"table_a": 10, "table_b": 13, "table_c": 16}


class _DeviceResults(struct.PyTreeNode):
  """Per-device results of `slice` and `locate`.

  Attributes:
    shard: Result of `slice`.
    location: Result of `locate`.
  """

  shard: table_stacking.LocalTableShard
  location: table_stacking.LocalRowLocation


class _StackedValues(struct.PyTreeNode):
  """Random table values in a stack.

  Attributes:
    stack: The stacked table, reshaped to 2D.
    tables: Tables from `unshard_and_unstack_tables`, by name.
  """

  stack: jax.Array
  tables: dict[str, jax.Array]


def _slice_and_locate(
    view: table_stacking.LocalTableView, chunk: jax.Array, ids: jax.Array
) -> _DeviceResults:
  """Runs `slice` and `locate` on one device, with a leading device axis."""
  results = _DeviceResults(shard=view.slice(chunk), location=view.locate(ids))
  return jax.tree.map(lambda leaf: leaf[None], results)


@functools.partial(jax.jit, static_argnames=("view", "mesh", "sharding_axis"))
def _slice_and_locate_on_all_devices(
    view: table_stacking.LocalTableView,
    mesh: jax.sharding.Mesh,
    sharding_axis: str | tuple[str, ...],
    stack: jax.Array,
    query_ids: jax.Array,
) -> _DeviceResults:
  """Runs `slice` and `locate` on all devices; `view` is a static argument."""
  return jax.shard_map(
      functools.partial(_slice_and_locate, view),
      mesh=mesh,
      in_specs=(P(sharding_axis), P()),
      out_specs=P(sharding_axis),
  )(stack, query_ids)


def _make_mesh(
    shape: list[int], axis_names: tuple[str, ...]
) -> jax.sharding.Mesh:
  """Returns a mesh of the first `prod(shape)` devices with auto axes."""
  devices = np.array(jax.devices()[: int(np.prod(shape))]).reshape(shape)
  return jax.sharding.Mesh(devices, axis_names)


def _stack(
    num_devices: int, num_sc_per_device: int, rotation: int | None
) -> dict[str, embedding_spec.TableSpec]:
  """Returns the specs of all tables after stacking them into one stack."""
  features = [
      embedding_spec.FeatureSpec(
          table_spec=embedding_spec.TableSpec(
              vocabulary_size=_VOCABULARY_SIZES[name],
              embedding_dim=_EMBEDDING_DIMS[name],
              initializer=jax.nn.initializers.zeros,
              optimizer=embedding_spec.SGDOptimizerSpec(),
              combiner="sum",
              name=name,
          ),
          input_shape=(16, 1),
          output_shape=(16, _EMBEDDING_DIMS[name]),
          name=name,
      )
      for name in _VOCABULARY_SIZES
  ]
  table_stacking.stack_tables(
      features,
      table_names=list(_VOCABULARY_SIZES),
      global_device_count=num_devices,
      num_sc_per_device=num_sc_per_device,
      rotation=rotation,
  )
  return {feature.name: feature.table_spec for feature in features}


def _stacked_values(
    specs: dict[str, embedding_spec.TableSpec], num_shards: int
) -> _StackedValues:
  """Returns random values for the tables of `specs`, stacked."""
  rng = np.random.default_rng(0)
  tables = {
      name: (
          rng.standard_normal(
              (_VOCABULARY_SIZES[name], _EMBEDDING_DIMS[name])
          ).astype(np.float32)
      )
      for name in specs
  }
  stacked = table_stacking.stack_and_shard_tables(specs, tables, num_shards)
  values = table_stacking.unshard_and_unstack_tables(specs, stacked, num_shards)
  stack = jax.tree.leaves(stacked)[0]
  return _StackedValues(
      stack=stack.reshape(-1, stack.shape[-1]),
      tables=values,  # pyrefly: ignore[bad-argument-type]
  )


class LocalTableViewTest(parameterized.TestCase):

  def _assert_round_trip(
      self,
      mesh: jax.sharding.Mesh,
      sharding_axis: str | tuple[str, ...],
      num_sc_per_device: int,
      rotation: int | None,
  ) -> None:
    """Checks `slice` and `locate` of every table against the reference."""
    num_devices = int(
        np.prod([mesh.shape[axis] for axis in np.atleast_1d(sharding_axis)])
    )
    specs = _stack(num_devices, num_sc_per_device, rotation)
    values = _stacked_values(specs, num_devices * num_sc_per_device)
    placed = jax.device_put(
        values.stack, jax.sharding.NamedSharding(mesh, P(sharding_axis))
    )
    for name, spec in specs.items():
      with self.subTest(table=name):
        vocab = spec.vocabulary_size
        expected = np.asarray(values.tables[name])
        view = table_stacking.LocalTableView.from_table_spec(
            spec,
            sharding_axis=sharding_axis,
            num_sc_per_device=num_sc_per_device,
        )
        out_of_range = [-1, vocab, spec.setting_in_stack.padded_vocab_size - 1]
        query_ids = jnp.asarray(np.r_[np.arange(vocab), out_of_range])
        results = _slice_and_locate_on_all_devices(
            view, mesh, sharding_axis, placed, query_ids
        )
        shard = jax.tree.map(np.asarray, results.shard)
        location = jax.tree.map(np.asarray, results.location)

        # slice: each id in the vocabulary is valid on exactly one row, which
        # holds its logical row. Each device holds 1 / num_devices of the rows.
        self.assertEqual(
            shard.embeddings.shape[:2],
            (
                num_devices,
                spec.setting_in_stack.padded_vocab_size // num_devices,
            ),
        )
        np.testing.assert_array_equal(shard.valid, shard.row_ids < vocab)
        valid_ids = shard.row_ids[shard.valid]
        np.testing.assert_array_equal(np.sort(valid_ids), np.arange(vocab))
        np.testing.assert_array_equal(
            shard.embeddings[shard.valid], expected[valid_ids]
        )

        # locate: the inverse of slice on exactly one device. Out-of-range ids
        # are owned nowhere, and the index is 0 where not owned.
        owner = location.owned[:, :vocab].argmax(axis=0)
        index = location.local_index[owner, np.arange(vocab)]
        np.testing.assert_array_equal(location.owned.sum(0)[:vocab], 1)
        np.testing.assert_array_equal(shard.embeddings[owner, index], expected)
        self.assertFalse(location.owned[:, vocab:].any())
        np.testing.assert_array_equal(location.local_index[~location.owned], 0)

  @parameterized.named_parameters(
      ("1d_str_axis", [8], ("x",), "x"),
      ("2d_both_axes", [2, 4], ("x", "y"), ("x", "y")),
      ("2d_reversed_axes", [2, 4], ("x", "y"), ("y", "x")),
      ("2d_major_axis_only", [2, 4], ("x", "y"), "x"),
      ("2d_minor_axis_only", [2, 4], ("x", "y"), ("y",)),
  )
  def test_round_trip_on_mesh_layouts(self, shape, axis_names, sharding_axis):
    mesh = _make_mesh(shape, axis_names)
    self._assert_round_trip(mesh, sharding_axis, 2, rotation=None)

  # Rotation `num_shards - 1` makes the per-table rotations wrap around.
  @parameterized.named_parameters(
      ("sc1_default_rotation", 1, None),
      ("sc1_wrapping_rotation", 1, 7),
      ("sc2_default_rotation", 2, None),
      ("sc2_wrapping_rotation", 2, 15),
      ("sc4_default_rotation", 4, None),
      ("sc4_wrapping_rotation", 4, 31),
  )
  def test_round_trip_with_sparsecores_and_rotation(
      self, num_sc_per_device, rotation
  ):
    mesh = _make_mesh([_NUM_DEVICES], ("x",))
    self._assert_round_trip(mesh, "x", num_sc_per_device, rotation)

  def test_view_is_a_jit_static_argument(self):
    specs = _stack(_NUM_DEVICES, 2, rotation=None)
    make_view = functools.partial(
        table_stacking.LocalTableView.from_table_spec, num_sc_per_device=2
    )
    view = make_view(specs["table_a"], sharding_axis="x")
    self.assertEqual(view, make_view(specs["table_a"], sharding_axis="x"))
    self.assertEqual(
        hash(view), hash(make_view(specs["table_a"], sharding_axis="x"))
    )
    self.assertNotEqual(view, make_view(specs["table_b"], sharding_axis="x"))

    mesh = _make_mesh([_NUM_DEVICES], ("x",))
    stack = _stacked_values(specs, _NUM_DEVICES * 2).stack
    query_ids = jnp.arange(100)
    from_str_axis = _slice_and_locate_on_all_devices(
        view, mesh, "x", stack, query_ids
    )
    from_tuple_axis = _slice_and_locate_on_all_devices(
        make_view(specs["table_a"], sharding_axis=("x",)),
        mesh,
        "x",
        stack,
        query_ids,
    )
    # A str axis and the 1-tuple of it give the same rows and locations.
    jax.tree.map(np.testing.assert_array_equal, from_str_axis, from_tuple_axis)

  @parameterized.named_parameters(
      ("empty_axes", "table_a", dict(sharding_axis=()), ValueError, "empty"),
      (
          "duplicate_axis",
          "table_a",
          dict(sharding_axis=("x", "x")),
          ValueError,
          "duplicates",
      ),
      (
          "list_axes",
          "table_a",
          dict(sharding_axis=["x"]),
          TypeError,
          "tuple of str",
      ),
      (
          "non_str_axis",
          "table_a",
          dict(sharding_axis=("x", 1)),
          TypeError,
          "tuple of str",
      ),
      (
          "zero_sc_per_device",
          "table_a",
          dict(num_sc_per_device=0),
          ValueError,
          "positive",
      ),
      ("unstacked_table", "unstacked", {}, ValueError, "not stacked"),
  )
  def test_from_table_spec_rejects_bad_input(
      self, table_name, overrides, error, message
  ):
    specs = _stack(_NUM_DEVICES, 2, rotation=None)
    specs["unstacked"] = embedding_spec.TableSpec(
        vocabulary_size=64,
        embedding_dim=8,
        initializer=jax.nn.initializers.zeros,
        optimizer=embedding_spec.SGDOptimizerSpec(),
        combiner="sum",
        name="unstacked",
    )
    kwargs = dict(sharding_axis="x", num_sc_per_device=2) | overrides
    with self.assertRaisesRegex(error, message):
      table_stacking.LocalTableView.from_table_spec(specs[table_name], **kwargs)

  @parameterized.named_parameters(
      # 3 SparseCores per device: 24 SparseCores do not divide 128 rows.
      ("other_topology", "table_a", 3, 0, 0, "different topology"),
      ("wrong_embedding_dim", "table_a", 2, 0, 8, "local_stack_shard"),
      # table_c is last in the stack, so a shorter chunk cuts into its rows.
      ("too_few_rows", "table_c", 2, -16, 0, "local_stack_shard"),
  )
  def test_slice_rejects_mismatched_input(
      self, table_name, num_sc_per_device, extra_rows, extra_dim, message
  ):
    spec = _stack(_NUM_DEVICES, 2, rotation=None)[table_name]
    view = table_stacking.LocalTableView.from_table_spec(
        spec, sharding_axis="x", num_sc_per_device=num_sc_per_device
    )
    rows = spec.stacked_table_spec.stack_vocab_size + _NUM_DEVICES * extra_rows
    dim = spec.setting_in_stack.padded_embedding_dim + extra_dim
    mesh = _make_mesh([_NUM_DEVICES], ("x",))
    with self.assertRaisesRegex(ValueError, message):
      jax.shard_map(view.slice, mesh=mesh, in_specs=P("x"), out_specs=P("x"))(
          jnp.zeros((rows, dim))
      )


if __name__ == "__main__":
  absltest.main()
