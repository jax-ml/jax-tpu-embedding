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
from collections.abc import Mapping
import functools
from typing import override

from absl.testing import absltest
from absl.testing import parameterized
from flax import linen as nn
import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding  # pylint: disable=g-importing-member
from jax.sharding import PartitionSpec as P  # pylint: disable=g-importing-member
from jax_tpu_embedding.sparsecore.lib.flax.linen import embed
from jax_tpu_embedding.sparsecore.lib.nn import embedding
from jax_tpu_embedding.sparsecore.lib.nn import embedding_spec
from jax_tpu_embedding.sparsecore.lib.nn.tests import test_utils
from jax_tpu_embedding.sparsecore.utils import utils
import numpy as np

_VOC_A = 31
_VOC_B = 75
_VOC_C = 33
_DIM_A = 7
_DIM_B = 15
_DIM_C = 6
_BATCH_SIZE = 16
_PAD_VALUE = -1

_EMBED_PARAM = embed.EMBEDDING_PARAM_NAME


def count_num(arr, num):
  """Helper method that counts the number of occurrences of `num` in `arr`."""
  count = 0
  for array in arr:
    for n in array:
      if n == num:
        count += 1
  return count


class EmbeddingLayerTest(parameterized.TestCase):

  @override
  def setUp(self):
    super().setUp()
    self.table_spec_a = embedding_spec.TableSpec(
        vocabulary_size=_VOC_A,
        embedding_dim=_DIM_A,
        initializer=lambda _, shape: jnp.zeros(shape, dtype=jnp.float32),
        optimizer=embedding_spec.SGDOptimizerSpec(learning_rate=0.01),
        combiner='sum',
        name='table_a',
        max_ids_per_partition=16,
        max_unique_ids_per_partition=16,
    )
    self.table_spec_b = embedding_spec.TableSpec(
        vocabulary_size=_VOC_B,
        embedding_dim=_DIM_B,
        initializer=lambda _, shape: jnp.zeros(shape, dtype=jnp.float32),
        optimizer=embedding_spec.SGDOptimizerSpec(learning_rate=0.01),
        combiner='sum',
        name='table_b',
        max_ids_per_partition=16,
        max_unique_ids_per_partition=16,
    )
    self.table_spec_c = embedding_spec.TableSpec(
        vocabulary_size=_VOC_C,
        embedding_dim=_DIM_C,
        initializer=lambda _, shape: jnp.zeros(shape, dtype=jnp.float32),
        optimizer=embedding_spec.SGDOptimizerSpec(learning_rate=0.01),
        combiner='sum',
        name='table_c',
        max_ids_per_partition=16,
        max_unique_ids_per_partition=16,
    )
    self.feature_spec_a = embedding_spec.FeatureSpec(
        table_spec=self.table_spec_a,
        input_shape=(_BATCH_SIZE, 1),
        output_shape=(
            _BATCH_SIZE,
            self.table_spec_a.embedding_dim,
        ),
        name='feature_spec_a',
    )
    self.feature_spec_b = embedding_spec.FeatureSpec(
        table_spec=self.table_spec_b,
        input_shape=(_BATCH_SIZE, 1),
        output_shape=(
            _BATCH_SIZE,
            self.table_spec_b.embedding_dim,
        ),
        name='feature_spec_b',
    )
    self.feature_spec_c = embedding_spec.FeatureSpec(
        table_spec=self.table_spec_c,
        input_shape=(_BATCH_SIZE, 1),
        output_shape=(
            _BATCH_SIZE,
            self.table_spec_c.embedding_dim,
        ),
        name='feature_spec_c',
    )
    self.input_tensor = np.array(
        [
            np.array([5, 4, 2], dtype=np.int32),
            np.array([3], dtype=np.int32),
            np.array([9], dtype=np.int32),
            np.array([1, 9, 16], dtype=np.int32),
            np.array([6, 12, 1, 10], dtype=np.int32),
            np.array([12, 19], dtype=np.int32),
            np.array([0, 15, 2, 25, 25], dtype=np.int32),
            np.array([4, 28, 25], dtype=np.int32),
            np.array([15, 0], dtype=np.int32),
            np.array([13], dtype=np.int32),
            np.array([11], dtype=np.int32),
            np.array([7, 1], dtype=np.int32),
            np.array([8, 9], dtype=np.int32),
            np.array([14, 14, 14], dtype=np.int32),
            np.array([2, 28], dtype=np.int32),
            np.array([10, 16], dtype=np.int32),
        ],
        dtype=object,
    )
    self.input_tensor_table_b = np.array(
        [
            np.array([50, 40, 20], dtype=np.int32),
            np.array([33], dtype=np.int32),
            np.array([59], dtype=np.int32),
            np.array([1, 9, 16], dtype=np.int32),
            np.array([6, 12, 1, 10], dtype=np.int32),
            np.array([12, 19], dtype=np.int32),
            np.array([0, 15, 2, 25, 25], dtype=np.int32),
            np.array([4, 28, 25], dtype=np.int32),
            np.array([50, 51, 0], dtype=np.int32),
            np.array([10, 50, 60], dtype=np.int32),
            np.array([11, 12, 13], dtype=np.int32),
            np.array([61, 60], dtype=np.int32),
            np.array([58, 2], dtype=np.int32),
            np.array([41, 41, 50], dtype=np.int32),
            np.array([2, 58], dtype=np.int32),
            np.array([10, 16], dtype=np.int32),
        ],
        dtype=object,
    )

  @parameterized.named_parameters(
      dict(testcase_name='_with_minibatching', enable_minibatching=True),
      dict(testcase_name='_without_minibatching', enable_minibatching=False),
  )
  def test_forward_and_backward_with_one_table(self, enable_minibatching: bool):
    devices = jax.devices()
    num_sc_per_device = utils.num_sparsecores_per_device(devices[0])

    feature_specs = (self.feature_spec_a, self.feature_spec_b)
    embedding.prepare_feature_specs_for_training(
        feature_specs,
        global_device_count=jax.device_count(),
        num_sc_per_device=num_sc_per_device,
    )

    sc_module = embed.SparseCoreEmbed(
        feature_specs=feature_specs,
        enable_minibatching=enable_minibatching,
    )
    step = 42
    embedding_lookup_input = sc_module.preprocess_inputs(
        step,
        (self.input_tensor, self.input_tensor_table_b),
        None,  # uniform weights
    )

    padded_vocab_a = (
        self.feature_spec_a.table_spec.setting_in_stack.padded_vocab_size
    )
    padded_vocab_b = (
        self.feature_spec_b.table_spec.setting_in_stack.padded_vocab_size
    )
    padded_dim_a = (
        self.feature_spec_a.table_spec.setting_in_stack.padded_embedding_dim
    )
    padded_dim_b = (
        self.feature_spec_b.table_spec.setting_in_stack.padded_embedding_dim
    )

    device_count = len(devices)
    emb_table_a = test_utils.row_initialize_with_padding(
        self.feature_spec_a.table_spec, pad_value=_PAD_VALUE
    )

    emb_table_a_sharded = utils.shard_emb_table(
        emb_table_a,
        num_devices=device_count,
        num_sc_per_device=num_sc_per_device,
    )
    emb_table_b = test_utils.row_initialize_with_padding(
        self.feature_spec_b.table_spec, pad_value=_PAD_VALUE
    )
    emb_table_b_sharded = utils.shard_emb_table(
        emb_table_b,
        num_devices=device_count,
        num_sc_per_device=num_sc_per_device,
    )

    emb_table_a_devices = [
        jax.device_put(
            emb_table_a_sharded[i],
            device=local_device,
        )
        for i, local_device in enumerate(devices)
    ]
    emb_table_b_devices = [
        jax.device_put(
            emb_table_b_sharded[i],
            device=local_device,
        )
        for i, local_device in enumerate(devices)
    ]
    mesh = sc_module.mesh
    self.assertIsInstance(mesh, jax.sharding.Mesh)
    sharding = NamedSharding(mesh, P(sc_module.sharding_axis, None))
    embedding_variables = {
        'table_a': embedding.EmbeddingVariables(
            table=jax.make_array_from_single_device_arrays(
                shape=(padded_vocab_a, padded_dim_a),
                sharding=sharding,
                arrays=emb_table_a_devices,
            ),
            slot=embedding_spec.SGDSlotVariables(),
        ),
        'table_b': embedding.EmbeddingVariables(
            table=jax.make_array_from_single_device_arrays(
                shape=(padded_vocab_b, padded_dim_b),
                sharding=sharding,
                arrays=emb_table_b_devices,
            ),
            slot=embedding_spec.SGDSlotVariables(),
        ),
    }

    var_spec = jax.eval_shape(
        sc_module.init,
        jax.random.PRNGKey(0),
        embedding_lookup_input,
    )

    out_sharding = nn.get_sharding(var_spec, mesh)

    params = jax.jit(
        sc_module.init,
        in_shardings=(
            NamedSharding(mesh, P()),
            NamedSharding(mesh, P(sc_module.sharding_axis)),
        ),
        out_shardings=out_sharding,
    )(
        jax.random.PRNGKey(0),
        embedding_lookup_input,
    )

    # Replace the embedding variables in params with the ones we created.
    def check_shape(a, b):
      assert a.shape == b.shape

    jax.tree.map(
        check_shape,
        params['params'][_EMBED_PARAM].value,
        embedding_variables,
    )
    params['params'][_EMBED_PARAM] = params['params'][
        _EMBED_PARAM
    ].replace_boxed(embedding_variables)

    activations = jax.jit(sc_module.apply)(
        params,
        embedding_lookup_input,
    )

    # Check the activation correctness.
    expected_emb_activations = np.broadcast_to(
        np.array(
            [
                [11.0],
                [3.0],
                [9.0],
                [26.0],
                [29.0],
                [31.0],
                [67.0],
                [57.0],
                [15.0],
                [13.0],
                [11.0],
                [8.0],
                [17.0],
                [42.0],
                [30.0],
                [26.0],
            ],
            dtype=np.float32,
        ),
        (_BATCH_SIZE, _DIM_A),
    )
    np.testing.assert_equal(activations[0], expected_emb_activations)

    expected_emb_activations_table_b = np.broadcast_to(
        np.array(
            [
                [110.0],
                [33.0],
                [59.0],
                [26.0],
                [29.0],
                [31.0],
                [67.0],
                [57.0],
                [101.0],
                [120.0],
                [36.0],
                [121.0],
                [60.0],
                [132.0],
                [60.0],
                [26.0],
            ],
            dtype=np.float32,
        ),
        (_BATCH_SIZE, _DIM_B),
    )

    np.testing.assert_equal(activations[1], expected_emb_activations_table_b)

    activations_grad = (
        jnp.ones(  # feature_spec_a
            (_BATCH_SIZE, _DIM_A),
            dtype=jnp.float32,
        ),
        jnp.ones(  # feature_spec_b
            (_BATCH_SIZE, _DIM_B),
            dtype=jnp.float32,
        ),
    )

    params_updates = jax.jit(
        functools.partial(sc_module.apply, method=sc_module.apply_gradient),
    )(
        params,
        activations_grad,
        embedding_lookup_input,
    )

    # Updates params with the new embedding variables.
    assert len(params_updates) == 1
    embedding._assert_same_structure(
        params_updates[_EMBED_PARAM], params['params'][_EMBED_PARAM].value
    )
    params['params'] = params['params'] | params_updates

    expected_grad_table_a = np.full(
        (padded_vocab_a, padded_dim_a), _PAD_VALUE, dtype=np.float32
    )
    expected_grad_table_b = np.full(
        (padded_vocab_b, padded_dim_b), _PAD_VALUE, dtype=np.float32
    )

    for i, array in enumerate(embedding_variables['table_a'][0]):
      col_id = array[0]
      new_col_id = col_id - (count_num(self.input_tensor, col_id) * 0.01)
      expected_grad_table_a[i, :_DIM_A] = np.full(
          (1, _DIM_A), new_col_id, dtype=np.float32
      )

    for i, array in enumerate(embedding_variables['table_b'][0]):
      col_id = array[0]
      new_col_id = col_id - (
          count_num(self.input_tensor_table_b, col_id) * 0.01
      )
      expected_grad_table_b[i, :_DIM_B] = np.full(
          (1, _DIM_B), new_col_id, dtype=np.float32
      )
    np.testing.assert_equal(
        params['params'][_EMBED_PARAM]['table_a'][0], expected_grad_table_a
    )
    np.testing.assert_equal(
        params['params'][_EMBED_PARAM]['table_b'][0], expected_grad_table_b
    )

  @parameterized.named_parameters(
      dict(testcase_name='_with_minibatching', enable_minibatching=True),
      dict(testcase_name='_without_minibatching', enable_minibatching=False),
  )
  def test_forward_and_backward_with_table_stacking(
      self, enable_minibatching: bool
  ):
    devices = jax.devices()
    num_sc_per_device = utils.num_sparsecores_per_device()
    sharding_axis = 'x'
    mesh = jax.sharding.Mesh(devices, sharding_axis)
    feature_specs = (self.feature_spec_a, self.feature_spec_c)
    embedding.auto_stack_tables(
        feature_specs,
        global_device_count=jax.device_count(),
        num_sc_per_device=num_sc_per_device,
    )
    sc_module = embed.SparseCoreEmbed(
        feature_specs=feature_specs,
        _mesh=mesh,
        sharding_axis=sharding_axis,
        enable_minibatching=enable_minibatching,
    )
    step = 42
    embedding_lookup_input = sc_module.preprocess_inputs(
        step,
        (self.input_tensor, self.input_tensor),
        None,  # uniform weights
    )
    padded_vocab_a = (
        self.feature_spec_a.table_spec.setting_in_stack.padded_vocab_size
    )
    padded_vocab_c = (
        self.feature_spec_c.table_spec.setting_in_stack.padded_vocab_size
    )
    padded_dim_a = (
        self.feature_spec_a.table_spec.setting_in_stack.padded_embedding_dim
    )
    stacked_vocab_size = padded_vocab_a + padded_vocab_c
    stacked_embedding_dim = padded_dim_a

    emb_table_a = test_utils.row_initialize_with_padding(
        self.feature_spec_a.table_spec, pad_value=_PAD_VALUE
    )
    emb_table_c = test_utils.row_initialize_with_padding(
        self.feature_spec_c.table_spec, offset=200, pad_value=_PAD_VALUE
    )
    sharded_stacked_tables = (
        test_utils.create_per_device_sharded_stacked_tables(
            [emb_table_a, emb_table_c],
            num_devices=mesh.size,
            num_sparsecore_per_device=num_sc_per_device,
            rotation=num_sc_per_device,
        )
    )
    emb_table_ac_devices = [
        jax.device_put(
            sharded_stacked_tables[i],
            device=local_device,
        )
        for i, local_device in enumerate(devices)
    ]
    sharding = NamedSharding(mesh, P('x', None))
    embedding_variables = {
        'table_a_table_c': embedding.EmbeddingVariables(
            table=jax.make_array_from_single_device_arrays(
                shape=(stacked_vocab_size, padded_dim_a),
                sharding=sharding,
                arrays=emb_table_ac_devices,
            ),
            slot=embedding_spec.SGDSlotVariables(),
        )
    }

    var_spec = jax.eval_shape(
        sc_module.init,
        jax.random.PRNGKey(0),
        embedding_lookup_input,
    )

    out_sharding = nn.get_sharding(var_spec, mesh)

    params = jax.jit(
        sc_module.init,
        in_shardings=(
            NamedSharding(mesh, P()),
            NamedSharding(mesh, P(sharding_axis)),
        ),
        out_shardings=out_sharding,
    )(
        jax.random.PRNGKey(0),
        embedding_lookup_input,
    )

    # Replace the embedding variables in params with the ones we created.
    def check_shape(a, b):
      assert a.shape == b.shape

    jax.tree.map(
        check_shape,
        params['params'][_EMBED_PARAM].value,
        embedding_variables,
    )
    params['params'][_EMBED_PARAM] = params['params'][
        _EMBED_PARAM
    ].replace_boxed(embedding_variables)

    activations = jax.jit(sc_module.apply)(
        params,
        embedding_lookup_input,
    )

    # Check the activation correctness.
    expected_emb_activations = np.broadcast_to(
        np.array(
            [
                [11.0],
                [3.0],
                [9.0],
                [26.0],
                [29.0],
                [31.0],
                [67.0],
                [57.0],
                [15.0],
                [13.0],
                [11.0],
                [8.0],
                [17.0],
                [42.0],
                [30.0],
                [26.0],
            ],
            dtype=np.float32,
        ),
        (_BATCH_SIZE, _DIM_A),
    )
    np.testing.assert_equal(activations[0], expected_emb_activations)

    activations_grad = (
        jnp.ones(  # feature_spec_a
            (_BATCH_SIZE, _DIM_A),
            dtype=jnp.float32,
        ),
        jnp.ones(  # feature_spec_c
            (_BATCH_SIZE, _DIM_C),
            dtype=jnp.float32,
        ),
    )

    params_updates = jax.jit(
        functools.partial(sc_module.apply, method=sc_module.apply_gradient),
    )(
        params,
        activations_grad,
        embedding_lookup_input,
    )

    # Updates params with the new embedding variables.
    assert len(params_updates) == 1
    embedding._assert_same_structure(
        params_updates[_EMBED_PARAM], params['params'][_EMBED_PARAM].value
    )
    params['params'] = params['params'] | params_updates

    expected_grad_table_ac = np.full(
        (stacked_vocab_size, stacked_embedding_dim),
        _PAD_VALUE,
        dtype=np.float32,
    )

    for i, array in enumerate(embedding_variables['table_a_table_c'][0]):
      col_id = array[0]
      embedding_dim = _DIM_A
      if col_id < 200:
        new_col_id = col_id - (count_num(self.input_tensor, col_id) * 0.01)
      else:
        embedding_dim = _DIM_C
        new_col_id = col_id - (
            count_num(self.input_tensor, col_id - 200) * 0.01
        )
      expected_grad_table_ac[i, :embedding_dim] = np.full(
          (1, embedding_dim), new_col_id, dtype=np.float32
      )

    np.testing.assert_equal(
        params['params'][_EMBED_PARAM]['table_a_table_c'][0],
        expected_grad_table_ac,
    )

  def test_forward_and_backward_with_bfloat16_params(self):
    """Tests that bfloat16 embedding tables are cast to float32 correctly.

    Mixed-precision training frameworks may initialize or cast model parameters
    to bfloat16. This test verifies that the forward pass (__call__) and
    backward pass (apply_gradient) handle bfloat16 embedding tables by casting
    them to float32 before calling the SparseCore primitives.
    """
    devices = jax.devices()
    num_sc_per_device = utils.num_sparsecores_per_device(devices[0])

    feature_specs = (self.feature_spec_a,)
    embedding.prepare_feature_specs_for_training(
        feature_specs,
        global_device_count=jax.device_count(),
        num_sc_per_device=num_sc_per_device,
    )

    sc_module = embed.SparseCoreEmbed(
        feature_specs=feature_specs,
    )
    step = 42
    embedding_lookup_input = sc_module.preprocess_inputs(
        step,
        (self.input_tensor,),
        None,  # uniform weights
    )

    padded_vocab_a = (
        self.feature_spec_a.table_spec.setting_in_stack.padded_vocab_size
    )
    padded_dim_a = (
        self.feature_spec_a.table_spec.setting_in_stack.padded_embedding_dim
    )

    device_count = len(devices)
    emb_table_a = test_utils.row_initialize_with_padding(
        self.feature_spec_a.table_spec, pad_value=_PAD_VALUE
    )

    emb_table_a_sharded = utils.shard_emb_table(
        emb_table_a,
        num_devices=device_count,
        num_sc_per_device=num_sc_per_device,
    )
    emb_table_a_devices = [
        jax.device_put(
            emb_table_a_sharded[i],
            device=local_device,
        )
        for i, local_device in enumerate(devices)
    ]
    mesh = sc_module.mesh
    self.assertIsInstance(mesh, jax.sharding.Mesh)
    sharding = NamedSharding(mesh, P(sc_module.sharding_axis, None))
    embedding_variables = {
        'table_a': embedding.EmbeddingVariables(
            table=jax.make_array_from_single_device_arrays(
                shape=(padded_vocab_a, padded_dim_a),
                sharding=sharding,
                arrays=emb_table_a_devices,
            ),
            slot=embedding_spec.SGDSlotVariables(),
        )
    }

    var_spec = jax.eval_shape(
        sc_module.init,
        jax.random.PRNGKey(0),
        embedding_lookup_input,
    )
    out_sharding = nn.get_sharding(var_spec, mesh)

    params = jax.jit(
        sc_module.init,
        in_shardings=(
            NamedSharding(mesh, P()),
            NamedSharding(mesh, P(sc_module.sharding_axis)),
        ),
        out_shardings=out_sharding,
    )(
        jax.random.PRNGKey(0),
        embedding_lookup_input,
    )

    # Replace the embedding variables with our custom ones.
    params['params'][_EMBED_PARAM] = params['params'][
        _EMBED_PARAM
    ].replace_boxed(embedding_variables)

    # Cast embedding tables to bfloat16 to simulate mixed-precision training.
    params['params'][_EMBED_PARAM] = jax.tree.map(
        lambda x: x.astype(jnp.bfloat16) if hasattr(x, 'astype') else x,
        params['params'][_EMBED_PARAM],
    )

    # --- Forward pass: __call__ should cast bf16 tables to f32 internally ---
    activations = jax.jit(sc_module.apply)(
        params,
        embedding_lookup_input,
    )

    expected_emb_activations = np.broadcast_to(
        np.array(
            [
                [11.0],
                [3.0],
                [9.0],
                [26.0],
                [29.0],
                [31.0],
                [67.0],
                [57.0],
                [15.0],
                [13.0],
                [11.0],
                [8.0],
                [17.0],
                [42.0],
                [30.0],
                [26.0],
            ],
            dtype=np.float32,
        ),
        (_BATCH_SIZE, _DIM_A),
    )
    np.testing.assert_allclose(
        activations[0], expected_emb_activations, rtol=1e-2
    )

    # --- Backward pass: apply_gradient with bf16 params ---
    activations_grad = (
        jnp.ones(
            (_BATCH_SIZE, _DIM_A),
            dtype=jnp.bfloat16,
        ),
    )

    params_updates = jax.jit(
        functools.partial(sc_module.apply, method=sc_module.apply_gradient),
    )(
        params,
        activations_grad,
        embedding_lookup_input,
    )

    assert len(params_updates) == 1
    embedding._assert_same_structure(
        params_updates[_EMBED_PARAM], params['params'][_EMBED_PARAM].value
    )

  def test_forward_and_backward_with_multi_axis_sharding(self) -> None:
    devices = jax.devices()
    device_count = len(devices)
    num_sc_per_device = utils.num_sparsecores_per_device(devices[0])

    mesh_shape = (
        (2, device_count // 2) if device_count % 2 == 0 else (1, device_count)
    )
    sharding_axis = ('x', 'y')
    mesh = jax.sharding.Mesh(
        np.array(devices).reshape(mesh_shape), sharding_axis
    )

    feature_specs = (self.feature_spec_a,)
    embedding.prepare_feature_specs_for_training(
        feature_specs,
        global_device_count=device_count,
        num_sc_per_device=num_sc_per_device,
    )

    sc_module = embed.SparseCoreEmbed(
        feature_specs=feature_specs,
        _mesh=mesh,
        sharding_axis=sharding_axis,
    )

    self.assertEqual(sc_module.embedding_table_partition, P(('x', 'y'), None))
    self.assertEqual(sc_module.data_partition, P(('x', 'y')))
    self.assertEqual(sc_module.num_shards, mesh.size)

    embedding_lookup_input = sc_module.preprocess_inputs(
        step=42,
        features=(self.input_tensor,),
        features_weights=None,
    )

    emb_table_a = test_utils.row_initialize_with_padding(
        self.feature_spec_a.table_spec, pad_value=_PAD_VALUE
    )
    emb_table_a_sharded = utils.shard_emb_table(
        emb_table_a,
        num_devices=device_count,
        num_sc_per_device=num_sc_per_device,
    )
    table_a_arrays = [
        jax.device_put(
            emb_table_a_sharded[i],
            device=local_device,
        )
        for i, local_device in enumerate(devices)
    ]
    embedding_variables = {
        'table_a': embedding.EmbeddingVariables(
            table=jax.make_array_from_single_device_arrays(
                shape=(
                    self.feature_spec_a.table_spec.setting_in_stack.padded_vocab_size,
                    self.feature_spec_a.table_spec.setting_in_stack.padded_embedding_dim,
                ),
                sharding=NamedSharding(mesh, P(('x', 'y'), None)),
                arrays=table_a_arrays,
            ),
            slot=embedding_spec.SGDSlotVariables(),
        ),
    }
    var_spec = jax.eval_shape(
        sc_module.init,
        jax.random.PRNGKey(0),
        embedding_lookup_input,
    )

    out_sharding = nn.get_sharding(var_spec, mesh)

    params = jax.jit(
        sc_module.init,
        in_shardings=(
            NamedSharding(mesh, P()),
            NamedSharding(mesh, P(sharding_axis)),
        ),
        out_shardings=out_sharding,
    )(
        jax.random.PRNGKey(0),
        embedding_lookup_input,
    )

    params['params'][_EMBED_PARAM] = params['params'][
        _EMBED_PARAM
    ].replace_boxed(embedding_variables)

    activations = jax.jit(sc_module.apply)(
        params,
        embedding_lookup_input,
    )

    expected_emb_activations = np.broadcast_to(
        np.array(
            [
                [11.0],
                [3.0],
                [9.0],
                [26.0],
                [29.0],
                [31.0],
                [67.0],
                [57.0],
                [15.0],
                [13.0],
                [11.0],
                [8.0],
                [17.0],
                [42.0],
                [30.0],
                [26.0],
            ],
            dtype=np.float32,
        ),
        (_BATCH_SIZE, _DIM_A),
    )
    np.testing.assert_allclose(
        activations[0], expected_emb_activations, rtol=1e-2
    )

    activations_grad = (
        jnp.ones(
            (_BATCH_SIZE, _DIM_A),
            dtype=jnp.float32,
        ),
    )

    params_updates = jax.jit(
        functools.partial(sc_module.apply, method=sc_module.apply_gradient),
    )(
        params,
        activations_grad,
        embedding_lookup_input,
    )

    self.assertLen(params_updates, 1)

  def test_abstract_mesh_validation_and_standalone_init(self) -> None:
    devices = jax.devices()
    sharding_axis = 'x'
    mesh = jax.sharding.Mesh(devices, sharding_axis)
    feature_specs = (self.feature_spec_a,)
    embedding.prepare_feature_specs_for_training(
        feature_specs,
        global_device_count=mesh.size,
        num_sc_per_device=utils.num_sparsecores_per_device(devices[0]),
    )

    with self.assertRaisesRegex(ValueError, 'AbstractMesh cannot be empty'):
      embed.SparseCoreEmbed(
          feature_specs=feature_specs,
          _mesh=jax.sharding.AbstractMesh((), ()),
          sharding_axis=sharding_axis,
      )

    concrete_module = embed.SparseCoreEmbed(
        feature_specs=feature_specs,
        _mesh=mesh,
        sharding_axis=sharding_axis,
    )
    abstract_module = embed.SparseCoreEmbed(
        feature_specs=feature_specs,
        _mesh=mesh.abstract_mesh,
        sharding_axis=sharding_axis,
    )
    self.assertEqual(
        abstract_module.num_sc_per_device, concrete_module.num_sc_per_device
    )
    self.assertEqual(
        abstract_module.sc_simd_width, concrete_module.sc_simd_width
    )
    self.assertEqual(
        abstract_module.hbm_word_size_in_4b, concrete_module.hbm_word_size_in_4b
    )
    self.assertEqual(abstract_module.num_shards, concrete_module.num_shards)

    with self.assertRaisesRegex(
        ValueError, 'preprocess_inputs requires a concrete jax.sharding.Mesh'
    ):
      abstract_module.preprocess_inputs(
          step=0,
          features=(self.input_tensor,),
          features_weights=None,
      )

  def test_forward_and_backward_with_abstract_mesh(self) -> None:
    devices = jax.devices()
    device_count = len(devices)
    num_sc_per_device = utils.num_sparsecores_per_device(devices[0])
    sharding_axis = 'x'
    mesh = jax.sharding.Mesh(devices, sharding_axis)
    abstract_mesh = mesh.abstract_mesh

    feature_specs = (self.feature_spec_a,)
    embedding.prepare_feature_specs_for_training(
        feature_specs,
        global_device_count=device_count,
        num_sc_per_device=num_sc_per_device,
    )

    concrete_module = embed.SparseCoreEmbed(
        feature_specs=feature_specs,
        _mesh=mesh,
        sharding_axis=sharding_axis,
    )
    embedding_lookup_input = concrete_module.preprocess_inputs(
        step=42,
        features=(self.input_tensor,),
        features_weights=None,
    )

    with jax.sharding.use_abstract_mesh(abstract_mesh):
      sc_module = embed.SparseCoreEmbed(
          feature_specs=feature_specs,
          _mesh=jax.sharding.get_abstract_mesh(),
          sharding_axis=sharding_axis,
      )
      var_spec = jax.eval_shape(
          sc_module.init,
          jax.random.PRNGKey(0),
          embedding_lookup_input,
      )

    padded_vocab_a = (
        self.feature_spec_a.table_spec.setting_in_stack.padded_vocab_size
    )
    padded_dim_a = (
        self.feature_spec_a.table_spec.setting_in_stack.padded_embedding_dim
    )
    self.assertEqual(
        var_spec['params'][_EMBED_PARAM].value['table_a'].table.shape,
        (padded_vocab_a, padded_dim_a),
    )

    out_sharding = nn.get_sharding(var_spec, mesh)
    params = jax.jit(
        sc_module.init,
        in_shardings=(
            NamedSharding(mesh, P()),
            NamedSharding(mesh, P(sharding_axis)),
        ),
        out_shardings=out_sharding,
    )(
        jax.random.PRNGKey(0),
        embedding_lookup_input,
    )

    with jax.set_mesh(mesh):
      eager_params = sc_module.init(
          jax.random.PRNGKey(0),
          embedding_lookup_input,
      )
    self.assertEqual(
        eager_params['params'][_EMBED_PARAM].value['table_a'].table.shape,
        (padded_vocab_a, padded_dim_a),
    )

    emb_table_a = test_utils.row_initialize_with_padding(
        self.feature_spec_a.table_spec, pad_value=_PAD_VALUE
    )
    emb_table_a_sharded = utils.shard_emb_table(
        emb_table_a,
        num_devices=device_count,
        num_sc_per_device=num_sc_per_device,
    )
    table_a_arrays = [
        jax.device_put(emb_table_a_sharded[i], device=local_device)
        for i, local_device in enumerate(devices)
    ]
    embedding_variables = {
        'table_a': embedding.EmbeddingVariables(
            table=jax.make_array_from_single_device_arrays(
                shape=(padded_vocab_a, padded_dim_a),
                sharding=NamedSharding(mesh, P(sharding_axis, None)),
                arrays=table_a_arrays,
            ),
            slot=embedding_spec.SGDSlotVariables(),
        ),
    }
    params['params'][_EMBED_PARAM] = params['params'][
        _EMBED_PARAM
    ].replace_boxed(embedding_variables)

    with jax.set_mesh(mesh):
      activations = jax.jit(sc_module.apply)(params, embedding_lookup_input)
      activations_grad = (jnp.ones((_BATCH_SIZE, _DIM_A), dtype=jnp.float32),)
      params_updates = jax.jit(
          functools.partial(sc_module.apply, method=sc_module.apply_gradient),
      )(
          params,
          activations_grad,
          embedding_lookup_input,
      )

    expected_emb_activations = np.broadcast_to(
        np.array(
            [
                [11.0],
                [3.0],
                [9.0],
                [26.0],
                [29.0],
                [31.0],
                [67.0],
                [57.0],
                [15.0],
                [13.0],
                [11.0],
                [8.0],
                [17.0],
                [42.0],
                [30.0],
                [26.0],
            ],
            dtype=np.float32,
        ),
        (_BATCH_SIZE, _DIM_A),
    )
    np.testing.assert_equal(activations[0], expected_emb_activations)

    expected_grad_table_a = np.full(
        (padded_vocab_a, padded_dim_a), _PAD_VALUE, dtype=np.float32
    )
    for i, array in enumerate(embedding_variables['table_a'][0]):
      col_id = array[0]
      new_col_id = col_id - (count_num(self.input_tensor, col_id) * 0.01)
      expected_grad_table_a[i, :_DIM_A] = np.full(
          (1, _DIM_A), new_col_id, dtype=np.float32
      )
    assert isinstance(params_updates, Mapping)
    np.testing.assert_equal(
        params_updates[_EMBED_PARAM]['table_a'][0], expected_grad_table_a
    )


if __name__ == '__main__':
  absltest.main()
