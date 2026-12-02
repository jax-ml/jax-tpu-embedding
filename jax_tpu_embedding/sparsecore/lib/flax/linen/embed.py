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
"""SparseCore embedding layer."""

import contextlib
import functools
import math
from typing import Any, Callable, Mapping, TypeVar, override

from flax import linen as nn
from flax import typing
from flax.core import meta
import jax
from jax.experimental import layout as jax_layout
from jax_tpu_embedding.sparsecore.lib.nn import embedding
from jax_tpu_embedding.sparsecore.lib.nn import embedding_spec
from jax_tpu_embedding.sparsecore.utils import utils
import numpy as np

LogicalNames = typing.LogicalNames
Nested = embedding.Nested
EmbeddingLookupInput = embedding.PreprocessedInput

EMBEDDING_PARAM_NAME = 'sc_embedding_variables'

AxisName = str | tuple[str, ...] | None
PartitionNames = tuple[AxisName, ...] | LogicalNames

A = TypeVar('A')

EmbeddingInitializer = Callable[
    [jax.Array], Mapping[str, embedding.EmbeddingVariables]
]


class WithSparseCoreLayout(nn.Partitioned[A]):

  # SparseCore embedding tables return a Layout Format on TPU rather than
  # a standard Sharding object, intentionally overriding the return type of
  # Flax Partitioned.
  @override
  def get_sharding(  # pyrefly: ignore[bad-override]
      self, mesh: utils.MeshLike
  ) -> jax.sharding.Sharding | jax_layout.Format:
    assert mesh is not None
    return utils.embedding_table_format(mesh, self.get_partition_spec())


SparseCoreLayoutInitializer = Callable[
    [jax.Array],
    WithSparseCoreLayout[Mapping[str, embedding.EmbeddingVariables]],
]


def with_sparsecore_layout(
    fn: EmbeddingInitializer,
    names: PartitionNames,
    mesh: utils.MeshLike,
) -> SparseCoreLayoutInitializer:
  """Wraps a function to add a SparseCore layout."""

  @functools.wraps(fn)
  def wrapper(*args, **kwargs):
    # Flax's `nn.Partitioned` accepts only `LogicalNames`
    # (`tuple[str | None, ...]`), which models abstract dimension names.
    # SparseCore embedding tables bypass the logical rules engine and supply
    # explicit physical multi-axis partition specifications (e.g.
    # `(('data', 'sparsecore_sharding'), None)`). Flax's runtime
    # `logical_to_mesh_axes` allows non-string entries to fall through
    # untouched into `jax.sharding.PartitionSpec`, so passing `PartitionNames`
    # here is safe at runtime.
    return WithSparseCoreLayout(
        fn(*args, **kwargs),
        names,  # pyrefly: ignore[bad-argument-type]
        mesh=mesh,  # pyrefly: ignore[bad-argument-type]
    )

  return wrapper


class SparseCoreEmbed(nn.Module):
  """SparseCore embedding layer."""

  # A sequence of FeatureSpecs to specify the configurations for the
  # input feature.
  feature_specs: embedding.Nested[embedding_spec.FeatureSpec]
  # Axis or tuple of axes in the mesh to use for sharding.
  sharding_axis: str | tuple[str, ...] = 'sparsecore_sharding'
  # Mesh to use for the embedding layer. Initialized in __post_init__.
  _mesh: utils.MeshLike | None = None
  # Sharding strategy for embedding tables.
  table_sharding_strategy: str = 'MOD'
  enable_minibatching: bool = False

  # Initialized in __post_init__.
  num_sc_per_device: int = -1
  sc_simd_width: int = -1
  hbm_word_size_in_4b: int = -1

  def __post_init__(self):
    if self._mesh is None:
      axis_names = (
          list(self.sharding_axis)
          if isinstance(self.sharding_axis, (tuple, list))
          else [self.sharding_axis]
      )
      self._mesh = jax.sharding.Mesh(jax.devices(), axis_names)

    if isinstance(self._mesh, jax.sharding.AbstractMesh):
      if self._mesh.empty:
        raise ValueError('AbstractMesh cannot be empty.')
      device = None
      mesh_ctx = (
          jax.sharding.use_abstract_mesh(self._mesh)
          if jax.sharding.get_abstract_mesh() != self._mesh
          else contextlib.nullcontext()
      )
    else:
      device = self._mesh.devices.item(0)
      mesh_ctx = contextlib.nullcontext()

    with mesh_ctx:
      self.num_sc_per_device = utils.num_sparsecores_per_device(device)
      try:
        self.sc_simd_width = utils.sparsecore_simd_width(device)
      except (ValueError, IndexError):
        self.sc_simd_width = 8

      try:
        self.hbm_word_size_in_4b = utils.hbm_word_size_in_4b(device)
      except (ValueError, IndexError):
        self.hbm_word_size_in_4b = 8

    super().__post_init__()

  @property
  def mesh(self) -> utils.MeshLike:
    """Returns the resolved mesh, guaranteed non-None after __post_init__."""
    assert self._mesh is not None
    return self._mesh

  # We define these derived helper values as properties rather than dataclass
  # fields. This prevents Flax from exposing them as constructor arguments,
  # allowing them to be cleanly derived from other instance configuration
  # parameters (like `sharding_axis` and `_mesh`).
  @property
  def embedding_table_partition(self) -> jax.sharding.PartitionSpec:
    return jax.sharding.PartitionSpec(self.sharding_axis, None)

  @property
  def data_partition(self) -> jax.sharding.PartitionSpec:
    return jax.sharding.PartitionSpec(self.sharding_axis)

  @property
  def num_shards(self) -> int:
    if isinstance(self.sharding_axis, (tuple, list)):
      return math.prod(self.mesh.shape[ax] for ax in self.sharding_axis)
    return self.mesh.shape[self.sharding_axis]

  @property
  def embedding_table(self) -> embedding.Nested[jax.Array] | None:
    if self.has_variable('params', EMBEDDING_PARAM_NAME):
      return meta.unbox(self.get_variable('params', EMBEDDING_PARAM_NAME))
    return None

  @override
  def setup(self):
    mesh = self.mesh
    bypass_mesh_check = (
        isinstance(mesh, jax.sharding.AbstractMesh)
        or len(mesh.devices) != jax.device_count()
        or isinstance(self.sharding_axis, (tuple, list))
    )
    initializer = functools.partial(
        embedding.init_embedding_variables,
        table_specs=embedding.get_table_specs(self.feature_specs),
        global_sharding=jax.sharding.NamedSharding(
            mesh, self.embedding_table_partition
        ),
        num_sparsecore_per_device=self.num_sc_per_device,
        bypass_mesh_check=bypass_mesh_check,
    )
    self.param(
        EMBEDDING_PARAM_NAME,
        self._wrap_initializer(initializer),
    )

  def _wrap_initializer(
      self,
      initializer: EmbeddingInitializer,
  ) -> SparseCoreLayoutInitializer:
    return with_sparsecore_layout(
        fn=initializer,
        names=(self.sharding_axis, None),
        mesh=self.mesh,
    )

  def preprocess_inputs(
      self,
      step: int,
      features: embedding.Nested[np.ndarray],
      features_weights: embedding.Nested[np.ndarray] | None,
      all_reduce_interface: embedding.AllReduceInterface | None = None,
  ) -> embedding.PreprocessedInput:
    """Preprocesses the input for sparse dense matmul.

    This method do not need to be invoked with module.apply().

    Args:
      step: The current step
      features: The input features for the current process. The features are
        expected to be Nested type (defined above). Concretely each leaf node
        should be either a 2D numpy array or a 1D list or numpy array of numpy
        arrays with dtype object (in the ragged tensor case).
      features_weights: The input feature weights. The structure must be
        identical to the features. If None, uniform weights (1.0) are assumed
        for all features.
      all_reduce_interface: The all reduce interface for minibatching. This can
        be generated using the `get_all_reduce_interface` function. Not required
        for single-host minibatching.

    Returns:
      The processed data for embedding lookup.

    Raises:
      ValueError: If the layer was constructed with an `AbstractMesh` instead
        of a concrete `jax.sharding.Mesh`.
    """
    mesh = self.mesh
    if isinstance(mesh, jax.sharding.AbstractMesh):
      raise ValueError(
          'preprocess_inputs requires a concrete jax.sharding.Mesh, got'
          f' AbstractMesh: {mesh}'
      )
    return embedding.preprocess_sparse_dense_matmul_input(
        features,
        features_weights,
        self.feature_specs,
        local_device_count=mesh.local_mesh.size,
        global_device_count=mesh.size,
        num_sc_per_device=self.num_sc_per_device,
        sharding_strategy=self.table_sharding_strategy,
        batch_number=step,
        minibatching_mode=(
            embedding.MinibatchingMode.HOST
            if self.enable_minibatching
            else embedding.MinibatchingMode.DISABLED
        ),
        all_reduce_interface=all_reduce_interface,
        sc_simd_width=self.sc_simd_width,
        hbm_word_size_in_4b=self.hbm_word_size_in_4b,
    )[0]

  def __call__(
      self, embedding_lookup_inputs: EmbeddingLookupInput
  ) -> embedding.Nested[jax.Array]:
    """Computes the embedding activations.

    Args:
      embedding_lookup_inputs: The preprocessed data for embedding lookup.

    Returns:
      The activations structure with the same structure as feature_specs.
    """
    assert self.embedding_table is not None
    activations = _emb_lookup(
        self,
        embedding_lookup_inputs,
        self._ensure_float32(self.embedding_table),
    )
    return self._restore_activations_dtype(activations)

  def _restore_activations_dtype(
      self, activations: embedding.Nested[jax.Array]
  ) -> embedding.Nested[jax.Array]:
    """Restores activations to the original dtype of corresponding tables."""
    if self.embedding_table is None:
      return activations

    def _get_table_dtype(
        feature_spec: embedding_spec.FeatureSpec,
    ) -> np.dtype[Any]:
      table_name = feature_spec.table_spec.name
      if (
          isinstance(self.embedding_table, dict)
          and table_name in self.embedding_table
      ):
        table_vars = self.embedding_table[table_name]
        leaves = jax.tree.leaves(table_vars)
        if leaves:
          return leaves[0].dtype
      leaves = jax.tree.leaves(self.embedding_table)
      return leaves[0].dtype if leaves else np.dtype(np.float32)

    def _cast_feature(
        activation: jax.Array, spec: embedding_spec.FeatureSpec
    ) -> jax.Array:
      dtype = _get_table_dtype(spec)
      return (
          activation.astype(dtype) if activation.dtype != dtype else activation
      )

    return jax.tree.map(_cast_feature, activations, self.feature_specs)

  def _ensure_float32(
      self, table: embedding.Nested[jax.Array]
  ) -> embedding.Nested[jax.Array]:
    """Casts embedding table leaves to float32 if needed.

    SparseCore's tpu_sparse_dense_matmul (and its gradient) primitives strictly
    require float32 inputs. Mixed-precision training frameworks may initialize
    or cast model parameters to bfloat16. Casting here ensures correctness
    regardless of the caller's dtype policy.

    Args:
      table: The embedding table to cast.

    Returns:
      The embedding table with leaves cast to float32.
    """
    return jax.tree.map(
        lambda x: x.astype(np.float32) if x.dtype != np.float32 else x,
        table,
    )

  def apply_gradient(
      self,
      gradients: embedding.Nested[jax.Array],
      embedding_lookup_inputs: EmbeddingLookupInput,
  ) -> Mapping[str, Mapping[str, jax.Array]]:
    """Apply the gradients to the embedding variables.

    Args:
      gradients: The activation gradients.
      embedding_lookup_inputs: The preprocessed data for embedding lookup.

    Returns:
      The updated activation embedding tables.
    """
    assert self.embedding_table is not None
    _, embed_table = _emb_lookup_bwd(
        self,
        (embedding_lookup_inputs, self._ensure_float32(self.embedding_table)),
        self._ensure_float32(gradients),
    )
    embed_table = jax.tree.map(
        lambda updated, orig: (
            updated.astype(orig.dtype)
            if updated.dtype != orig.dtype
            else updated
        ),
        embed_table,
        self.embedding_table,
    )
    path = '/'.join(self.path + (EMBEDDING_PARAM_NAME,))
    return {path: embed_table}


################################################################################
# Define embedding lookup.
################################################################################
@functools.partial(jax.custom_vjp, nondiff_argnums=(0,))
def _emb_lookup(
    embedding_layer: SparseCoreEmbed,
    embedding_lookup_inputs: EmbeddingLookupInput,
    emb_table: Mapping[str, embedding.EmbeddingVariables],
):
  """Performs embedding lookup across SparseCore devices."""

  pt = embedding_layer.embedding_table_partition
  pd = embedding_layer.data_partition
  # tpu_sparse_dense_matmul uses global_device_count to determine per-shard
  # output shapes and MOD table lookups, so the value must equal the actual
  # shard count. With a 1D mesh (the default) mesh.size == num_shards and
  # both are correct. With a multi-axis mesh, however, mesh.size is the total
  # device count across ALL axes while only one axis is used for sharding,
  # causing a mismatch that produces incorrectly-shaped embedding outputs.
  def _matmul(
      inputs: embedding.PreprocessedInput | embedding.SparseDenseMatmulInput,
      table: Mapping[str, embedding.EmbeddingVariables],
  ) -> embedding.Nested[jax.Array]:
    return embedding.tpu_sparse_dense_matmul(
        inputs,
        table,
        embedding_layer.feature_specs,
        global_device_count=embedding_layer.num_shards,
        sharding_strategy=embedding_layer.table_sharding_strategy,
        enable_minibatching=embedding_layer.enable_minibatching,
    )

  return jax.shard_map(
      _matmul,
      mesh=embedding_layer.mesh,
      in_specs=(pd, pt),
      out_specs=pd,
      check_vma=False,
  )(
      embedding_lookup_inputs,
      emb_table,
  )


def _emb_lookup_fwd(
    embedding_layer: SparseCoreEmbed,
    embedding_lookup_inputs: EmbeddingLookupInput,
    emb_table: Mapping[str, embedding.EmbeddingVariables],
):
  return _emb_lookup(
      embedding_layer,
      embedding_lookup_inputs,
      emb_table,
  ), (
      embedding_lookup_inputs,
      emb_table,
  )


def _emb_lookup_bwd(embedding_layer: SparseCoreEmbed, res, gradients):
  """Backward pass for embedding lookup."""
  embedding_lookups, emb_table = res

  pt = embedding_layer.embedding_table_partition
  pd = embedding_layer.data_partition
  emb_table_grads = jax.shard_map(
      functools.partial(
          embedding.tpu_sparse_dense_matmul_grad,
          feature_specs=embedding_layer.feature_specs,
          sharding_strategy=embedding_layer.table_sharding_strategy,
          enable_minibatching=embedding_layer.enable_minibatching,
      ),
      mesh=embedding_layer.mesh,
      in_specs=(pd, pd, pt),
      out_specs=pt,
      check_vma=False,
  )(
      gradients,
      embedding_lookups,
      emb_table,
  )

  # tpu_sparse_dense_matmul_grad returns a general Mapping (usually a dict).
  # It may not be the same type as the embedding table (e.g. FrozenDict).
  # Here we use flatten / unflatten to ensure the types are the same.
  emb_table_grads = jax.tree.unflatten(
      jax.tree.structure(emb_table), jax.tree.leaves(emb_table_grads)
  )

  return (
      None,
      emb_table_grads,
  )


_emb_lookup.defvjp(_emb_lookup_fwd, _emb_lookup_bwd)
