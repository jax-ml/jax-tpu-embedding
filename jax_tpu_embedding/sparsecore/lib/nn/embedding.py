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
"""Embedding layer API for SparseCore.

This file contains functions for embedding lookup and update on SparseCore,
including input preprocessing, forward/backward passes, and embedding table
initialization and stacking.
"""

# Required for PEP 604 types (|) with Sphinx mocked imports.
from __future__ import annotations

import collections
import dataclasses
import functools
import textwrap
from typing import Any, List, Mapping, NamedTuple, Sequence, TypeAlias, TypeVar
import warnings

from absl import logging
import einops
from flax import struct
import jax
import jax.numpy as jnp
from jax.typing import DTypeLike
from jax_tpu_embedding.sparsecore.lib.core import pybind_input_preprocessing
from jax_tpu_embedding.sparsecore.lib.core.primitives import sparse_dense_matmul_activation_unstack
from jax_tpu_embedding.sparsecore.lib.core.primitives import sparse_dense_matmul_csr
from jax_tpu_embedding.sparsecore.lib.core.primitives import sparse_dense_matmul_csr_with_stats
from jax_tpu_embedding.sparsecore.lib.core.primitives import sparse_dense_matmul_gradient_stack
from jax_tpu_embedding.sparsecore.lib.nn import custom_optimizer_lowering
from jax_tpu_embedding.sparsecore.lib.nn import embedding_proto_utils
from jax_tpu_embedding.sparsecore.lib.nn import embedding_spec
from jax_tpu_embedding.sparsecore.lib.nn import slot_shape
from jax_tpu_embedding.sparsecore.lib.nn import table_stacking
from jax_tpu_embedding.sparsecore.utils import utils
import numpy as np

ArrayLike = jnp.ndarray | np.typing.ArrayLike


T: TypeAlias = TypeVar("T")
Nested: TypeAlias = T | Sequence[T] | Mapping[str, T]
LimitsCallable: TypeAlias = table_stacking.LimitsCallable
AllReduceInterface: TypeAlias = pybind_input_preprocessing.AllReduceInterface
get_default_limits = table_stacking.get_default_limits


def _assert_same_structure(a, b, a_name: str = "a", b_name: str = "b"):
  """Asserts that two structures have the same nested structure."""
  a_paths = [path for path, _ in jax.tree_util.tree_leaves_with_path(a)]
  b_paths = [path for path, _ in jax.tree_util.tree_leaves_with_path(b)]
  if a_paths != b_paths:
    raise ValueError(textwrap.dedent(f"""\
        Pytree structures of {a_name} and {b_name} do not match.
        {a_name}: {jax.tree.structure(a)}
        {b_name}: {jax.tree.structure(b)}"""))


class EmbeddingVariablesInitializer(NamedTuple):
  table: embedding_spec.CallableTableInitializer
  slot: tuple[embedding_spec.CallableTableInitializer, ...]


class EmbeddingVariables(NamedTuple):
  table: jax.Array
  slot: tuple[jax.Array, ...]


def _resolve_scalar_minibatches(
    val: np.ndarray | jax.ShapeDtypeStruct,
) -> np.ndarray | jax.ShapeDtypeStruct:
  """Resolves a 1D num_minibatches array or shape spec to its 0D scalar equivalent."""
  if val.ndim == 1:
    if isinstance(val, jax.ShapeDtypeStruct):
      return jax.ShapeDtypeStruct((), val.dtype, sharding=val.sharding)
    return val[0]
  return val


class SparseDenseMatmulInput(NamedTuple):
  """The result of preprocessing sparse dense matmul input."""

  lhs_row_pointers: Mapping[str, np.ndarray]
  lhs_embedding_ids: Mapping[str, np.ndarray]
  lhs_sample_ids: Mapping[str, np.ndarray]
  lhs_gains: Mapping[str, np.ndarray]


@struct.dataclass
class SparseDenseMatmulInputStats:
  """The stats of preprocessing sparse dense matmul input.

  Multiple values indicate per-partition or per-SparseCore values, whereas a
  single scalar value is used when maximums across partitions or SparseCores
  are taken.

  Example:
    Computation for 2 SparseCores (``num_sc = 2``, ``SC0`` and ``SC1``),
    batch size 2 (Sample 0 on ``SC0``, Sample 1 on ``SC1``), and buffer
    counts aligned to 32 bytes/8 elements:

    **1. Input samples**

    * Sample 0 (source ``SC0``): ``[0, 0, 0, 2, 4, 1]``
    * Sample 1 (source ``SC1``): ``[1, 1, 1, 3, 3, 5, 5, 7, 7, 0]``

    **2. Partition by destination SC** (``id % 2``)

    * From ``SC0``: Partition 0 gets 5 IDs (3 unique); Partition 1 gets
      1 ID (1 unique).
    * From ``SC1``: Partition 0 gets 1 ID (1 unique); Partition 1 gets
      9 IDs (4 unique).

    **3. Computed stats** (element-wise max across source SCs; all return
    different values)

    * ``max_ids_per_partition`` = ``[5, 9]`` (scalar max = 9).
    * ``max_unique_ids_per_partition`` = ``[3, 4]`` (scalar max = 4).
    * ``required_buffer_size_per_sc`` = ``[16, 24]`` (scalar max = 24),
      computed by summing partition ID counts aligned to 8 elements
      for each source SC (``SC0``: 8 + 8 = 16; ``SC1``: 8 + 16 = 24).
  """

  max_ids_per_partition: dict[str, np.ndarray] = dataclasses.field(
      metadata={"suffix": "_max_ids"}
  )
  """Mapping of table name to maximum total IDs per partition."""
  max_unique_ids_per_partition: dict[str, np.ndarray] = dataclasses.field(
      metadata={"suffix": "_max_unique_ids"}
  )
  """Mapping of table name to maximum unique IDs per partition."""
  required_buffer_size_per_sc: dict[str, np.ndarray] = dataclasses.field(
      metadata={"suffix": "_required_buffer_size"}, default_factory=dict
  )
  """Mapping of table name to required CSR COO buffer size per SparseCore."""
  id_drop_counters: dict[str, int] = dataclasses.field(
      metadata={"suffix": "_id_drop_counters"}, default_factory=dict
  )
  """Mapping of table name to total dropped ID count."""

  @classmethod
  def from_cc(
      cls, stats: pybind_input_preprocessing.SparseDenseMatmulInputStats
  ) -> "SparseDenseMatmulInputStats":
    return cls(
        max_ids_per_partition=stats.max_ids_per_partition,
        max_unique_ids_per_partition=stats.max_unique_ids_per_partition,
        required_buffer_size_per_sc=stats.required_buffer_sizes,
        id_drop_counters=stats.dropped_id_count,
    )

  def get_required_buffer_size_per_device(
      self, table_name: str, num_sc_per_device: int | None = None
  ) -> int | None:
    """Returns the required buffer size per device for a table."""
    if table_name not in self.required_buffer_size_per_sc:
      return None
    val = self.required_buffer_size_per_sc[table_name]
    num_sc = num_sc_per_device or np.size(val)
    return int(np.max(val) * num_sc)

  def set_required_buffer_size_per_device(
      self,
      table_name: str,
      required_buffer_size_per_device: int,
      num_sc_per_device: int | None = None,
  ) -> None:
    """Sets the required buffer size per device for a table."""
    val = self.required_buffer_size_per_sc.get(table_name)
    num_sc = num_sc_per_device or (np.size(val) if val is not None else 0)
    if not num_sc:
      raise ValueError(
          "num_sc_per_device must be provided if the table is not present."
      )
    # FWIW, only a single value should suffice, since this will mostly be used
    # to take a maximum, but for consistency, it might be better to retain the
    # same length.
    self.required_buffer_size_per_sc[table_name] = np.full(
        num_sc, required_buffer_size_per_device / num_sc
    )


class PreprocessedInput(struct.PyTreeNode):
  """The result of preprocessing input for sparse dense matmul.

  Attributes:
    sparse_dense_matmul_input: The sparse dense matmul input.
    num_minibatches: The number of minibatches.

  Properties:
    lhs_row_pointers: The row pointers of the sparse matrix.
    lhs_embedding_ids: The embedding ids of the sparse matrix.
    lhs_sample_ids: The sample ids of the sparse matrix.
    lhs_gains: The gains of the sparse matrix.
  """

  sparse_dense_matmul_input: SparseDenseMatmulInput
  num_minibatches: np.ndarray = struct.field(
      default_factory=lambda: np.array(1)
  )

  # Backward compatibility properties and functions. This class acts as a
  # drop-in replacement for SparseDenseMatmulInput.
  @property
  def lhs_row_pointers(self) -> Mapping[str, np.ndarray]:
    return self.sparse_dense_matmul_input.lhs_row_pointers

  @property
  def lhs_embedding_ids(self) -> Mapping[str, np.ndarray]:
    return self.sparse_dense_matmul_input.lhs_embedding_ids

  @property
  def lhs_sample_ids(self) -> Mapping[str, np.ndarray]:
    return self.sparse_dense_matmul_input.lhs_sample_ids

  @property
  def lhs_gains(self) -> Mapping[str, np.ndarray]:
    return self.sparse_dense_matmul_input.lhs_gains

  def __iter__(self):
    warnings.warn(
        "Please use attributed lookup on sparse_dense_matmul_input attribute.",
        DeprecationWarning,
    )
    return iter(self.sparse_dense_matmul_input)


# TODO: b/346873239 - Add more checks for the feature specs to ensure all the
# fields are valid.
def _verify_feature_specs(
    feature_specs: Nested[embedding_spec.FeatureSpec],
) -> None:
  """Ensures all the fields in the feature specs are correctly defined."""
  visited_feature_names = set()
  for feature_spec in jax.tree.leaves(feature_specs):
    if feature_spec.name in visited_feature_names:
      raise ValueError(f"Feature spec {feature_spec.name} is already defined.")
    visited_feature_names.add(feature_spec.name)


# TODO: b/346873239 - Add more checks for the table specs.
def _verify_table_specs(table_specs: Nested[embedding_spec.TableSpec]) -> None:
  """Ensures all the fields in the table specs are correctly defined."""
  visited_table_names = set()
  for table_spec in jax.tree.leaves(table_specs):
    if table_spec.name in visited_table_names:
      raise ValueError(f"Table spec {table_spec.name} is already defined.")
    visited_table_names.add(table_spec.name)


def _get_num_sc_per_device(num_sc_per_device: int | None) -> int:
  """Get the number of sparse cores per device.

  Args:
    num_sc_per_device: The number of sparse cores per device. If `None`, it will
      be set to the number of sparse cores on the current host machine. A device
      may use only a subset of its sparse cores for embeddings.

  Returns:
    The number of sparse cores per device.

  Raises:
    ValueError: If the given number of sparse cores per device is invalid.
  """
  if num_sc_per_device is None:
    return utils.num_sparsecores_per_device()
  elif not utils.is_valid_num_sparsecores_per_device(num_sc_per_device):
    raise ValueError(f"Invalid num_sc_per_device: {num_sc_per_device}")
  return num_sc_per_device


def _get_sc_simd_width(sc_simd_width: int | None) -> int:
  """Get the SparseCore SIMD width per device.

  Args:
    sc_simd_width: The SparseCore SIMD width. If `None`, it will be set to the
      SparseCore SIMD width on the current host machine.

  Returns:
    The SparseCore SIMD width.

  Raises:
    ValueError: If the given SparseCore SIMD width is invalid.
  """
  if sc_simd_width is not None:
    if not utils.is_valid_sparsecore_simd_width(sc_simd_width):
      raise ValueError(f"Invalid sc_simd_width: {sc_simd_width}")
    return sc_simd_width
  try:
    return utils.sparsecore_simd_width()
  except (ValueError, IndexError):
    # When running in non-TPU CPU test environments where no physical TPU device
    # is available, fallback to 8 (standard for TPU v5p and TPU v6e).
    return 8


def _get_hbm_word_size_in_4b(hbm_word_size_in_4b: int | None) -> int:
  """Get the HBM word size in 4-byte words per device.

  Args:
    hbm_word_size_in_4b: The HBM word size in 4-byte words. If `None`, it will
      be set to the HBM word size in 4-byte words on the current host machine.

  Returns:
    The HBM word size in 4-byte words.

  Raises:
    ValueError: If the given HBM word size in 4-byte words is invalid.
  """
  if hbm_word_size_in_4b is not None:
    if not utils.is_valid_hbm_word_size_in_4b(hbm_word_size_in_4b):
      raise ValueError(f"Invalid hbm_word_size_in_4b: {hbm_word_size_in_4b}")
    return hbm_word_size_in_4b
  try:
    return utils.hbm_word_size_in_4b()
  except (ValueError, IndexError):
    return 8


def get_table_specs(
    feature_specs: Nested[embedding_spec.FeatureSpec],
) -> Mapping[str, embedding_spec.TableSpec]:
  """Get the flattened table specs from the feature specs.

  Multiple feature specs can share the same table spec.

  Args:
    feature_specs: A collection of feature specs.

  Returns:
    A map from table names to table specs. These table specs are the feature
    specs pointing to. These table specs are not the stacked table specs.

  Raises:
    ValueError: if there is duplicate table/feature name.
  """
  _verify_feature_specs(feature_specs)
  table_specs = {
      feature_spec.table_spec.name: feature_spec.table_spec
      for feature_spec in jax.tree.leaves(feature_specs)
  }
  _verify_table_specs(table_specs)
  return table_specs


def get_stacked_table_specs(
    feature_specs: Nested[embedding_spec.FeatureSpec],
) -> Mapping[str, embedding_spec.StackedTableSpec]:
  """Get the flattened stacked table specs from the feature specs.

  Stacked table specs are stacked representation of the table specs. Multiple
  feature specs can share the same stacked table spec.

  Args:
    feature_specs: A collection of feature specs.

  Returns:
    A map from stacked table names to their specs. These table specs are the
    top-most table specs each feature spec pointing to.

  Raises:
    ValueError: if there is duplicate table/feature name.
  """
  _verify_feature_specs(feature_specs)
  if any(
      not feature_spec.table_spec.is_stacked()
      for feature_spec in jax.tree.leaves(feature_specs)
  ):
    raise ValueError(
        "embedding.prepare_feature_specs_for_training was not called"
    )
  stacked_table_specs: list[embedding_spec.StackedTableSpec] = [
      feature_spec.table_spec.stacked_table_spec
      for feature_spec in jax.tree.leaves(feature_specs)
  ]
  return {
      stacked_table_spec.stack_name: stacked_table_spec
      for stacked_table_spec in stacked_table_specs
  }


# TODO(b/376860403): Move this to preprocessing/forward/backward pass ops.
def prepare_feature_specs_for_training(
    feature_specs: Nested[embedding_spec.FeatureSpec],
    global_device_count: int,
    num_sc_per_device: int | None = None,
) -> None:
  """Prepares the feature specs for training by populating missing fields.

  Checks that all the feature specs and corresponding table specs are
  populated correctly for training. This is a no-op if all the tables are
  already stacked. For any unstacked tables, this will populate the stacked
  table spec field. The feature specs are updated in place.

  Args:
    feature_specs: Input feature specs.
    global_device_count: The number of global devices (chips). Typically
      `mesh.size`.
    num_sc_per_device: The number of sparse cores per device. If `None`, it will
      be set to the number of sparse cores on the current host machine.

  Raises:
    ValueError: If there is duplicate table/feature name or if there is
      invalid table stacking.
  """
  num_sc_per_device = _get_num_sc_per_device(num_sc_per_device)
  not_stacked = [
      feature
      for feature in jax.tree.leaves(feature_specs)
      if not feature.table_spec.is_stacked()
  ]
  # Amongst the not explicitly stacked features, collect the ones that point
  # to same table.
  not_stacked_tables = collections.defaultdict(list)
  for feature in not_stacked:
    not_stacked_tables[feature.table_spec.name].append(feature)

  feature_to_row_offset = {}
  for table_name, features in not_stacked_tables.items():
    if len(features) > 1:
      logging.info(
          "Will stack the following features for table %s: %s",
          table_name,
          [feature.name for feature in features],
      )
    row_offset = 0
    features.sort(key=lambda f: f.name)
    for feature in features:
      feature_to_row_offset[feature.name] = row_offset
      row_offset += np.prod(feature.output_shape[:-1])

  def _populate_stacking_info_in_features(
      feature: embedding_spec.FeatureSpec,
  ) -> None:
    """Updates the feature spec with stacking info populated."""
    if feature not in not_stacked:
      return
    # Stacked table spec is not populated. Check that the table setting in stack
    # relects that the table is not stacked.
    if (
        feature.table_spec.setting_in_stack is not None
        and feature.table_spec.setting_in_stack.stack_name
        != feature.table_spec.name
    ):
      raise ValueError(
          f"Invalid stacking. Table {feature.table_spec.name} does not have"
          " StackedTableSpec populated, but"
          " feature.table_spec.setting_in_stack.stack_name"
          f" ({feature.table_spec.setting_in_stack.stack_name}) is not"
          f" {feature.table_spec.name}."
      )
    table_to_padded_dim, tables_to_padded_vocab_size = (
        table_stacking.round_up_dim_and_vocab_size(
            {feature.table_spec.name: feature.table_spec},
            num_sc_per_device * global_device_count,
        )
    )
    total_sample_count = sum(
        np.prod(f.output_shape[:-1])
        for f in not_stacked_tables[feature.table_spec.name]
    )

    feature.table_spec.setting_in_stack = embedding_spec.TableSettingInStack(
        stack_name=feature.table_spec.name,
        padded_embedding_dim=table_to_padded_dim[feature.table_spec.name],
        padded_vocab_size=tables_to_padded_vocab_size[feature.table_spec.name],
        row_offset_in_shard=0,
        shard_rotation=0,
    )
    feature.table_spec.stacked_table_spec = embedding_spec.StackedTableSpec(
        stack_name=feature.table_spec.name,
        stack_vocab_size=tables_to_padded_vocab_size[feature.table_spec.name],
        stack_embedding_dim=table_to_padded_dim[feature.table_spec.name],
        optimizer=feature.table_spec.optimizer,
        combiner=feature.table_spec.combiner,
        total_sample_count=total_sample_count,
        max_ids_per_partition=feature.table_spec.max_ids_per_partition,
        max_unique_ids_per_partition=feature.table_spec.max_unique_ids_per_partition,
        suggested_coo_buffer_size_per_device=feature.table_spec.suggested_coo_buffer_size_per_device,
        quantization_config=feature.table_spec.quantization_config,
    )
    feature.id_transformation = embedding_spec.FeatureIdTransformation(
        row_offset=feature_to_row_offset.get(feature.name, 0),
        col_offset=0,
        col_shift=0,
    )
    logging.info(
        "Populated feature spec for %s with: %s",
        feature.name,
        feature,
    )

  for feature in jax.tree.leaves(feature_specs):
    _populate_stacking_info_in_features(feature)


def auto_stack_tables(
    feature_specs: Nested[embedding_spec.FeatureSpec],
    global_device_count: int,
    num_sc_per_device: int | None = None,
    stack_to_max_ids_per_partition: LimitsCallable = get_default_limits,
    stack_to_max_unique_ids_per_partition: LimitsCallable = get_default_limits,
    use_short_stack_names: bool = True,
    *,
    activation_mem_bytes_limit: int | None = None,
) -> None:
  """Computes the stacked tables based on the feature specs.

  Args:
    feature_specs: A collection of feature specs.
    global_device_count: The number of global devices (chips). Typically
      `mesh.size`.
    num_sc_per_device: The number of sparse cores per device. If `None`, it will
      be set to the number of sparse cores on the current host machine.
    stack_to_max_ids_per_partition: Override the max_ids_per_partition for each
      stack.
    stack_to_max_unique_ids_per_partition: Override the
      max_unique_ids_per_partition for each stack.
    use_short_stack_names: If true, use the short stack names.
    activation_mem_bytes_limit: Optional limit on activation memory bytes used
      during table stacking.

  Returns:
    None. The feature specs are updated with stacking information.
  """
  num_sc_per_device = _get_num_sc_per_device(num_sc_per_device)
  table_stacking.auto_stack_tables(
      feature_specs,
      global_device_count=global_device_count,
      num_sc_per_device=num_sc_per_device,
      stack_to_max_ids_per_partition=stack_to_max_ids_per_partition,
      stack_to_max_unique_ids_per_partition=stack_to_max_unique_ids_per_partition,
      use_short_stack_names=use_short_stack_names,
      activation_mem_bytes_limit=activation_mem_bytes_limit,
  )


MinibatchingMode = pybind_input_preprocessing.MinibatchingMode


def compute_row_pointers_size_per_device(
    *,
    global_device_count: int,
    num_sc_per_device: int | None = None,
    sc_simd_width: int | None = None,
    hbm_word_size_in_4b: int | None = None,
    minibatching_mode: MinibatchingMode | str = MinibatchingMode.DISABLED,
) -> int:
  """Computes the required row pointers buffer size per device."""
  resolved_num_sc_per_device = _get_num_sc_per_device(num_sc_per_device)
  resolved_sc_simd_width = _get_sc_simd_width(sc_simd_width)
  resolved_hbm_word_size_in_4b = _get_hbm_word_size_in_4b(hbm_word_size_in_4b)
  resolved_mode = minibatching_mode_to_enum(minibatching_mode)
  return pybind_input_preprocessing.compute_row_pointers_size_per_device(
      global_device_count=global_device_count,
      num_sc_per_device=resolved_num_sc_per_device,
      sc_simd_width=resolved_sc_simd_width,
      hbm_word_size_in_4b=resolved_hbm_word_size_in_4b,
      minibatching_mode=resolved_mode,
  )


def compute_theoretical_max_coo_buffer_size(
    max_ids_per_partition: int,
    global_device_count: int,
    num_sc_per_device: int | None = None,
    hbm_word_size_in_4b: int | None = None,
    minibatching_mode: MinibatchingMode | str = MinibatchingMode.DISABLED,
) -> int:
  """Computes the theoretical max COO buffer size per device."""
  resolved_num_sc_per_device = _get_num_sc_per_device(num_sc_per_device)
  resolved_hbm_word_size_in_4b = _get_hbm_word_size_in_4b(hbm_word_size_in_4b)
  resolved_mode = minibatching_mode_to_enum(minibatching_mode)
  return pybind_input_preprocessing.compute_theoretical_max_coo_buffer_size(
      max_ids_per_partition=max_ids_per_partition,
      global_device_count=global_device_count,
      num_sc_per_device=resolved_num_sc_per_device,
      hbm_word_size_in_4b=resolved_hbm_word_size_in_4b,
      minibatching_mode=resolved_mode,
  )


def compute_coo_buffer_size_per_device(
    feature_specs: Nested[embedding_spec.FeatureSpec],
    global_device_count: int,
    num_sc_per_device: int | None = None,
    hbm_word_size_in_4b: int | None = None,
    minibatching_mode: MinibatchingMode | str = MinibatchingMode.DISABLED,
) -> dict[str, int]:
  """Computes the required COO buffer size per device.

  Args:
    feature_specs: A Nested (e.g., list, dict etc.) of FeatureSpec.
    global_device_count: The number of global devices (chips). Typically
      `mesh.size`.
    num_sc_per_device: The number of sparse cores per device. If `None`, it will
      be set to the number of sparse cores on the current host machine.
    hbm_word_size_in_4b: The HBM word size in 4-byte words. If `None`, it will
      be set to the HBM word size in 4-byte words on the current host machine.
    minibatching_mode: The minibatching mode (`MinibatchingMode` enum or string:
      "DISABLED", "HOST", "DEVICE").

  Returns:
    A dictionary mapping stacked table names to their required COO buffer size
    per device.
  """
  resolved_num_sc_per_device = _get_num_sc_per_device(num_sc_per_device)
  resolved_hbm_word_size_in_4b = _get_hbm_word_size_in_4b(hbm_word_size_in_4b)
  resolved_mode = minibatching_mode_to_enum(minibatching_mode)
  # TODO: b/491557196 - Evaluate if passing deconstructed feature specs (e.g.,
  # max_ids_per_partition, suggested_buffer_size) to the pybind boundary is
  # better than passing the full FeatureSpec objects, similar to what we do for
  # compute_theoretical_max_coo_buffer_size.
  return pybind_input_preprocessing.compute_coo_buffer_size_per_device(
      feature_specs=jax.tree.leaves(feature_specs),
      global_device_count=global_device_count,
      num_sc_per_device=resolved_num_sc_per_device,
      hbm_word_size_in_4b=resolved_hbm_word_size_in_4b,
      minibatching_mode=resolved_mode,
  )


def minibatching_mode_to_enum(
    minibatching_mode: MinibatchingMode | str | None,
) -> MinibatchingMode:
  """Resolves minibatching mode from enum or string."""
  if minibatching_mode is None:
    return MinibatchingMode.DISABLED
  if isinstance(minibatching_mode, str):
    try:
      return getattr(MinibatchingMode, minibatching_mode.upper())
    except AttributeError as exc:
      raise ValueError(
          f"Unsupported minibatching mode: {minibatching_mode}. Supported modes"
          " are: DISABLED, HOST, DEVICE."
      ) from exc
  if isinstance(minibatching_mode, MinibatchingMode):
    return minibatching_mode
  raise ValueError(
      f"Unsupported minibatching mode type: {type(minibatching_mode)}."
  )


def sharding_strategy_to_enum(
    sharding_strategy: str,
) -> pybind_input_preprocessing.ShardingStrategy:
  """Converts the sharding strategy string to the enum."""
  if sharding_strategy.upper() == "MOD":
    return pybind_input_preprocessing.ShardingStrategy.MOD
  else:
    raise ValueError(
        f"Unsupported sharding strategy: {sharding_strategy}. Only MOD is"
        " supported."
    )


def get_all_reduce_interface(
    peer_addresses: Sequence[str],
    minibatching_port: int,
    host_id: int | None = None,
    host_count: int | None = None,
) -> pybind_input_preprocessing.AllReduceInterface:
  """Gets an AllReduceInterface for inter-process communication.

  Args:
    peer_addresses: A sequence of addresses for other participating processes.
      These should be in a format compatible with gRPC channel creation, such as
      "host:port", "ipv4:port", or "[ipv6]:port".
    minibatching_port: The port number to be used for minibatching
      communication.
    host_id: The current host's index. If `None`, it will be set to
      `jax.process_index()`.
    host_count: The total number of hosts. If `None`, it will be set to
      `jax.process_count()`.

  Returns:
    An instance of `pybind_input_preprocessing.AllReduceInterface`.
  """
  return pybind_input_preprocessing.MinibatchingNode(
      jax.process_index() if host_id is None else host_id,
      jax.process_count() if host_count is None else host_count,
      list(peer_addresses),
      minibatching_port,
  ).get_all_reduce_interface()


def preprocess_sparse_dense_matmul_input(
    features: Nested[ArrayLike],
    features_weights: Nested[ArrayLike] | None,
    feature_specs: Nested[embedding_spec.FeatureSpec],
    local_device_count: int,
    global_device_count: int,
    *,
    num_sc_per_device: int | None = None,
    sc_simd_width: int | None = None,
    hbm_word_size_in_4b: int | None = None,
    sharding_strategy: str = "MOD",
    has_leading_dimension: bool = False,
    allow_id_dropping: bool = False,
    batch_number: int = 0,
    minibatching_mode: MinibatchingMode | str = MinibatchingMode.DISABLED,
    all_reduce_interface: (
        pybind_input_preprocessing.AllReduceInterface | None
    ) = None,
) -> tuple[PreprocessedInput, SparseDenseMatmulInputStats]:
  """Preprocesses the input for sparse dense matmul.

  Args:
    features: The input features for the current process. The features are
      expected to be Nested type (defined above). Concretely each leaf node
      should be either a 2D int32 or int64 numpy array with contiguous rows
      (e.g., C-contiguous) or a 1D list or numpy array of 1D int32 or int64
      numpy arrays with dtype object (in the ragged tensor case). Global
      vocabulary sizes may exceed int32 as long as each SparseCore shard's
      vocabulary size is less than `2**31`.
    features_weights: The input feature weights. The structure must be identical
      to the features, and dense 2D weight arrays must also have contiguous
      rows. If None, uniform weights (1.0) are assumed for all features.
    feature_specs: The feature specs. This needs to have the same structure as
      features and features_weights (e.g., if one of them is a mapping then all
      of them are).
    local_device_count: The number of local devices (chips). Typically
      `mesh.local_mesh.size`.
    global_device_count: The number of global devices (chips). Typically
      `mesh.size`.
    num_sc_per_device: The number of sparse cores per device. If `None`, it will
      be set to the number of sparse cores on the current host machine.
    sc_simd_width: The SparseCore SIMD width. If `None`, it will be set to the
      SparseCore SIMD width on the current host machine.
    hbm_word_size_in_4b: The HBM word size in 4-byte words. If `None`, it will
      be set to the HBM word size in 4-byte words on the current host machine.
    sharding_strategy: The sharding strategy (e.g., MOD)
    has_leading_dimension: If set to True, then the first dimension of the
      output will be the number of local devices. This is useful when using the
      output in jax.pmap. If set to False, then the first dimension of the
      output will be the number of local devices * the static buffer size. This
      is useful when using the output in jax.jit. In conclusion, Set it to True
      if using jax.pmap and set it to False if using jax.jit.
    allow_id_dropping: If set to True, then ids will be dropped if they exceed
      the max_ids_per_partition or max_unique_ids_per_partition limits.
    batch_number: The batch number.
    minibatching_mode: The minibatching mode (`MinibatchingMode` enum or string:
      "DISABLED", "HOST", "DEVICE").
    all_reduce_interface: Interface to communicate between multiple hosts. This
      can be generated using the `get_all_reduce_interface` function. Not
      required for single-host or device minibatching.

  Returns:
    A tuple of PreprocessResults and SparseDenseMatmulInputStats (see
    :class:`SparseDenseMatmulInputStats` for details on how statistics are
    computed from input samples).
  """
  resolved_minibatching_mode = minibatching_mode_to_enum(minibatching_mode)
  num_sc_per_device = _get_num_sc_per_device(num_sc_per_device)
  sc_simd_width = _get_sc_simd_width(sc_simd_width)
  hbm_word_size_in_4b = _get_hbm_word_size_in_4b(hbm_word_size_in_4b)
  _assert_same_structure(features, feature_specs, "features", "feature_specs")
  if features_weights is not None:
    _assert_same_structure(
        features_weights, feature_specs, "features_weights", "feature_specs"
    )

  if (
      resolved_minibatching_mode == MinibatchingMode.HOST
      and all_reduce_interface is None
      and local_device_count < global_device_count
  ):
    raise ValueError(
        "all_reduce_interface must be provided when minibatching is enabled for"
        " multi-host."
    )

  *csr_inputs, num_minibatches, stats = (
      pybind_input_preprocessing.preprocess_sparse_dense_matmul_input(
          jax.tree.leaves(features),
          jax.tree.leaves(features_weights) if features_weights else None,
          jax.tree.leaves(feature_specs),
          local_device_count,
          global_device_count,
          num_sc_per_device=num_sc_per_device,
          sc_simd_width=sc_simd_width,
          hbm_word_size_in_4b=hbm_word_size_in_4b,
          sharding_strategy=sharding_strategy_to_enum(sharding_strategy),
          has_leading_dimension=has_leading_dimension,
          allow_id_dropping=allow_id_dropping,
          batch_number=batch_number,
          minibatching_mode=resolved_minibatching_mode,
          all_reduce_interface=all_reduce_interface,
      )
  )

  minibatches_arr = np.full(local_device_count, num_minibatches)
  if has_leading_dimension:
    minibatches_arr = minibatches_arr.reshape(local_device_count, 1)

  return (
      PreprocessedInput(SparseDenseMatmulInput(*csr_inputs), minibatches_arr),
      SparseDenseMatmulInputStats.from_cc(stats),
  )


def preprocess_sparse_dense_matmul_input_from_sparse_tensor(
    indices: Nested[ArrayLike],
    values: Nested[ArrayLike],
    dense_shapes: Nested[ArrayLike],
    feature_specs: Nested[embedding_spec.FeatureSpec],
    local_device_count: int,
    global_device_count: int,
    *,
    num_sc_per_device: int | None = None,
    sc_simd_width: int | None = None,
    hbm_word_size_in_4b: int | None = None,
    sharding_strategy: str = "MOD",
    has_leading_dimension: bool = False,
    allow_id_dropping: bool = False,
    batch_number: int = 0,
    minibatching_mode: MinibatchingMode | str = MinibatchingMode.DISABLED,
    all_reduce_interface: (
        pybind_input_preprocessing.AllReduceInterface | None
    ) = None,
) -> tuple[PreprocessedInput, SparseDenseMatmulInputStats]:
  """Preprocesses the input for sparse dense matmul.

  Note:
    This function assumes that the `values` tensors contain embedding IDs and
    must be of integer type. Custom weights are not supported with this input
    format; uniform weights (1.0) are assumed for all embedding IDs. If you need
    to provide custom weights, use `preprocess_sparse_dense_matmul_input`
    instead.

  Args:
    indices: A nested structure of 2-D int64 tensors, where each tensor has
      shape [N, ndims]. It represents the indices of non-zero elements in a
      sparse tensor, with elements being zero-indexed, and must be sorted in
      row-major order with strictly increasing column indices within each row
      (e.g., after `tf.sparse.reorder`). For instance, `indices=[[1,3], [2,4]]`
      indicates that elements at [1,3] and [2,4] have non-zero values.
    values: A nested structure of 1-D int32 or int64 tensors, each with shape
      [N], representing the embedding IDs corresponding to `indices`. Global
      vocabulary sizes may exceed int32 as long as each SparseCore shard's
      vocabulary size is less than `2**31`. For example, with `indices=[[1,3],
      [2,4]]`, `values=[18, 3]` means the embedding ID at [1,3] is 18 and at
      [2,4] is 3.
    dense_shapes: A nested structure of 2-element 1-D int64 tensors, defining
      the dense shape of the sparse tensor. It specifies the number of elements
      in each dimension. For example, `dense_shape=[3,6]` represents a 3x6
      tensor.
    feature_specs: The feature specs. This needs to have the same structure as
      indices, values and dense_shapes (e.g., if one of them is a mapping then
      all of them are).
    local_device_count: The number of local devices (chips). Typically
      `mesh.local_mesh.size`.
    global_device_count: The number of global devices (chips). Typically
      `mesh.size`.
    num_sc_per_device: The number of sparse cores per device. If `None`, it will
      be set to the number of sparse cores on the current host machine.
    sc_simd_width: The SparseCore SIMD width. If `None`, it will be set to the
      SparseCore SIMD width on the current host machine.
    hbm_word_size_in_4b: The HBM word size in 4-byte words. If `None`, it will
      be set to the HBM word size in 4-byte words on the current host machine.
    sharding_strategy: The sharding strategy (e.g., MOD)
    has_leading_dimension: If set to True, then the first dimension of the
      output will be the number of local devices. This is useful when using the
      output in jax.pmap. If set to False, then the first dimension of the
      output will be the number of local devices * the static buffer size. This
      is useful when using the output in jax.jit. In conclusion, Set it to True
      if using jax.pmap and set it to False if using jax.jit.
    allow_id_dropping: If set to True, then ids will be dropped if they exceed
      the max_ids_per_partition or max_unique_ids_per_partition limits.
    batch_number: The batch number.
    minibatching_mode: The minibatching mode (`MinibatchingMode` enum or string:
      "DISABLED", "HOST", "DEVICE").
    all_reduce_interface: Interface to communicate between multiple hosts. This
      can be generated using the `get_all_reduce_interface` function. Not
      required for single-host or device minibatching.

  Returns:
    A tuple of PreprocessResults and SparseDenseMatmulInputStats.
  """
  resolved_minibatching_mode = minibatching_mode_to_enum(minibatching_mode)
  num_sc_per_device = _get_num_sc_per_device(num_sc_per_device)
  sc_simd_width = _get_sc_simd_width(sc_simd_width)
  hbm_word_size_in_4b = _get_hbm_word_size_in_4b(hbm_word_size_in_4b)
  _assert_same_structure(indices, feature_specs, "indices", "feature_specs")
  _assert_same_structure(values, feature_specs, "values", "feature_specs")
  _assert_same_structure(
      dense_shapes, feature_specs, "dense_shapes", "feature_specs"
  )

  if (
      resolved_minibatching_mode == MinibatchingMode.HOST
      and all_reduce_interface is None
      and local_device_count < global_device_count
  ):
    raise ValueError(
        "all_reduce_interface must be provided when minibatching is enabled for"
        " multi-host."
    )

  *csr_inputs, num_minibatches, stats = (
      pybind_input_preprocessing.preprocess_sparse_dense_matmul_sparse_coo_input(
          jax.tree.leaves(indices),
          jax.tree.leaves(values),
          jax.tree.leaves(dense_shapes),
          jax.tree.leaves(feature_specs),
          local_device_count,
          global_device_count,
          num_sc_per_device=num_sc_per_device,
          sc_simd_width=sc_simd_width,
          hbm_word_size_in_4b=hbm_word_size_in_4b,
          sharding_strategy=sharding_strategy_to_enum(sharding_strategy),
          has_leading_dimension=has_leading_dimension,
          allow_id_dropping=allow_id_dropping,
          batch_number=batch_number,
          minibatching_mode=resolved_minibatching_mode,
          all_reduce_interface=all_reduce_interface,
      )
  )

  minibatches_arr = np.full(local_device_count, num_minibatches, dtype=np.int32)
  if has_leading_dimension:
    minibatches_arr = minibatches_arr.reshape(local_device_count, 1)

  return (
      PreprocessedInput(SparseDenseMatmulInput(*csr_inputs), minibatches_arr),
      SparseDenseMatmulInputStats.from_cc(stats),
  )


def eval_preprocess_sparse_dense_matmul_input_shape(
    feature_specs: Nested[embedding_spec.FeatureSpec],
    local_device_count: int,
    global_device_count: int,
    *,
    num_sc_per_device: int | None = None,
    sc_simd_width: int | None = None,
    hbm_word_size_in_4b: int | None = None,
    has_leading_dimension: bool = False,
    minibatching_mode: MinibatchingMode | str = MinibatchingMode.DISABLED,
) -> PreprocessedInput:
  """Evaluates the shape and dtype of the preprocessed input.

  This is similar to `jax.eval_shape` but specialized for sparse dense matmul
  preprocessing. It computes the output shapes statically based on the feature
  specs and buffer sizes without requiring the actual input tensors.

  Args:
    feature_specs: A Nested (e.g., list, dict etc.) of FeatureSpec.
    local_device_count: The number of local devices (chips).
    global_device_count: The number of global devices (chips).
    num_sc_per_device: The number of sparse cores per device.
    sc_simd_width: The SparseCore SIMD width.
    hbm_word_size_in_4b: The HBM word size in 4-byte words.
    has_leading_dimension: Whether the output has a leading dimension for local
      devices.
    minibatching_mode: The minibatching mode (`MinibatchingMode` enum or string:
      "DISABLED", "HOST", "DEVICE").

  Returns:
    A PreprocessedInput object containing jax.ShapeDtypeStructs.
  """
  resolved_mode = minibatching_mode_to_enum(minibatching_mode)
  coo_buffer_sizes = compute_coo_buffer_size_per_device(
      feature_specs,
      global_device_count,
      num_sc_per_device=num_sc_per_device,
      hbm_word_size_in_4b=hbm_word_size_in_4b,
      minibatching_mode=resolved_mode,
  )

  row_pointers_size = compute_row_pointers_size_per_device(
      global_device_count=global_device_count,
      num_sc_per_device=num_sc_per_device,
      sc_simd_width=sc_simd_width,
      hbm_word_size_in_4b=hbm_word_size_in_4b,
      minibatching_mode=resolved_mode,
  )

  def _make_shape_dtype_struct(
      size: int, dtype: DTypeLike
  ) -> jax.ShapeDtypeStruct:
    return jax.ShapeDtypeStruct((local_device_count * size,), dtype)

  lhs_row_pointers = {
      stack_name: _make_shape_dtype_struct(row_pointers_size, jnp.int32)
      for stack_name in coo_buffer_sizes
  }
  lhs_embedding_ids = {
      stack_name: _make_shape_dtype_struct(size, jnp.int32)
      for stack_name, size in coo_buffer_sizes.items()
  }
  lhs_sample_ids = {
      stack_name: _make_shape_dtype_struct(size, jnp.int32)
      for stack_name, size in coo_buffer_sizes.items()
  }
  lhs_gains = {
      stack_name: _make_shape_dtype_struct(size, jnp.float32)
      for stack_name, size in coo_buffer_sizes.items()
  }

  if has_leading_dimension:
    num_minibatches = jax.ShapeDtypeStruct((local_device_count, 1), jnp.int32)
  else:
    num_minibatches = jax.ShapeDtypeStruct((local_device_count,), jnp.int32)

  # NOTE: We reuse the type here instead of re-defining intermediate types with
  # leaf nodes as ShapeDtypeStruct. User will have to use `typing.cast` for the
  # leaf nodes.
  return PreprocessedInput(
      sparse_dense_matmul_input=SparseDenseMatmulInput(
          lhs_row_pointers=lhs_row_pointers,  # pyrefly: ignore[bad-argument-type]
          lhs_embedding_ids=lhs_embedding_ids,  # pyrefly: ignore[bad-argument-type]
          lhs_sample_ids=lhs_sample_ids,  # pyrefly: ignore[bad-argument-type]
          lhs_gains=lhs_gains,  # pyrefly: ignore[bad-argument-type]
      ),
      num_minibatches=num_minibatches,  # pyrefly: ignore[bad-argument-type]
  )


def _get_activation_for_feature(
    feature: embedding_spec.FeatureSpec,
    activations: dict[str, jax.Array],
    global_device_count: int,
    num_feature_slices_per_device: int,
) -> jax.Array:
  """Gets the activation slice for a given feature."""
  if feature.output_shape[-1] > feature.table_spec.embedding_dim:
    raise ValueError(
        f"Feature {feature.name} has output shape {feature.output_shape} and"
        f" embedding dim {feature.table_spec.embedding_dim}. The embedding dim"
        " in output shape cannot be more than the (original,"
        " unpadded) embedding dim in the FeatureSpec."
    )
  stacked_table_activation = activations[
      feature.table_spec.stacked_table_spec.stack_name
  ]
  row_offset_per_stacked_feature_slice = (
      feature.id_transformation.row_offset
      // (global_device_count * num_feature_slices_per_device)
  )
  per_feature_slice_batch_size = feature.output_shape[0] // (
      global_device_count * num_feature_slices_per_device
  )
  _verify_input_batch_size(
      stacked_table_activation.shape,
      num_feature_slices_per_device,
      name=feature.name,
  )
  # f: number of SC feature slices per device
  # b: per-SC slice batch size for the combined (stacked) table
  # d: padded embedding_dim (if 2D)
  activation_per_slice = einops.rearrange(
      stacked_table_activation,
      "(f b) ... -> f b ...",
      f=num_feature_slices_per_device,
  )
  sl = (
      slice(None),
      slice(
          row_offset_per_stacked_feature_slice,
          row_offset_per_stacked_feature_slice + per_feature_slice_batch_size,
      ),
  )
  if stacked_table_activation.ndim > 1:
    sl += (slice(0, feature.output_shape[-1]),)

  # For each SC, take the subslice corresponding to the current feature.
  feature_slice = activation_per_slice[sl]

  # Merge SC outputs.
  # b1: per-SC slice batch size for this single feature
  return einops.rearrange(feature_slice, "f b1 ... -> (f b1) ...")


def _unstack_activations_default(
    activations: dict[str, jax.Array],
    feature_specs: Nested[embedding_spec.FeatureSpec],
    global_device_count: int,
    num_sc_per_device: int,
) -> Nested[jax.Array]:
  """Unstacks activations using the legacy method."""
  get_activation_for = functools.partial(
      _get_activation_for_feature,
      activations=activations,
      global_device_count=global_device_count,
      num_feature_slices_per_device=num_sc_per_device,
  )
  return jax.tree_util.tree_map(get_activation_for, feature_specs)


def _unstack_activations_with_primitive(
    activations: dict[str, jax.Array],
    feature_specs: Nested[embedding_spec.FeatureSpec],
    global_device_count: int,
) -> Nested[jax.Array]:
  """Unstacks activations using the activation unstack primitive."""
  flat_feature_specs, treedef = jax.tree.flatten(feature_specs)

  updated_activations = [None] * len(flat_feature_specs)

  stacked_table_to_features: dict[
      str, list[tuple[int, embedding_spec.FeatureSpec]]
  ] = collections.defaultdict(list)

  for feature_index, feature_spec in enumerate(flat_feature_specs):
    if any(s is None for s in feature_spec.output_shape):
      raise ValueError(
          f"Feature {feature_spec.name} has dynamic output shape"
          f" {feature_spec.output_shape}, which is not supported."
      )
    stacked_table_name = feature_spec.table_spec.stacked_table_spec.stack_name
    stacked_table_to_features[stacked_table_name].append(
        (feature_index, feature_spec)
    )

  for stacked_table_name, features in stacked_table_to_features.items():
    # Sort features by row_offset to match the stacked tensor layout.
    features.sort(key=lambda x: x[1].id_transformation.row_offset)

    feature_indices = [x[0] for x in features]
    sorted_specs = [x[1] for x in features]

    per_feature_batch_sizes = tuple(
        int(np.prod(spec.output_shape[:-1]) // global_device_count)
        for spec in sorted_specs
    )
    per_feature_dims = tuple(
        spec.table_spec.embedding_dim for spec in sorted_specs
    )

    stacked_table_activation = activations[stacked_table_name]
    features_activations = sparse_dense_matmul_activation_unstack.tpu_sparse_dense_matmul_activation_unstack_primitive.bind(
        stacked_table_activation,
        per_feature_batch_sizes=per_feature_batch_sizes,
        per_feature_dims=per_feature_dims,
    )

    for feature_index, feature_activation in zip(
        feature_indices, features_activations
    ):
      updated_activations[feature_index] = feature_activation

  return jax.tree.unflatten(treedef, updated_activations)


def unstack_embedding_activations(
    activations: dict[str, jax.Array],
    feature_specs: Nested[embedding_spec.FeatureSpec],
    global_device_count: int,
    num_sc_per_device: int,
    use_activation_unstack_primitive: bool = False,
) -> Nested[jax.Array]:
  """Unstacks the activations to match the feature specs."""
  if use_activation_unstack_primitive:
    return _unstack_activations_with_primitive(
        activations, feature_specs, global_device_count
    )
  else:
    return _unstack_activations_default(
        activations, feature_specs, global_device_count, num_sc_per_device
    )


@jax.named_call
def tpu_sparse_dense_matmul(
    preprocessed_inputs: PreprocessedInput | SparseDenseMatmulInput,
    embedding_variables: Mapping[str, EmbeddingVariables],
    feature_specs: Nested[embedding_spec.FeatureSpec],
    *,
    global_device_count: int,
    sharding_strategy: str = "MOD",
    num_sc_per_device: int | None = None,
    enable_minibatching: bool = False,
    perform_unstacking: bool = True,
    use_activation_unstack_primitive: bool = False,
    minibatching_mode: MinibatchingMode | str = MinibatchingMode.DISABLED,
) -> Nested[jax.Array]:
  """Computes the sparse dense matmul.

  This function can be used with jax.jit and/or shard_map or as a complete
  standalone computation.

  Args:
    preprocessed_inputs: The preprocessed inputs for sparse dense matmul.
    embedding_variables: A tuple of embedding tables and slot variables. The
      first one is always the embedding table, the following ones are slot
      variables. The tree structure must be identical to the lhs_row_pointers.
    feature_specs: The input features for the current process.
    global_device_count: The number of global devices (chips). Typically
      `mesh.size`.
    sharding_strategy: The sharding strategy (e.g., MOD)
    num_sc_per_device: The number of sparse cores per device. If `None`, it will
      be set to the number of sparse cores on the current host machine.
    enable_minibatching: Whether to enable minibatching. Defaults to `False`.
    minibatching_mode: The minibatch mode. Defaults to
      `MinibatchingMode.DISABLED`.
    perform_unstacking: If True, returns per-feature activations by unstacking
      the results. If False, returns raw stacked activations.
    use_activation_unstack_primitive: If True, uses the new activation unstack
      primitive. Defaults to False.

  Returns:
    The activations structure with the same structure as feature_specs.

  Raises:
    ValueError: The input arrays and tuples are not of the expected structure or
      the sharding strategy is not supported.

  Examples:
    Example invocation::

      sparse_matmul = functools.partial(
          embedding.tpu_sparse_dense_matmul,
          global_device_count=mesh.size,
          feature_specs=feature_specs,
          sharding_strategy="MOD",
      )
      sparse_matmul = jax.shard_map(
          sparse_matmul,
          mesh=mesh,
          in_specs=(
              P(mesh.axis_names[0]),
              P(mesh.axis_names[0]),
          ),
          out_specs=P(mesh.axis_names[0]),
          check_vma=False,
      )
      sparse_matmul = jax.jit(sparse_matmul)
      activations = sparse_matmul(
          preprocessed_inputs=preprocessed_inputs,
          embedding_variables,
      )
  """

  if isinstance(preprocessed_inputs, SparseDenseMatmulInput):
    warnings.warn(
        "SparseDenseMatmulInput is deprecated. Please use PreprocessedInput"
        " instead.",
        DeprecationWarning,
    )
    # backward compatibility with older input format.
    preprocessed_inputs = PreprocessedInput(preprocessed_inputs)
  (
      lhs_row_pointers,
      lhs_embedding_ids,
      lhs_sample_ids,
      lhs_gains,
  ) = preprocessed_inputs.sparse_dense_matmul_input

  num_sc_per_device = _get_num_sc_per_device(num_sc_per_device)

  assert lhs_row_pointers.keys() == embedding_variables.keys()

  stacked_table_specs = get_stacked_table_specs(feature_specs)
  assert lhs_row_pointers.keys() == stacked_table_specs.keys()

  # Casting to int since primitives requires JSON serializable value.
  sharding_strategy_val: int = int(
      sharding_strategy_to_enum(sharding_strategy).value
  )
  minibatching_mode_str = minibatching_mode_to_enum(
      minibatching_mode
  ).name.lower()

  num_minibatches = _resolve_scalar_minibatches(
      preprocessed_inputs.num_minibatches
  )

  activations = {}
  for stacked_table_name in stacked_table_specs:
    row_pointer = lhs_row_pointers[stacked_table_name]
    embedding_id = lhs_embedding_ids[stacked_table_name]
    sample_id = lhs_sample_ids[stacked_table_name]
    gain = lhs_gains[stacked_table_name]
    embedding_variable = embedding_variables[stacked_table_name]
    stacked_table = stacked_table_specs[stacked_table_name]
    activations[stacked_table.stack_name] = (
        sparse_dense_matmul_csr.tpu_sparse_dense_matmul_csr_primitive.bind(
            row_pointer,
            embedding_id,
            sample_id,
            gain,
            num_minibatches,
            embedding_variable.table,
            device_batch_size=stacked_table.total_sample_count
            // global_device_count,
            max_ids_per_partition=stacked_table.max_ids_per_partition,
            max_unique_ids_per_partition=stacked_table.max_unique_ids_per_partition,
            sharding_strategy=sharding_strategy_val,
            quantization_config=stacked_table.quantization_config,
            enable_minibatching=enable_minibatching,
            minibatching_mode=minibatching_mode_str,
            table_name=stacked_table.stack_name,
        )
    )

  if perform_unstacking:

    activations = unstack_embedding_activations(
        activations,
        feature_specs,
        global_device_count,
        num_sc_per_device,
        use_activation_unstack_primitive=use_activation_unstack_primitive,
    )

  return activations


def tpu_sparse_dense_matmul_with_stats(
    preprocessed_inputs: PreprocessedInput,
    embedding_variables: Mapping[str, EmbeddingVariables],
    feature_specs: Nested[embedding_spec.FeatureSpec],
    *,
    global_device_count: int,
    sharding_strategy: str = "MOD",
    num_sc_per_device: int | None = None,
    hbm_word_size_in_4b: int | None = None,
    enable_minibatching: bool = False,
    perform_unstacking: bool = True,
    use_activation_unstack_primitive: bool = False,
    minibatching_mode: MinibatchingMode | str = MinibatchingMode.DISABLED,
) -> tuple[Nested[jax.Array], SparseDenseMatmulInputStats]:
  """Computes the sparse dense matmul and its stats on the device.

  In addition to the activations, this function returns stats that the device
  computes from the IDs it processes:

  * The FDO statistics: the maximum number of IDs and of unique IDs per
    partition.
  * Whether the device dropped the batch of a stacked table. The TPU compiler
    sizes the device buffers from `max_ids_per_partition` and
    `max_unique_ids_per_partition`, rounded up to HBM words. The device drops
    the whole batch of a stacked table when, on any SparseCore, the IDs it
    processes, the unique IDs it sends to the partitions, or the unique IDs it
    receives do not fit in these buffers. The activations of the table are then
    zero, and the FDO statistics still hold the values of the dropped batch.

  FDO statistic calculation and ID dropping must be enabled in the TPU
  compiler, otherwise compilation fails. With minibatching, the TPU compiler
  requires a single minibatch per step.

  This function can be used with jax.jit and/or shard_map or as a complete
  standalone computation.

  Args:
    preprocessed_inputs: The preprocessed inputs for sparse dense matmul.
    embedding_variables: A tuple of embedding tables and slot variables. The
      first one is always the embedding table, the following ones are slot
      variables. The tree structure must be identical to the lhs_row_pointers.
    feature_specs: The input features for the current process.
    global_device_count: The number of global devices (chips). Typically
      `mesh.size`.
    sharding_strategy: The sharding strategy (e.g., MOD)
    num_sc_per_device: The number of sparse cores per device. If `None`, it will
      be set to the number of sparse cores on the current host machine.
    hbm_word_size_in_4b: The HBM word size in 4-byte words. If `None`, it will
      be set to the HBM word size of the current host machine.
    enable_minibatching: Whether to enable minibatching. Defaults to `False`.
    perform_unstacking: If True, returns per-feature activations by unstacking
      the results. If False, returns raw stacked activations.
    use_activation_unstack_primitive: If True, uses the new activation unstack
      primitive. Defaults to False.
    minibatching_mode: The minibatching mode to use. Defaults to
      `MinibatchingMode.DISABLED`.

  Returns:
    A tuple of the activations, with the same structure as feature_specs, and
    the stats computed on the device. The stats only set
    `max_ids_per_partition`, `max_unique_ids_per_partition` and
    `id_drop_counters`, keyed by stacked table name.

    Each FDO statistic holds one HBM word per SparseCore of the device, and
    every element in a SparseCore's word holds the same value: the maximum, over
    the partitions the SparseCore sends IDs to, of the number of IDs (or of
    unique IDs) sent to that partition. The values are not reduced: take the
    maximum of a value to get the maximum over the SparseCores (and, outside of
    shard_map, over the devices).

    `id_drop_counters` holds one int32 value per device: 1 if the device
    dropped the batch of the table, and 0 otherwise. It is not a number of IDs:
    the device drops all the IDs of the batch of the table, which the caller
    knows from its input.

  Raises:
    ValueError: The input arrays and tuples are not of the expected structure or
      the sharding strategy is not supported.
  """
  (
      lhs_row_pointers,
      lhs_embedding_ids,
      lhs_sample_ids,
      lhs_gains,
  ) = preprocessed_inputs.sparse_dense_matmul_input

  num_sc_per_device = _get_num_sc_per_device(num_sc_per_device)
  hbm_word_size_in_4b = _get_hbm_word_size_in_4b(hbm_word_size_in_4b)

  assert lhs_row_pointers.keys() == embedding_variables.keys()

  stacked_table_specs = get_stacked_table_specs(feature_specs)
  assert lhs_row_pointers.keys() == stacked_table_specs.keys()

  # Casting to int since primitives requires JSON serializable value.
  sharding_strategy_val: int = int(
      sharding_strategy_to_enum(sharding_strategy).value
  )

  minibatching_mode_str = minibatching_mode_to_enum(
      minibatching_mode
  ).name.lower()

  num_minibatches = _resolve_scalar_minibatches(
      preprocessed_inputs.num_minibatches
  )

  activations = {}
  max_ids_per_partition = {}
  max_unique_ids_per_partition = {}
  # The values are arrays that the device computes.
  id_drop_counters: dict[str, Any] = {}
  for stacked_table_name, stacked_table in stacked_table_specs.items():
    (
        activations[stacked_table.stack_name],
        max_ids_per_partition[stacked_table.stack_name],
        max_unique_ids_per_partition[stacked_table.stack_name],
        id_dropped,
    ) = sparse_dense_matmul_csr_with_stats.tpu_sparse_dense_matmul_csr_with_stats_primitive.bind(
        lhs_row_pointers[stacked_table_name],
        lhs_embedding_ids[stacked_table_name],
        lhs_sample_ids[stacked_table_name],
        lhs_gains[stacked_table_name],
        num_minibatches,
        embedding_variables[stacked_table_name].table,
        device_batch_size=stacked_table.total_sample_count
        // global_device_count,
        max_ids_per_partition=stacked_table.max_ids_per_partition,
        max_unique_ids_per_partition=stacked_table.max_unique_ids_per_partition,
        num_sc_per_device=num_sc_per_device,
        hbm_word_size_in_4b=hbm_word_size_in_4b,
        sharding_strategy=sharding_strategy_val,
        quantization_config=stacked_table.quantization_config,
        enable_minibatching=enable_minibatching,
        table_name=stacked_table.stack_name,
        minibatching_mode=minibatching_mode_str,
    )
    # The device drops the batch on all its SparseCores at once.
    id_drop_counters[stacked_table.stack_name] = (
        jnp.any(id_dropped != 0).astype(jnp.int32).reshape((1,))
    )

  if perform_unstacking:
    activations = unstack_embedding_activations(
        activations,
        feature_specs,
        global_device_count,
        num_sc_per_device,
        use_activation_unstack_primitive=use_activation_unstack_primitive,
    )

  return activations, SparseDenseMatmulInputStats(
      max_ids_per_partition=max_ids_per_partition,
      max_unique_ids_per_partition=max_unique_ids_per_partition,
      id_drop_counters=id_drop_counters,
  )


def _verify_input_batch_size(
    input_shape: tuple[int, ...], feature_slice_per_device: int, name: str
) -> None:
  """Verifies that the feature batch size is divisible by the number of feature slices per device."""
  if input_shape[0] % feature_slice_per_device:
    raise ValueError(
        "The input batch size must be divisible by the number of feature"
        " slices per device. Got input shape"
        f" {input_shape} and {feature_slice_per_device} feature slices"
        f" per device for feature {name}."
    )


def _prepare_gradient_for_stacking(
    gradient: jax.Array,
    feature: embedding_spec.FeatureSpec,
    num_sc_per_device: int,
) -> jax.Array:
  """Prepares the gradient for stacking."""
  # feature.table_spec.embedding_dim is the original table dim, before
  # padding
  gradient = gradient.reshape([-1, feature.table_spec.embedding_dim])
  # Add padding for extra cols
  extra_cols = (
      feature.table_spec.setting_in_stack.padded_embedding_dim
      - feature.table_spec.embedding_dim
  )
  if extra_cols != 0:
    gradient = jax.lax.pad(
        gradient,
        jnp.array(0.0, dtype=gradient.dtype),
        [(0, 0, 0), (0, extra_cols, 0)],
    )
  _verify_input_batch_size(gradient.shape, num_sc_per_device, name=feature.name)
  return gradient


def stack_embedding_gradients(
    activation_gradients: Nested[jax.Array],
    feature_specs: Nested[embedding_spec.FeatureSpec],
    num_sc_per_device: int,
    global_device_count: int | None = None,
    use_gradient_stacking_primitive: bool = False,
) -> Mapping[str, jax.Array]:
  """Stacks the gradients for update to embedding variables."""
  stacked_table_to_features: dict[
      str, list[tuple[embedding_spec.FeatureSpec, jax.Array]]
  ] = collections.defaultdict(list)
  for gradient, feature in zip(
      jax.tree.leaves(activation_gradients), jax.tree.leaves(feature_specs)
  ):
    if feature.id_transformation is None:
      raise ValueError(
          "FeatureIdTransformation cannot be None here. It is None for"
          f" {feature.name}"
      )
    stacked_table_to_features[
        feature.table_spec.stacked_table_spec.stack_name
    ].append((feature, gradient))
  stacked_table_to_gradients = collections.defaultdict(list)

  result: dict[str, jax.Array] = {}

  for stacked_table_name, stacked_features in stacked_table_to_features.items():
    stacked_features.sort(key=lambda x: x[0].id_transformation.row_offset)

    gradients = [
        _prepare_gradient_for_stacking(gradient, feature, num_sc_per_device)
        for feature, gradient in stacked_features
    ]

    if use_gradient_stacking_primitive:
      if global_device_count is None:
        raise ValueError(
            "global_device_count must be provided when"
            " use_gradient_stacking_primitive is True"
        )

      stacked_batch_size = (
          stacked_features[0][
              0
          ].table_spec.stacked_table_spec.total_sample_count
          // global_device_count
      )
      stacked_feature_dim = stacked_features[0][
          0
      ].table_spec.stacked_table_spec.stack_embedding_dim
      stacked_gradient = sparse_dense_matmul_gradient_stack.tpu_sparse_dense_matmul_gradient_stack_primitive.bind(
          *gradients,
          stacked_batch_size=stacked_batch_size,
          stacked_feature_dim=stacked_feature_dim,
      )
      result[stacked_table_name] = stacked_gradient
    else:
      for gradient in gradients:
        # Slice the feature.
        # b: batch size per slice, d: padded embedding dim
        gradient = einops.rearrange(
            gradient, "(f b) ... -> f b ...", f=num_sc_per_device
        )
        stacked_table_to_gradients[stacked_table_name].append(gradient)

      # Concatenate along batch dimension.
      result[stacked_table_name] = jax.lax.concatenate(
          stacked_table_to_gradients[stacked_table_name], dimension=1
      )
      # Merge the feature slice dimension with the batch dimension.
      result[stacked_table_name] = einops.rearrange(
          result[stacked_table_name], "f b ... -> (f b) ..."
      )

  return result


@jax.named_call
def tpu_sparse_dense_matmul_grad(
    activation_gradients: Nested[jax.Array],
    preprocessed_inputs: PreprocessedInput | SparseDenseMatmulInput,
    embedding_variables: Mapping[str, EmbeddingVariables],
    feature_specs: Nested[embedding_spec.FeatureSpec],
    *,
    global_device_count: int | None = None,
    sharding_strategy: str = "MOD",
    label: str = "",
    step: jax.Array | int | None = None,
    num_sc_per_device: int | None = None,
    enable_minibatching: bool = False,
    perform_stacking: bool = True,
    use_gradient_stacking_primitive: bool = False,
    embedding_var_limits: (
        Mapping[str, tuple[None | float, None | float]] | None
    ) = None,
    minibatching_mode: MinibatchingMode | str = MinibatchingMode.DISABLED,
) -> Mapping[str, EmbeddingVariables]:
  """Computes the updated embedding variables based on the activation gradients.

  Args:
    activation_gradients: The activation gradients.
    preprocessed_inputs: The preprocessed inputs for sparse dense matmul.
    embedding_variables: A tuple of embedding tables and slot variables. The
      first one is always the embedding table, the following ones are slot
      variables. The tree structure must be identical to the lhs_row_pointers.
    feature_specs: The input features for the current process.
    global_device_count: The number of devices in the global job.
    sharding_strategy: The sharding strategy (e.g., MOD)
    label: The label for the optimizer computation.
    step: The current step number.
    num_sc_per_device: The number of sparse cores per device. If `None`, it will
      be set to the number of sparse cores on the current host machine.
    enable_minibatching: Whether to use minibatching. Defaults to `False`.
    perform_stacking: If True, expects per-feature gradients and stacks them
      internally. If False, assumes activation_gradients are already stacked.
    use_gradient_stacking_primitive: If True, uses the gradient stacking
      primitive.
    embedding_var_limits: The minimum and maximum values of the embedding table.
      If None, no bounds are applied.
    minibatching_mode: Minibatching mode (`MinibatchingMode` enum or string:
      "DISABLED", "HOST", "DEVICE"). Defaults to `MinibatchingMode.DISABLED`.

  Returns:
    The updated activation embedding variables.

  Examples:
    Example invocation with jit + shard_map::

      grad_update = functools.partial(
          embedding.tpu_sparse_dense_matmul_grad,
          feature_specs=feature_specs,
          sharding_strategy="MOD",
      )
      grad_update = jax.shard_map(
          grad_update,
          mesh=mesh,
          in_specs=(
              P(mesh.axis_names[0]),
              P(mesh.axis_names[0]),
              P(mesh.axis_names[0]),
          ),
          out_specs=P(mesh.axis_names[0]),
          check_vma=False,
      )

      grad_update = jax.jit(grad_update)
      updated_embedding_variables = grad_update(
          activations_grad,
          preprocessed_inputs=preprocessed_inputs,
          embedding_variables,
      )
  """
  if isinstance(preprocessed_inputs, SparseDenseMatmulInput):
    warnings.warn(
        "SparseDenseMatmulInput is deprecated. Please use PreprocessedInput"
        " instead.",
        DeprecationWarning,
    )
    # backward compatibility with older input format.
    preprocessed_inputs = PreprocessedInput(preprocessed_inputs)
  (
      lhs_row_pointers,
      lhs_embedding_ids,
      lhs_sample_ids,
      lhs_gains,
  ) = preprocessed_inputs.sparse_dense_matmul_input

  # Verify the input structures and lengths.
  assert lhs_row_pointers.keys() == embedding_variables.keys()

  stacked_table_specs = get_stacked_table_specs(feature_specs)
  assert lhs_row_pointers.keys() == stacked_table_specs.keys()

  num_sc_per_device = _get_num_sc_per_device(num_sc_per_device)

  if perform_stacking:
    # Activations match the feature specs structure
    _assert_same_structure(
        feature_specs,
        activation_gradients,
        "feature_specs",
        "activation_gradients",
    )

    gradients = stack_embedding_gradients(
        activation_gradients,
        feature_specs,
        num_sc_per_device,
        global_device_count,
        use_gradient_stacking_primitive,
    )
  else:
    assert isinstance(activation_gradients, Mapping)
    gradients = activation_gradients

  assert lhs_row_pointers.keys() == gradients.keys()

  # Casting to int since primitives requires JSON serializable value.
  sharding_strategy_val: int = int(
      sharding_strategy_to_enum(sharding_strategy).value
  )
  minibatching_mode_str = minibatching_mode_to_enum(
      minibatching_mode
  ).name.lower()

  num_minibatches = _resolve_scalar_minibatches(
      preprocessed_inputs.num_minibatches
  )

  updated_embedding_variables = {}
  for stacked_table_name in stacked_table_specs:
    row_pointer = lhs_row_pointers[stacked_table_name]
    embedding_id = lhs_embedding_ids[stacked_table_name]
    sample_id = lhs_sample_ids[stacked_table_name]
    gain = lhs_gains[stacked_table_name]
    embedding_variable = embedding_variables[stacked_table_name]
    activation_gradient = gradients[stacked_table_name]
    stack_table_spec = stacked_table_specs[stacked_table_name]
    hyper_params = stack_table_spec.optimizer.get_hyperparameters(step)
    # The MLIR computation symbol names need to be different. We attach the
    # table name to the symbol name to ensure that.
    symbol_name = "{}-{}{}".format(
        stack_table_spec.optimizer.short_name(),
        stack_table_spec.stack_name,
        label,
    )
    optimizer_primitive = stack_table_spec.optimizer.get_optimizer_primitive()

    flatten_variables, treedef = jax.tree.flatten(embedding_variable)
    if isinstance(
        stack_table_spec.optimizer, embedding_spec.CustomOptimizerSpec
    ):
      dim_size = stack_table_spec.stack_embedding_dim
      num_slots = len(stack_table_spec.optimizer.slot_variables_initializers())
      num_hyperparams = len(hyper_params)
      min_val, max_val = None, None
      if (
          embedding_var_limits is not None
          and stacked_table_name in embedding_var_limits
      ):
        min_val, max_val = embedding_var_limits[stacked_table_name]

      slot_shapes: Sequence[slot_shape.SlotShape] | None = (
          stack_table_spec.optimizer.slot_shapes
      )
      if slot_shapes is None:
        slot_shapes = tuple(
            slot_shape.SlotShape.ROWWISE_1D
            if v.ndim == 1
            else slot_shape.SlotShape.TABLE
            for v in flatten_variables[1:]
        )

      if stack_table_spec.optimizer.stablehlo is not None:
        stablehlo_text = custom_optimizer_lowering.wrap_stablehlo_with_limits(
            stack_table_spec.optimizer.stablehlo,
            embedding_dim=dim_size,
            num_slot_variables=num_slots,
            num_hyperparameters=num_hyperparams,
            min_value=min_val,
            max_value=max_val,
            slot_shapes=slot_shapes,
        )
      elif stack_table_spec.optimizer.custom_computation_fn is not None:
        stablehlo_text = custom_optimizer_lowering.lower_to_stablehlo(
            stack_table_spec.optimizer.custom_computation_fn,
            embedding_dim=dim_size,
            num_slot_variables=num_slots,
            num_hyperparameters=num_hyperparams,
            min_value=min_val,
            max_value=max_val,
            slot_shapes=slot_shapes,
        )
      else:
        raise ValueError(
            "Either stablehlo or custom_computation_fn must be provided for"
            " CustomOptimizerSpec"
        )

      updated_variables = optimizer_primitive.bind(
          row_pointer,
          embedding_id,
          sample_id,
          gain,
          num_minibatches,
          activation_gradient,
          *hyper_params,
          *flatten_variables,
          num_hyperparameters=len(hyper_params),
          stablehlo=stablehlo_text,
          max_ids_per_partition=stack_table_spec.max_ids_per_partition,
          max_unique_ids_per_partition=stack_table_spec.max_unique_ids_per_partition,
          computation_name=symbol_name,
          sharding_strategy=sharding_strategy_val,
          enable_minibatching=enable_minibatching,
          table_name=stack_table_spec.stack_name,
          minibatching_mode=minibatching_mode_str,
      )
    else:
      extra_kwargs: dict[str, bool | float | None] = {}
      if isinstance(
          stack_table_spec.optimizer, embedding_spec.FTRLOptimizerSpec
      ):
        extra_kwargs["multiply_linear_by_learning_rate"] = (
            stack_table_spec.optimizer.multiply_linear_by_learning_rate
        )
      if embedding_var_limits is not None:
        extra_kwargs["min_value"], extra_kwargs["max_value"] = (
            embedding_var_limits[stacked_table_name]
        )
      updated_variables = optimizer_primitive.bind(
          row_pointer,
          embedding_id,
          sample_id,
          gain,
          num_minibatches,
          *flatten_variables,
          activation_gradient,
          *hyper_params,
          max_ids_per_partition=stack_table_spec.max_ids_per_partition,
          max_unique_ids_per_partition=stack_table_spec.max_unique_ids_per_partition,
          computation_name=symbol_name,
          sharding_strategy=sharding_strategy_val,
          enable_minibatching=enable_minibatching,
          table_name=stack_table_spec.stack_name,
          minibatching_mode=minibatching_mode_str,
          **extra_kwargs,
      )

    updated_embedding_variables[stacked_table_name] = jax.tree.unflatten(
        treedef,
        jax.tree.leaves(updated_variables),
    )

  return updated_embedding_variables


def _init_embedding_variables_shard(
    rng: jax.Array, tspec: embedding_spec.TableSpec, num_sparsecore: int
) -> EmbeddingVariables:
  """Initializes a shard of an embedding variable for a single SparseCore.

  Args:
    rng: The random number generator.
    tspec: The table spec for the embedding variable.
    num_sparsecore: The number of sparsecore to shard over.

  Returns:
    A tuple of initializers for the embedding variable and slot variables.
  """
  shape = (
      tspec.setting_in_stack.padded_vocab_size // num_sparsecore,
      tspec.setting_in_stack.padded_embedding_dim,
  )

  slot_shapes = tspec.optimizer.slot_variables_shapes(shape)
  slot_initializers = tspec.optimizer.slot_variables_initializers()
  slots_list = [
      jnp.asarray(init(rng, slot_shape))
      for init, slot_shape in zip(
          jax.tree.leaves(slot_initializers), slot_shapes
      )
  ]
  slots = jax.tree.unflatten(jax.tree.structure(slot_initializers), slots_list)
  return EmbeddingVariables(
      table=jnp.asarray(tspec.initializer(rng, shape)),
      slot=slots,
  )


def _init_stacked_embedding_table_shard(
    rng: jax.Array,
    table_specs: List[embedding_spec.TableSpec],
    num_global_shards: int,
    num_sparsecore_per_device: int | None = None,
) -> EmbeddingVariables:
  """Initializes a shard of a stacked table.

  Args:
    rng: The random number generator.
    table_specs: A list of table specs that are in the same stack.
    num_global_shards: The number of global shards.
    num_sparsecore_per_device: The number of sparse cores per device. If `None`,
      it will be set to the number of sparse cores per device on the current
      host.

  Returns:
    A tuple of embedding table shards for all the tables in the stack.
  """
  num_sparsecore_per_device = _get_num_sc_per_device(num_sparsecore_per_device)
  # Each device has `num_sparsecore_per_device` sparsecores. An embedding table
  # shard for a device is constructed by initializing sparsecore shards for
  # each table and then stacking the sparsecore shards.
  num_sparsecore = num_sparsecore_per_device * num_global_shards
  table_shards = []
  for i in range(num_sparsecore_per_device):
    for tspec in table_specs:
      table_shards.append(
          _init_embedding_variables_shard(rng[i], tspec, num_sparsecore)
      )
  return jax.tree.map(
      lambda *shards: jax.numpy.concatenate(list(shards)), *table_shards
  )


def _init_stacked_embedding_table(
    rng: jax.Array,
    stack_name: str,
    table_specs: List[embedding_spec.TableSpec],
    global_sharding: jax.sharding.NamedSharding,
    sharding_axis: str | tuple[str, ...],
    num_sparsecore_per_device: int | None = None,
) -> EmbeddingVariables:
  """Initializes a stacked embedding table."""
  num_sparsecore_per_device = _get_num_sc_per_device(num_sparsecore_per_device)
  logging.info(
      "Creating embedding variable for stack: %s with tables: %s",
      stack_name,
      [t.name for t in table_specs],
  )

  settings = [tspec.setting_in_stack for tspec in table_specs]
  # dim of all the tables in the stack should be the same because that's how
  # the stack is defined.
  stack_dim = settings[0].padded_embedding_dim
  assert all(s.padded_embedding_dim == stack_dim for s in settings)

  P: TypeAlias = jax.sharding.PartitionSpec
  num_global_shards = global_sharding.mesh.size
  init_func = lambda rng: _init_stacked_embedding_table_shard(
      rng=rng,
      table_specs=table_specs,
      num_global_shards=num_global_shards,
      num_sparsecore_per_device=num_sparsecore_per_device,
  )

  use_pmap = len(global_sharding.spec) == 3

  if not use_pmap:
    sample_vars = jax.eval_shape(init_func, rng)

    def _get_out_spec(v):
      if v.ndim == 1:
        return P(global_sharding.spec[0])
      return global_sharding.spec

    def _get_out_sharding(v):
      if v.ndim == 1:
        return jax.sharding.NamedSharding(
            global_sharding.mesh, P(global_sharding.spec[0])
        )
      return utils.embedding_table_format(
          global_sharding.mesh, global_sharding.spec
      )

    out_specs = jax.tree.map(_get_out_spec, sample_vars)
    out_shardings = jax.tree.map(_get_out_sharding, sample_vars)
    embedding_table = jax.jit(
        jax.shard_map(
            init_func,
            mesh=global_sharding.mesh,
            in_specs=P(sharding_axis),
            out_specs=out_specs,
        ),
        out_shardings=out_shardings,
    )(
        rng,
    )
    # TODO: b/377517742 - Fix layout issue for PMAP cases.
  else:
    local_device_count = jax.local_device_count()
    embedding_table = jax.pmap(init_func)(rng.reshape((local_device_count, -1)))
  return embedding_table


def init_embedding_variables(
    rng: jax.Array,
    table_specs: Nested[embedding_spec.TableSpec],
    global_sharding: jax.sharding.NamedSharding,
    num_sparsecore_per_device: int | None = None,
    bypass_mesh_check: bool = False,
) -> Mapping[str, EmbeddingVariables]:
  """Generates the initial embedding variables.

  Args:
    rng: the random number generator.
    table_specs: a collection of table specs.
    global_sharding: defines how the embedding variables are laid out across
      devices. When using with jit, the partition spec should be 2 dimensional,
      where the 0th dimension denotes the vocab dimension, the 1st dimension
      denotes the embedding dimension. Since the sharding should happen along
      the vocab dimension, the partition spec should be
      sharding.PartitionSpec("x", None). When using with pmap, the parititon
      spec should be 3 dimensional where the 0th dimension represents the device
      dimension, the 1st dimension represents the vocab dimension and the 2nd
      dimension represents the embedding dimension. Since the sharding should
      happen along the device dimension, the partition spec should be
      sharding.PartitionSpec("x", None, None).
    num_sparsecore_per_device: The number of sparse cores per device. If `None`,
      it will use the number of sparse cores on the current host machine.
    bypass_mesh_check: If True, don't require the mesh device order to match
      jax.devices(). This can be used when exporting a model from a host where
      the training devices are not present.

  Returns:
    A dictionary of embedding variable initializers. Each key is the table name
    and each value is the embedding variable initializer.

  Raises:
    ValueError: if there is duplicate table name, or if the number of
                sparsecores could not be determined.
  """
  num_sparsecore_per_device = _get_num_sc_per_device(num_sparsecore_per_device)
  # When using pmap, the partition spec should be 3 dimensional where
  # * the 0th dimension represents the device dimension
  # * the 1st dimension represents the vocab # dimension
  # * the 2nd dimension represents the embedding dimension
  # Since the sharding should happen along the device dimension, the partition
  # spec should be sharding.PartitionSpec("x", None, None).
  #
  # When using jit, the partition spec should be 2 dimensional, where
  # * the 0th dimension denotes the vocab dimension
  # * the 1st dimension denotes the embedding dimension
  # Since the sharding should happen along the vocab dimension,
  # the partition spec should be sharding.PartitionSpec("x", None).
  sharding_axis = next((s for s in global_sharding.spec if s is not None), None)

  if sharding_axis is None or (
      global_sharding.spec
      != jax.sharding.PartitionSpec(sharding_axis, None, None)
      and global_sharding.spec
      != jax.sharding.PartitionSpec(sharding_axis, None)
  ):
    raise ValueError(
        "PartitionSpec of the global sharding either needs to be in the format"
        " PartitionSpec('x', None, None) or PartitionSpec('x',"
        f" None). Got {global_sharding.spec}"
    )

  if not bypass_mesh_check and (
      global_sharding.mesh.devices is None
      or list(global_sharding.mesh.devices.flatten()) != jax.devices()
  ):
    raise ValueError(
        "global_sharding needs to be created with default device order from"
        " jax.device(), but "
        f" global_sharding.mesh.devices={global_sharding.mesh.devices!r} and"
        f" jax.devices()={jax.devices()!r}"
    )

  stacks = collections.defaultdict(list)
  for table_spec in jax.tree.leaves(table_specs):
    stacks[table_spec.setting_in_stack.stack_name].append(table_spec)

  # Make sure the table specs are sorted by their position in the stack
  for table_specs in stacks.values():
    table_specs.sort(key=lambda x: x.setting_in_stack.row_offset_in_shard)

  # Initialize the RNG keys for each table/shard once. This is much faster than
  # initializing the RNG keys for each table/shard separately when needed.
  use_pmap = len(global_sharding.spec) == 3
  if use_pmap:
    per_table_width = jax.local_device_count() * num_sparsecore_per_device
    rngs = jax.random.split(rng, per_table_width * len(stacks))
  else:
    per_table_width = global_sharding.mesh.size * num_sparsecore_per_device
    rngs = jax.random.split(
        rng,
        per_table_width * len(stacks),
    )

  stacked_mapping = {}
  for i, (stack_name, table_specs) in enumerate(stacks.items()):
    rngs_for_table = rngs[i * per_table_width : (i + 1) * per_table_width]
    stacked_mapping[stack_name] = _init_stacked_embedding_table(
        rng=rngs_for_table,
        stack_name=stack_name,
        table_specs=table_specs,
        global_sharding=global_sharding,
        sharding_axis=sharding_axis,
        num_sparsecore_per_device=num_sparsecore_per_device,
    )
  return stacked_mapping


# Re-export proto interop utilities for backward compatibility and convenience.
get_optimizer_class = embedding_proto_utils.get_optimizer_class
get_optimizer_type = embedding_proto_utils.get_optimizer_type
optimizer_spec_to_proto = embedding_proto_utils.optimizer_spec_to_proto
proto_to_optimizer_spec = embedding_proto_utils.proto_to_optimizer_spec
create_proto_from_feature_specs = (
    embedding_proto_utils.create_proto_from_feature_specs
)


def update_preprocessing_parameters(
    feature_specs: Nested[embedding_spec.FeatureSpec],
    updated_params: SparseDenseMatmulInputStats,
    num_sc_per_device: int,
) -> None:
  """Updates the preprocessing parameters in the feature specs.

  All the features/tables must be stacked already.

  This function updates the max_ids_per_partition, max_unique_ids_per_partition
  and suggested_coo_buffer_size_per_device in the feature specs based on the
  updated
  parameters.

  Args:
    feature_specs: A Nested (e.g., list, dict etc.) of FeatureSpec.
    updated_params: The updated preprocessing parameters.
    num_sc_per_device: The number of sparsecores per device.

  Returns:
    None. The feature specs are updated in place.
  """

  def _update_feature_spec_limits(feature: embedding_spec.FeatureSpec) -> None:
    stacked_table_spec = feature.table_spec.stacked_table_spec
    stack_name = stacked_table_spec.stack_name

    max_ids_per_partition = updated_params.max_ids_per_partition.get(
        stack_name, stacked_table_spec.max_ids_per_partition
    )
    max_unique_ids_per_partition = (
        updated_params.max_unique_ids_per_partition.get(
            stack_name, stacked_table_spec.max_unique_ids_per_partition
        )
    )
    new_buffer_size_per_device = (
        updated_params.get_required_buffer_size_per_device(
            stack_name, num_sc_per_device
        )
    )
    if new_buffer_size_per_device is None:
      new_buffer_size_per_device = (
          stacked_table_spec.suggested_coo_buffer_size_per_device
      )

    feature.table_spec.stacked_table_spec = dataclasses.replace(
        stacked_table_spec,
        max_ids_per_partition=int(np.max(max_ids_per_partition)),
        max_unique_ids_per_partition=int(np.max(max_unique_ids_per_partition)),
        suggested_coo_buffer_size_per_device=new_buffer_size_per_device,
    )

  jax.tree_util.tree_map(_update_feature_spec_limits, feature_specs)
