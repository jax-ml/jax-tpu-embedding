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
"""Core orchestration engine for SPAX embedding execution."""

from collections.abc import Mapping, Sequence
import dataclasses
from typing import Any, Literal, overload

import jax
from jax.experimental import xla_metadata
from jax.sharding import PartitionSpec
from jax_tpu_embedding.sparsecore.lib.nn import quantization_spec
from jax_tpu_embedding.spax.nn import combiner as combiner_lib
from jax_tpu_embedding.spax.nn import quantization as quantization_lib
from jax_tpu_embedding.spax.nn import sc_region
from jax_tpu_embedding.spax.nn import sharding as sharding_lib
from jax_tpu_embedding.spax.nn import strategy as strategy_lib
from jax_tpu_embedding.spax.optimizer import base as optimizer_base

type PyTree[T] = T | Mapping[str, PyTree[T]] | Sequence[PyTree[T]]
type TableSharding = PartitionSpec | str | tuple[str, ...] | None
type OptState = PyTree[jax.Array | None]
type _LookupInputs = jax.Array | tuple[jax.Array | None, ...]
type _TrainInputs = jax.Array | tuple[jax.Array, ...]


def _bound_axes(axis_names: tuple[str, ...]) -> tuple[str, ...]:
  """Returns the subset of `axis_names` bound by an enclosing `shard_map`.

  `shard_map` marks the mesh axes it maps over as manual while tracing its body,
  which is exactly when collectives such as `jax.lax.psum` may name them.

  Args:
    axis_names: Mesh axis names to filter.
  """
  manual_axes = set(jax.sharding.get_abstract_mesh().manual_axes)
  return tuple(axis for axis in axis_names if axis in manual_axes)


def _run_forward_stages(
    table: jax.Array,
    inputs: strategy_lib.PreparedInputs,
    strategy: strategy_lib.LookupStrategy,
    *,
    vocab_size: int,
    num_shards: int,
    sharded_axis: str | tuple[str, ...],
    combiner: combiner_lib.Combiner | str = "sum",
    sharding_mode: sharding_lib.ShardingMode | str = "mod",
    quantization_config: quantization_spec.QuantizationConfig | None = None,
) -> tuple[
    jax.Array,
    tuple[
        strategy_lib.RaggedA2ARoutingInfo | None,
        strategy_lib.StrategyContext,
    ],
]:
  """Executes the 5 forward stages with XProf trace scopes."""

  def _forward_pipeline(
      table: jax.Array, inputs: strategy_lib.PreparedInputs
  ) -> tuple[
      jax.Array,
      tuple[
          strategy_lib.RaggedA2ARoutingInfo | None,
          strategy_lib.StrategyContext,
      ],
  ]:
    with jax.named_scope("spax:1_partition_and_sort_ids"):
      send_ids, send_counts, send_offsets, ctx = (
          strategy.partition_and_sort_ids(
              inputs,
              vocab_size,
              num_shards,
              sharding_mode,
          )
      )

    with jax.named_scope("spax:2_scatter_ids_a2a"):
      recv_ids, routing_info = strategy.scatter_ids(
          send_ids, send_counts, send_offsets, table.shape[-1], sharded_axis
      )

    with jax.named_scope("spax:3_gather_vectors"):
      gathered = strategy.gather_vectors(
          table, recv_ids, routing_info, combiner
      )

    with jax.named_scope("spax:4_exchange_vectors_a2a"):
      returned = strategy.exchange_vectors(gathered, routing_info, sharded_axis)
      if routing_info is not None:
        routing_info = dataclasses.replace(
            routing_info,
            to_origin_output_offsets=None,
        )

    if quantization_config is not None:
      with jax.named_scope("spax:4b_quantize_vectors"):
        returned = quantization_lib.simulate(quantization_config, returned)

    with jax.named_scope("spax:5_reduce_vectors"):
      activations = strategy.reduce_vectors(
          returned,
          inputs,
          ctx,
          combiner,
          table.dtype,
      )

    return activations, (routing_info, ctx)

  return strategy.wrap_forward(_forward_pipeline)(table, inputs)


def _run_backward_stages[OptStateT: OptState](
    table: jax.Array,
    opt_state: OptStateT,
    grad_output: jax.Array,
    inputs: strategy_lib.PreparedInputs,
    strategy: strategy_lib.LookupStrategy,
    optimizer: optimizer_base.FusedOptimizer,
    *,
    residuals: (
        tuple[
            strategy_lib.RaggedA2ARoutingInfo | None,
            strategy_lib.StrategyContext,
        ]
        | None
    ) = None,
    vocab_size: int,
    num_shards: int,
    sharded_axis: str | tuple[str, ...],
    replicate_axes: tuple[str, ...] = (),
    combiner: combiner_lib.Combiner | str = "sum",
    sharding_mode: sharding_lib.ShardingMode | str = "mod",
) -> tuple[jax.Array, OptStateT]:
  """Executes the backward adjoint stages and in-place optimizer update."""

  def _backward_pipeline(
      table: jax.Array,
      opt_state: OptStateT,
      grad_output: jax.Array,
      inputs: strategy_lib.PreparedInputs,
      residuals: (
          tuple[
              strategy_lib.RaggedA2ARoutingInfo | None,
              strategy_lib.StrategyContext,
          ]
          | None
      ),
  ) -> tuple[jax.Array, OptStateT]:
    if residuals is None:
      with jax.named_scope("spax:bwd_1_recompute_partition_and_sort_ids"):
        send_ids, send_counts, send_offsets, ctx = (
            strategy.partition_and_sort_ids(
                inputs,
                vocab_size,
                num_shards,
                sharding_mode,
            )
        )

      with jax.named_scope("spax:bwd_2_recompute_scatter_ids_a2a"):
        _, routing_info = strategy.scatter_ids(
            send_ids, send_counts, send_offsets, table.shape[-1], sharded_axis
        )
    else:
      routing_info, ctx = residuals

    with jax.named_scope("spax:bwd_3_unpool_gradients"):
      grad_vectors = strategy.local_gradient_reduction(
          grad_output, inputs, ctx, combiner
      )

    with jax.named_scope("spax:bwd_4_exchange_grads_a2a"):
      routed_grads, routed_indices = strategy.exchange_gradient_vectors(
          grad_vectors, routing_info, sharded_axis
      )
    # The replica reduction sums gradient rows positionally across the replica
    # axes, which is only meaningful where those axes are manual, i.e. bound by
    # an enclosing `shard_map` (ours in the mixed sharded/replicated multi-table
    # case, or the caller's). Under global semantics the axes are unbound and
    # the full batch is already visible, so nothing is reduced.
    bound_replicate_axes = _bound_axes(replicate_axes)
    if bound_replicate_axes and num_shards == 1:
      routed_grads = jax.lax.psum(routed_grads, axis_name=bound_replicate_axes)

    with jax.named_scope("spax:bwd_5_fused_scatter_update"):
      new_table, new_opt_state = strategy.fused_scatter_and_optimizer_update(
          table, opt_state, routed_indices, routed_grads, optimizer
      )

    return new_table, new_opt_state

  return strategy.wrap_backward(_backward_pipeline)(
      table, opt_state, grad_output, inputs, residuals
  )


def _to_table_partition_spec(sharding_spec: TableSharding) -> PartitionSpec:
  """Normalizes a table sharding specification into a PartitionSpec."""
  if sharding_spec is None:
    return PartitionSpec()
  if isinstance(sharding_spec, (str, tuple, list)):
    return PartitionSpec(sharding_spec, None)
  return sharding_spec


@overload
def _broadcast_per_table[ValueT](
    tables: PyTree[jax.Array],
    value: PyTree[ValueT],
    expected_type: type[ValueT] | tuple[type[ValueT], ...],
    name: str,
    *,
    is_single: bool,
    allow_none: Literal[False] = False,
) -> PyTree[ValueT]:
  ...


@overload
def _broadcast_per_table[ValueT](
    tables: PyTree[jax.Array],
    value: PyTree[ValueT | None],
    expected_type: type[ValueT] | tuple[type[ValueT], ...],
    name: str,
    *,
    is_single: bool,
    allow_none: Literal[True],
) -> PyTree[ValueT | None]:
  ...


def _broadcast_per_table[ValueT](
    tables: PyTree[jax.Array],
    value: PyTree[ValueT | None],
    expected_type: type[ValueT] | tuple[type[ValueT], ...],
    name: str,
    *,
    is_single: bool,
    allow_none: bool = False,
) -> PyTree[ValueT | None]:
  """Validates and broadcasts a singleton or per-table PyTree configuration."""
  if (allow_none and value is None) or isinstance(value, expected_type):
    broadcasted: PyTree[ValueT | None] = jax.tree.map(lambda _: value, tables)
    return broadcasted
  type_name = (
      expected_type.__name__
      if isinstance(expected_type, type)
      else " or ".join(t.__name__ for t in expected_type)
  )
  if is_single:
    raise TypeError(
        f"{name} must be an instance of {type_name}, got {type(value)}"
    )

  def _check(leaf: object) -> None:
    if not ((allow_none and leaf is None) or isinstance(leaf, expected_type)):
      raise TypeError(
          f"{name} must be an instance of {type_name}, got {type(leaf)}"
      )

  jax.tree.map(_check, value, is_leaf=lambda x: x is None)
  return value


def _vocab_size(single_table: jax.Array) -> int:
  """Validates a single table's shape and returns its vocabulary size."""
  if single_table.shape[0] <= 0:
    raise ValueError(
        f"vocab_size must be a positive integer, got {single_table.shape[0]}"
    )
  return single_table.shape[0]


def _get_vocab_sizes(
    tables: PyTree[jax.Array],
) -> PyTree[int]:
  """Validates table shapes and returns per-table vocabulary sizes."""
  vocab_sizes: PyTree[int] = jax.tree.map(_vocab_size, tables)
  return vocab_sizes


def _resolve_table_sharding_context(
    tables: PyTree[jax.Array],
    mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh | None,
    sharding: PyTree[TableSharding],
    *,
    is_single: bool,
) -> tuple[
    PyTree[TableSharding],
    PyTree[str | tuple[str, ...]],
    PyTree[tuple[str, ...]],
    PyTree[int],
    bool,
]:
  """Resolves per-table sharding axes, replica axes, and shard counts.

  A single table always receives `sharding` as-is, so a bare tuple of mesh
  axis names such as `("x", "y")` keeps meaning multi-axis vocabulary
  sharding. For multiple tables, `None`, a `str`, or a `PartitionSpec` is
  broadcast to every table, while a tuple/list is only treated as a per-table
  container when `tables` is itself a tuple/list; any other PyTree (e.g. a
  dict) must match the structure of `tables`.

  Args:
    tables: PyTree of embedding tables (a 1-tuple for single-table calls).
    mesh: Optional device mesh.
    sharding: Sharding specification, either broadcast or per-table.
    is_single: Whether the caller passed a single table rather than a PyTree.

  Returns:
    `(table_shardings, sharded_axes, replicate_axes, num_shards, any_sharded)`
    where the first four are PyTrees matching `tables`.
  """
  if (
      is_single
      or sharding is None
      or isinstance(sharding, (PartitionSpec, str))
      or (
          isinstance(sharding, (tuple, list))
          and not isinstance(tables, (tuple, list))
      )
  ):
    table_shardings = jax.tree.map(lambda _: sharding, tables)
  else:
    table_shardings = sharding

  mesh_contexts = jax.tree.map(
      lambda _, table_sharding: sharding_lib.resolve_mesh_context(
          mesh, table_sharding
      ),
      tables,
      table_shardings,
  )
  sharded_axes = jax.tree.map(
      lambda _, ctx: ctx[0] if ctx[0] is not None else "",
      tables,
      mesh_contexts,
  )
  replicate_axes_tree = jax.tree.map(
      lambda _, ctx: ctx[1],
      tables,
      mesh_contexts,
  )
  num_shards_tree = jax.tree.map(
      lambda _, ctx: sharding_lib.get_mesh_axis_size(mesh, ctx[0]),
      tables,
      mesh_contexts,
  )
  any_sharded = any(
      num_shards > 1 for num_shards in jax.tree.leaves(num_shards_tree)
  )
  return (
      table_shardings,
      sharded_axes,
      replicate_axes_tree,
      num_shards_tree,
      any_sharded,
  )


def _build_shard_map_specs(
    tables: PyTree[jax.Array],
    query_indices: PyTree[_LookupInputs | None],
    mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh,
    table_shardings: PyTree[TableSharding],
    sharded_axes: PyTree[str | tuple[str, ...]],
) -> tuple[
    PyTree[PartitionSpec],
    PyTree[PartitionSpec | None],
    PyTree[PartitionSpec],
]:
  """Builds (table_specs, index_specs, activation_specs) for shard_map."""
  table_specs = jax.tree.map(
      lambda _, spec: _to_table_partition_spec(spec),
      tables,
      table_shardings,
  )
  # `sharded_axes` mirrors `tables`, so flatten it up to that structure: a
  # tuple leaf is then a multi-axis spec of one table, never the per-table
  # container itself.
  active_vocab_axis = next(
      axis
      for axis in jax.tree.structure(tables).flatten_up_to(sharded_axes)
      if axis
  )
  default_input_spec = sharding_lib.get_sharded_spec(
      mesh, active_vocab_axis, rank=2
  )
  index_specs = jax.tree.map(
      lambda _: PartitionSpec(default_input_spec[0]), query_indices
  )
  activation_specs = jax.tree.map(lambda _: default_input_spec, tables)
  return table_specs, index_specs, activation_specs


def _residual_specs(
    tables: PyTree[jax.Array],
    activation_specs: PyTree[PartitionSpec],
    residuals: PyTree[strategy_lib.Residuals | None] = None,
) -> PyTree[PartitionSpec | None]:
  """Builds per-table shard_map specs for forward residuals."""
  if residuals is None:
    specs: PyTree[PartitionSpec | None] = jax.tree.map(
        lambda _, spec: PartitionSpec(spec[0]), tables, activation_specs
    )
    return specs
  specs = jax.tree.map(
      lambda _, spec, res: None if res is None else PartitionSpec(spec[0]),
      tables,
      activation_specs,
      residuals,
  )
  return specs


def _validate_quantization_config(
    table_strategy: strategy_lib.LookupStrategy,
    table_quantization_config: quantization_spec.QuantizationConfig | None,
) -> None:
  """Rejects strategies incompatible with simulated quantization."""
  if table_quantization_config is not None and isinstance(
      table_strategy, strategy_lib.PallasServingLookupStrategy
  ):
    raise ValueError(
        "quantization_config is not supported for PallasServingLookupStrategy."
    )


def lookup[TableTree: PyTree[jax.Array]](
    table: TableTree,
    indices: PyTree[_LookupInputs],
    *,
    mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh | None = None,
    sharding: PyTree[TableSharding] = None,
    sharding_mode: (
        sharding_lib.ShardingMode | str
    ) = sharding_lib.ShardingMode.MOD,
    combiner: PyTree[combiner_lib.Combiner | str] = combiner_lib.Combiner.SUM,
    strategy: PyTree[strategy_lib.LookupStrategy] | None = None,
    quantization_config: PyTree[
        quantization_spec.QuantizationConfig | None
    ] = None,
) -> tuple[TableTree, Any]:
  """Unified forward embedding lookup across local and SPMD device meshes.

  Executes the 5-stage SparseCore embedding lookup pipeline (partition & sort ->
  all-to-all scatter -> gather -> all-to-all exchange -> reduce) for a single
  table or a fused PyTree of tables.

  Note on differentiation:
    ``jax.grad`` on ``lookup()`` materializes a dense
    ``[vocab_size, embedding_dim]`` gradient and is only supported for
    single-device ``DenseLookupStrategy`` and ``RaggedLookupStrategy``. For
    sharded or CSR training and in-place SparseCore updates, pass the returned
    ``residuals`` to ``apply_and_update()``.

  Args:
    table: Global embedding weight table array of shape
      ``[vocab_size, embedding_dim]``, or a PyTree of table arrays for fused
      multi-table SparseCore execution.
    indices: Input query indices. Can be a 2D dense array
      ``[batch_size, valency]``, a 1D flat array, a tuple representing ragged /
      CSR formats (e.g., ``(values, row_splits)`` or
      ``(row_ptrs, indices, segment_ids, gains)``), or a PyTree of query
      indices matching the structure of ``table``.
    mesh: Optional JAX SPMD device mesh for distributed execution. If ``None``,
      runs in single-device local mode.
    sharding: Sharding specification for the embedding table(s) (e.g.,
      ``PartitionSpec("model", None)`` or ``"model"``).
    sharding_mode: Vocabulary partitioning strategy across shards: ``"mod"``
      (interleaved round-robin) or ``"div"`` (contiguous blocks). Defaults to
      ``ShardingMode.MOD``.
    combiner: Reduction combiner for pooling embeddings: ``"sum"``, ``"mean"``,
      or ``"sqrtn"``, or a PyTree of combiners matching ``table``. Defaults to
      ``Combiner.SUM``.
    strategy: Optional ``LookupStrategy`` instance or a PyTree of strategies
      matching ``table`` (e.g., ``DenseLookupStrategy()``,
      ``DedupedCsrLookupStrategy()``, ``RaggedLookupStrategy()``). A single
      strategy instance is broadcast across all tables when ``table`` is a
      PyTree. Defaults to ``DenseLookupStrategy()``.
    quantization_config: Optional ``QuantizationConfig`` instance (e.g.,
      ``FixedQuantizationConfig(...)`` or ``AbsmaxQuantizationConfig(...)``) or
      a PyTree matching ``table`` (with ``None`` leaves for unquantized tables)
      to apply pre-aggregation simulated quantization inside the SparseCore
      region. Requires ``float32`` tables. ``None`` disables quantization.

  Returns:
    A ``(activations, residuals)`` tuple, where ``activations`` is the pooled
    activation array of shape ``[batch_size, embedding_dim]`` (or a PyTree of
    activation arrays matching ``table``) and ``residuals`` holds the per-table
    forward ``(PreparedInputs, RaggedA2ARoutingInfo | None, StrategyContext)``
    to pass to ``apply_and_update(residuals=...)`` (unused leaves are stripped
    by JAX dead-code elimination under ``jax.jit``).
  """
  is_single = isinstance(table, jax.Array)
  tables = (table,) if is_single else table
  query_indices = (indices,) if is_single else indices

  strategies = _broadcast_per_table(
      tables,
      strategy_lib.DenseLookupStrategy() if strategy is None else strategy,
      strategy_lib.LookupStrategy,
      "strategy",
      is_single=is_single,
  )
  combiners = _broadcast_per_table(
      tables,
      combiner,
      (combiner_lib.Combiner, str),
      "combiner",
      is_single=is_single,
  )
  quantization_configs = _broadcast_per_table(
      tables,
      quantization_config,
      quantization_spec.QuantizationConfig,
      "quantization_config",
      is_single=is_single,
      allow_none=True,
  )
  jax.tree.map(
      _validate_quantization_config,
      strategies,
      quantization_configs,
  )
  vocab_sizes = _get_vocab_sizes(tables)
  (
      table_shardings,
      sharded_axes,
      _,
      num_shards_tree,
      any_sharded,
  ) = _resolve_table_sharding_context(
      tables, mesh, sharding, is_single=is_single
  )

  def _forward_single_table(
      single_table: jax.Array,
      prepared_input: strategy_lib.PreparedInputs,
      table_strategy: strategy_lib.LookupStrategy,
      table_combiner: combiner_lib.Combiner | str,
      table_quantization_config: quantization_spec.QuantizationConfig | None,
      vocab_size: int,
      num_shards: int,
      sharded_axis: str | tuple[str, ...],
  ) -> tuple[
      jax.Array,
      tuple[
          strategy_lib.RaggedA2ARoutingInfo | None,
          strategy_lib.StrategyContext,
      ],
  ]:
    return _run_forward_stages(
        single_table,
        prepared_input,
        table_strategy,
        vocab_size=vocab_size,
        num_shards=num_shards,
        sharded_axis=sharded_axis,
        combiner=table_combiner,
        sharding_mode=sharding_mode,
        quantization_config=table_quantization_config,
    )

  def _sc_lookup(
      local_tables: PyTree[jax.Array],
      prepared_inputs: PyTree[strategy_lib.PreparedInputs],
  ) -> Any:
    return jax.tree.map(
        _forward_single_table,
        local_tables,
        prepared_inputs,
        strategies,
        combiners,
        quantization_configs,
        vocab_sizes,
        num_shards_tree,
        sharded_axes,
    )

  _sc_lookup = xla_metadata.xla_metadata_call(
      sc_region.sc_region()(_sc_lookup),
      compute_type="tpu_embedding",
      inlineable="false",
  )

  def _lookup_body(
      local_tables: PyTree[jax.Array],
      local_indices: Any,
  ) -> tuple[Any, Any]:
    forward_inputs = jax.tree.map(
        lambda single_table, query_idx, table_strategy: (
            table_strategy.prepare_forward(
                query_idx,
                embedding_dim=single_table.shape[-1],
                dtype=single_table.dtype,
            )
        ),
        local_tables,
        local_indices,
        strategies,
    )
    sc_outputs = _sc_lookup(local_tables, forward_inputs)
    activations = jax.tree.map(
        lambda _, sc_out, prepared_input, table_strategy, table_combiner: (
            table_strategy.post_forward(
                sc_out[0], prepared_input, table_combiner
            )
        ),
        local_tables,
        sc_outputs,
        forward_inputs,
        strategies,
        combiners,
    )
    residuals = jax.tree.map(
        lambda _, prepared_input, sc_out: (
            dataclasses.replace(prepared_input, init_buf=None),
            sc_out[1][0],
            sc_out[1][1],
        ),
        local_tables,
        forward_inputs,
        sc_outputs,
    )
    return activations, residuals

  bound_sharded_axes = _bound_axes(tuple(jax.tree.leaves(sharded_axes)))
  if mesh is None or not any_sharded or bound_sharded_axes:
    activations, residuals = _lookup_body(tables, query_indices)
    return (
        (activations[0], residuals[0])
        if is_single
        else (activations, residuals)
    )

  table_specs, index_specs, out_specs = _build_shard_map_specs(
      tables, query_indices, mesh, table_shardings, sharded_axes
  )
  residual_specs = _residual_specs(tables, out_specs)
  activations, residuals = jax.shard_map(
      _lookup_body,
      mesh=mesh,
      in_specs=(table_specs, index_specs),
      out_specs=(out_specs, residual_specs),
  )(tables, query_indices)
  return (
      (activations[0], residuals[0]) if is_single else (activations, residuals)
  )


def _prepare_backward_and_residuals(
    _,
    query_idx: _TrainInputs | None,
    table_residual: strategy_lib.Residuals | None,
    table_grad: jax.Array,
    table_opt_state: OptState,
    table_strategy: strategy_lib.LookupStrategy,
) -> tuple[
    strategy_lib.PreparedInputs,
    tuple[
        strategy_lib.RaggedA2ARoutingInfo | None,
        strategy_lib.StrategyContext,
    ]
    | None,
]:
  """Resolves backward `PreparedInputs` and optional stage residuals per table."""
  if table_residual is not None:
    if not isinstance(table_residual, tuple) or len(table_residual) != 3:
      raise TypeError(
          "Each table's `residuals` must be a 3-tuple `(PreparedInputs,"
          " RaggedA2ARoutingInfo | None, StrategyContext)` returned by"
          f" `lookup()`, got {type(table_residual).__name__}."
      )
    prepared_input, routing_info, ctx = table_residual
    return prepared_input, (routing_info, ctx)
  if query_idx is None:
    raise ValueError(
        "Either `indices` or `residuals` must be provided to"
        " `apply_and_update`."
    )
  prepared_input = table_strategy.prepare_backward(
      query_idx, grad_output=table_grad, opt_state=table_opt_state
  )
  return prepared_input, None


def apply_and_update[TableTree: PyTree[jax.Array], OptStateT: OptState](
    table: TableTree,
    opt_state: OptStateT,
    *,
    grad_output: PyTree[jax.Array],
    indices: PyTree[_TrainInputs] | None = None,
    residuals: PyTree[strategy_lib.Residuals] | None = None,
    optimizer: PyTree[optimizer_base.FusedOptimizer],
    mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh | None = None,
    sharding: PyTree[TableSharding] = None,
    sharding_mode: (
        sharding_lib.ShardingMode | str
    ) = sharding_lib.ShardingMode.MOD,
    combiner: combiner_lib.Combiner | str = combiner_lib.Combiner.SUM,
    strategy: PyTree[strategy_lib.LookupStrategy] | None = None,
) -> tuple[TableTree, OptStateT]:
  """Fused backward pass + in-place SparseCore optimizer update.

  Performs backward gradient routing and executes in-place optimizer parameter
  updates directly on SparseCore without materializing a full-sized gradient
  table in HBM. Supports both single-table and fused multi-table updates.

  Args:
    table: Global embedding weight table array of shape
      ``[vocab_size, embedding_dim]``, or a PyTree of table arrays for fused
      multi-table SparseCore execution.
    opt_state: Optimizer state PyTree initialized via ``optimizer.init(table)``
      (or a per-table PyTree matching ``table``).
    grad_output: Upstream gradient activations of shape
      ``[batch_size, embedding_dim]`` (or a per-table PyTree matching
      ``table``).
    indices: Query indices used during forward lookup (or a per-table PyTree
      matching ``table``). Optional when ``residuals`` is provided.
    residuals: Forward residuals returned by ``lookup`` (or a per-table PyTree
      matching ``table``). When provided, ``prepare_backward``,
      ``partition_and_sort_ids``, and ``scatter_ids`` are skipped in the
      backward pass; otherwise they are recomputed from ``indices``.
    optimizer: ``FusedOptimizer`` instance or a per-table PyTree matching
      ``table`` (e.g., ``optimizer.SGD()``, ``optimizer.AdaGrad()``,
      ``optimizer.Adam()``, or ``optimizer.FTRL()``). A single optimizer
      instance is broadcast across all tables when ``table`` is a PyTree.
    mesh: Optional JAX SPMD device mesh for distributed execution.
    sharding: Sharding specification for the embedding table(s). A table that is
      replicated across the mesh (e.g. ``PartitionSpec(None, None)``) is updated
      directly under global semantics; inside a ``shard_map`` over ``mesh``, its
      per-device gradient rows are instead summed positionally across the
      replica axes, which assumes every replica looks up the same ids.
    sharding_mode: Vocabulary partitioning strategy: ``"mod"`` or ``"div"``.
    combiner: Reduction combiner matching forward lookup: ``"sum"``, ``"mean"``,
      or ``"sqrtn"``.
    strategy: Optional ``LookupStrategy`` instance or a per-table PyTree
      matching ``table``. A single strategy instance is broadcast across all
      tables when ``table`` is a PyTree. Defaults to ``DenseLookupStrategy()``.

  Returns:
    A tuple of ``(new_table, new_opt_state)`` containing the updated embedding
    table(s) and updated optimizer state(s).
  """
  if indices is None and residuals is None:
    raise ValueError(
        "Either `indices` or `residuals` must be provided to"
        " `apply_and_update`."
    )
  is_single = isinstance(table, jax.Array)
  tables = (table,) if is_single else table
  if is_single:
    query_indices = (indices,)
    table_residuals = (residuals,)
  else:
    none_tree = jax.tree.map(lambda _: None, tables)
    query_indices = none_tree if indices is None else indices
    table_residuals = none_tree if residuals is None else residuals
  grad_outputs = (grad_output,) if is_single else grad_output
  opt_states = (opt_state,) if is_single else opt_state

  strategies = _broadcast_per_table(
      tables,
      strategy_lib.DenseLookupStrategy() if strategy is None else strategy,
      strategy_lib.LookupStrategy,
      "strategy",
      is_single=is_single,
  )
  optimizers = _broadcast_per_table(
      tables,
      optimizer,
      optimizer_base.FusedOptimizer,
      "optimizer",
      is_single=is_single,
  )
  vocab_sizes = _get_vocab_sizes(tables)

  prepared_opt_states = jax.tree.map(
      lambda _, table_opt_state, table_optimizer: table_optimizer.prepare_step(
          table_opt_state
      ),
      tables,
      opt_states,
      optimizers,
  )
  (
      table_shardings,
      sharded_axes,
      replicate_axes_tree,
      num_shards_tree,
      any_sharded,
  ) = _resolve_table_sharding_context(
      tables, mesh, sharding, is_single=is_single
  )

  def _backward_single_table[TableOptStateT: OptState](
      single_table: jax.Array,
      table_opt_state: TableOptStateT,
      table_grad: jax.Array,
      prepared_input: strategy_lib.PreparedInputs,
      stage_residual: (
          tuple[
              strategy_lib.RaggedA2ARoutingInfo | None,
              strategy_lib.StrategyContext,
          ]
          | None
      ),
      table_strategy: strategy_lib.LookupStrategy,
      table_optimizer: optimizer_base.FusedOptimizer,
      vocab_size: int,
      num_shards: int,
      sharded_axis: str | tuple[str, ...],
      replicate_axes: tuple[str, ...],
  ) -> tuple[jax.Array, TableOptStateT]:
    return _run_backward_stages(
        single_table,
        table_opt_state,
        table_grad,
        prepared_input,
        table_strategy,
        table_optimizer,
        residuals=stage_residual,
        vocab_size=vocab_size,
        num_shards=num_shards,
        sharded_axis=sharded_axis,
        replicate_axes=replicate_axes,
        combiner=combiner,
        sharding_mode=sharding_mode,
    )

  def _sc_step(
      local_tables: PyTree[jax.Array],
      local_opt_states: Any,
      local_grads: PyTree[jax.Array],
      prepared_inputs: PyTree[strategy_lib.PreparedInputs],
      stage_residuals: Any,
  ) -> Any:
    return jax.tree.map(
        _backward_single_table,
        local_tables,
        local_opt_states,
        local_grads,
        prepared_inputs,
        stage_residuals,
        strategies,
        optimizers,
        vocab_sizes,
        num_shards_tree,
        sharded_axes,
        replicate_axes_tree,
    )

  _sc_step = xla_metadata.xla_metadata_call(
      sc_region.sc_region()(_sc_step),
      compute_type="tpu_embedding",
      inlineable="false",
  )

  def _step_body(
      local_tables: PyTree[jax.Array],
      local_opt_states: Any,
      local_grads: PyTree[jax.Array],
      local_indices: Any,
      local_residuals: Any,
  ) -> tuple[Any, Any]:
    backward_and_residuals = jax.tree.map(
        _prepare_backward_and_residuals,
        local_tables,
        local_indices,
        local_residuals,
        local_grads,
        local_opt_states,
        strategies,
    )
    backward_inputs = jax.tree.map(
        lambda _, pair: pair[0], local_tables, backward_and_residuals
    )
    stage_residuals = jax.tree.map(
        lambda _, pair: pair[1], local_tables, backward_and_residuals
    )
    sc_results = _sc_step(
        local_tables,
        local_opt_states,
        local_grads,
        backward_inputs,
        stage_residuals,
    )
    post_results = jax.tree.map(
        lambda _, table_and_state, table_optimizer: table_optimizer.post_step(
            table_and_state[0], table_and_state[1]
        ),
        local_tables,
        sc_results,
        optimizers,
    )
    updated_tables = jax.tree.map(
        lambda _, table_and_state: table_and_state[0],
        local_tables,
        post_results,
    )
    updated_opt_states = jax.tree.map(
        lambda _, table_and_state: table_and_state[1],
        local_tables,
        post_results,
    )
    return updated_tables, updated_opt_states

  bound_sharded_axes = _bound_axes(tuple(jax.tree.leaves(sharded_axes)))
  if mesh is None or not any_sharded or bound_sharded_axes:
    new_tables, new_states = _step_body(
        tables,
        prepared_opt_states,
        grad_outputs,
        query_indices,
        table_residuals,
    )
    return (
        (new_tables[0], new_states[0])
        if is_single
        else (new_tables, new_states)
    )

  table_specs, index_specs, grad_specs = _build_shard_map_specs(
      tables, query_indices, mesh, table_shardings, sharded_axes
  )
  opt_state_specs = jax.tree.map(
      lambda table, table_optimizer, table_spec: (
          sharding_lib.get_opt_state_spec(table_optimizer, table, table_spec)
      ),
      tables,
      optimizers,
      table_specs,
  )
  residual_specs = _residual_specs(tables, grad_specs, table_residuals)
  new_tables, new_states = jax.shard_map(
      _step_body,
      mesh=mesh,
      in_specs=(
          table_specs,
          opt_state_specs,
          grad_specs,
          index_specs,
          residual_specs,
      ),
      out_specs=(table_specs, opt_state_specs),
  )(tables, prepared_opt_states, grad_outputs, query_indices, table_residuals)
  return (
      (new_tables[0], new_states[0]) if is_single else (new_tables, new_states)
  )


def _build_serving_indices(
    _,
    table_gather_ids: jax.Array,
    table_scatter_ids: jax.Array | None,
    table_gains: jax.Array | None,
    table_row_lengths: jax.Array | None,
    table_row_splits: jax.Array | None,
) -> jax.Array | tuple[jax.Array | None, ...]:
  """Packs per-table serving inputs into the tuple format expected by `ServingLookupStrategy`."""
  if table_row_splits is not None and table_row_lengths is not None:
    raise ValueError("row_lengths and row_splits are mutually exclusive.")
  rest: list[jax.Array | None] = [
      table_scatter_ids,
      table_gains,
      table_row_lengths,
      table_row_splits,
  ]
  while rest and rest[-1] is None:
    rest.pop()
  if not rest:
    return table_gather_ids
  return (table_gather_ids, *rest)


def _build_serving_strategy(
    single_table: jax.Array,
    table_batch_size: int | None,
    table_is_univalent: bool,
    table_pad_value: int | None,
    table_oob_policy: strategy_lib.OobPolicy | str,
    table_strategy: strategy_lib.ServingLookupStrategy | None,
) -> strategy_lib.ServingLookupStrategy:
  """Resolves the per-table `ServingLookupStrategy` instance."""
  if table_strategy is not None:
    return table_strategy
  return strategy_lib.ServingLookupStrategy(
      batch_size=table_batch_size,
      is_univalent=table_is_univalent,
      pad_value=table_pad_value,
      oob_policy=table_oob_policy,
      vocab_size=single_table.shape[0],
  )


def lookup_serving[TableTree: PyTree[jax.Array]](
    table: TableTree,
    gather_ids: PyTree[jax.Array],
    scatter_ids: PyTree[jax.Array | None] = None,
    gains: PyTree[jax.Array | None] = None,
    row_lengths: PyTree[jax.Array | None] = None,
    row_splits: PyTree[jax.Array | None] = None,
    *,
    batch_size: PyTree[int | None] = None,
    is_univalent: PyTree[bool] = False,
    combiner: PyTree[combiner_lib.Combiner | str] = combiner_lib.Combiner.SUM,
    pad_value: PyTree[int | None] = None,
    oob_policy: PyTree[strategy_lib.OobPolicy | str] = (
        strategy_lib.OobPolicy.UNCHECKED
    ),
    strategy: PyTree[strategy_lib.ServingLookupStrategy | None] = None,
    quantization_config: PyTree[
        quantization_spec.QuantizationConfig | None
    ] = None,
    mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh | None = None,
    sharding: PyTree[TableSharding] = None,
    sharding_mode: (
        sharding_lib.ShardingMode | str
    ) = sharding_lib.ShardingMode.MOD,
) -> TableTree:
  """Convenience helper for forward-only serving lookup with fused gather-scatter.

  Executes an efficient forward-only embedding lookup combining gather and
  scatter in a single fused HLO computation without communication or backward
  pass support. Supports both single-table and fused multi-table PyTree
  lookups; for multi-table calls, optional arguments may be passed as a single
  value (broadcast across tables) or as a PyTree matching ``table``.

  Args:
    table: Embedding weight table array of shape ``[vocab_size,
      embedding_dim]``, or a PyTree of table arrays for fused multi-table
      execution.
    gather_ids: 1D array of table row indices to gather, or a PyTree matching
      ``table``.
    scatter_ids: Optional 1D array of batch row indices to scatter gathered
      vectors into. If ``None``, the lookup is pooled by ``row_lengths`` or
      ``row_splits`` when given, and gather-only otherwise.
    gains: Optional 1D array of elementwise weights for gathered vectors (also
      applied to gather-only lookups).
    row_lengths: Optional ``[batch_size]`` number of IDs per sample. Without
      ``scatter_ids``, sorted scatter IDs are expanded from it on SparseCore
      (CSR input). It is also the divisor for the ``"mean"`` / ``"sqrtn"``
      combiners; when omitted it is computed on SparseCore via ``sc_scatter``.
    row_splits: Optional ``[batch_size + 1]`` CSR row offsets. Alternative to
      ``row_lengths``; without ``scatter_ids``, sorted scatter IDs are expanded
      directly from ``row_splits`` on SparseCore.
    batch_size: Fixed batch size for multivalent scatter. Defaults to
      ``row_lengths.shape[0]`` when ``row_lengths`` is given, or
      ``row_splits.shape[0] - 1`` when ``row_splits`` is given.
    is_univalent: Whether the lookup is univalent (pure 1D gather, no scatter).
    combiner: Reduction combiner: ``"sum"``, ``"mean"``, or ``"sqrtn"``, all
      executed inside the fused SparseCore region.
    pad_value: Optional sentinel marking padded entries of ``gather_ids`` (e.g.
      ``2**31 - 1``). Padding must be tail-only: all entries at and after the
      first padded position are padding. Padded entries contribute nothing and
      are excluded from the ``"mean"`` / ``"sqrtn"`` divisor.
    oob_policy: Handling of out-of-vocabulary ``gather_ids``: ``"unchecked"``
      (default), ``"zero"`` (contribute nothing), or ``"clamp"`` (clip into
      range).
    strategy: Optional ``ServingLookupStrategy`` instance. Defaults to
      ``ServingLookupStrategy(batch_size, is_univalent, pad_value, oob_policy,
      vocab_size=table.shape[0])``.
    quantization_config: Optional ``QuantizationConfig`` instance or PyTree
      matching ``table`` for pre-aggregation simulated quantization. Requires
      ``float32`` tables. ``None`` disables quantization.
    mesh: Optional JAX device mesh forwarded to ``lookup()``.
    sharding: Optional table sharding specification forwarded to ``lookup()``.
    sharding_mode: Vocabulary sharding mode forwarded to ``lookup()``.

  Returns:
    Pooled activation array of shape ``[batch_size, embedding_dim]`` (or
    ``[num_gather_ids, embedding_dim]`` if univalent), or a PyTree of
    activation arrays matching the structure of ``table``.
  """
  is_single = isinstance(table, jax.Array)
  tables = (table,) if is_single else table
  indices = jax.tree.map(
      _build_serving_indices,
      tables,
      _broadcast_per_table(
          tables, gather_ids, jax.Array, "gather_ids", is_single=is_single
      ),
      _broadcast_per_table(
          tables,
          scatter_ids,
          jax.Array,
          "scatter_ids",
          is_single=is_single,
          allow_none=True,
      ),
      _broadcast_per_table(
          tables,
          gains,
          jax.Array,
          "gains",
          is_single=is_single,
          allow_none=True,
      ),
      _broadcast_per_table(
          tables,
          row_lengths,
          jax.Array,
          "row_lengths",
          is_single=is_single,
          allow_none=True,
      ),
      _broadcast_per_table(
          tables,
          row_splits,
          jax.Array,
          "row_splits",
          is_single=is_single,
          allow_none=True,
      ),
  )
  resolved_strategies = jax.tree.map(
      _build_serving_strategy,
      tables,
      _broadcast_per_table(
          tables,
          batch_size,
          int,
          "batch_size",
          is_single=is_single,
          allow_none=True,
      ),
      _broadcast_per_table(
          tables, is_univalent, bool, "is_univalent", is_single=is_single
      ),
      _broadcast_per_table(
          tables,
          pad_value,
          int,
          "pad_value",
          is_single=is_single,
          allow_none=True,
      ),
      _broadcast_per_table(
          tables,
          oob_policy,
          (strategy_lib.OobPolicy, str),
          "oob_policy",
          is_single=is_single,
      ),
      _broadcast_per_table(
          tables,
          strategy,
          strategy_lib.ServingLookupStrategy,
          "strategy",
          is_single=is_single,
          allow_none=True,
      ),
  )
  return lookup(
      table,
      indices[0] if is_single else indices,
      mesh=mesh,
      sharding=sharding,
      sharding_mode=sharding_mode,
      combiner=combiner,
      strategy=resolved_strategies[0] if is_single else resolved_strategies,
      quantization_config=quantization_config,
  )[0]
