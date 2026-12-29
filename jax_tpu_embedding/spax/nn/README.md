# SPAX `nn`: Embedding Lookup & Update Strategies

`nn/` provides the unified SparseCore embedding execution engine (`nn.lookup`
and `nn.apply_and_update`) built around a pluggable 5-stage `LookupStrategy`
interface in `strategy/`.

## Execution Pipeline Overview

Both `nn.lookup` and `nn.apply_and_update` accept a single `jax.Array` table or
an arbitrary PyTree of tables (such as a `dict[str, jax.Array]` or
`tuple[jax.Array, ...]`) across both local/replicated (`mesh=None`) and
distributed SPMD (`mesh` + `sharding`) execution, and execute in three phases:

1.  **Phase 1 — TensorCore Pre-processing (Outside SparseCore)**:
    *   In `nn.lookup`, calls
        `strategy.prepare_forward(indices, embedding_dim=..., dtype=...)` to
        normalize raw caller inputs into a `PreparedInputs` PyTree dataclass and
        pre-allocate the destination pooling buffer (`init_buf`) on TensorCore.
    *   In `nn.apply_and_update`, calls `optimizer.prepare_step(opt_state)` for
        each table. Only tables without forward residuals need
        `strategy.prepare_backward(indices, grad_output=..., opt_state=...)`.
2.  **Phase 2 — Fused SparseCore Execution (`compute_type="tpu_embedding"`)**:
    *   Wraps the entire single- or multi-table execution (`_sc_lookup` /
        `_sc_step`) in a single
        `@xla_metadata_call(compute_type="tpu_embedding", inlineable="false")`
        region. In both passes, SPAX traces each stage for all participating
        tables before starting the next stage. The built-in strategies still
        compute each table's results independently. Batching stage calls does
        not fuse the tables into a single kernel.
    *   **Forward (`_run_forward_stages`)**:
        1.  `partition_and_sort_ids`: Maps global IDs to shard-local IDs and
            computes per-shard send counts/offsets and `StrategyContext`.
        2.  `scatter_ids`: Exchanges IDs across the mesh via SparseCore
            all-to-all (`collectives.ragged_a2a_sc`), returning `received_ids`
            and `RaggedA2ARoutingInfo`.
        3.  `gather_vectors`: Gathers embedding rows from the local table shard
            via `primitives.sc_gather` (or `primitives.sc_sparse_gather` over
            CSR row pointers in `DedupedCsrLookupStrategy`).
        4.  `exchange_vectors`: Routes gathered vectors back to the requesting
            shards via SparseCore all-to-all. When `quantization_config` is
            provided, pre-aggregation simulated quantization
            (`FixedQuantizationConfig` or `AbsmaxQuantizationConfig`) runs on
            the returned vectors inside the same SparseCore region before
            pooling.
        5.  `reduce_vectors`: Scatters and pools vectors into
            `[batch_size, embedding_dim]` activations via
            `primitives.sc_scatter`.
    *   **Backward (`_run_backward_stages`)**:
        1.  Reuses `(prepared_inputs, routing_info, ctx)` from `residuals`.
            Only tables without residuals rerun `partition_and_sort_ids` and
            `scatter_ids`.
        2.  `local_gradient_reduction` (Stage 5\*): Unpools upstream
            `grad_output` `[batch_size, embedding_dim]` into per-lookup gradient
            vectors.
        3.  `exchange_gradient_vectors` (Stage 4\*): Routes gradient vectors
            back to shard owners (and reduces across `replicate_axes` if the
            table is replicated across data-parallel axes).
        4.  `fused_scatter_and_optimizer_update` (Stage 3\*): Coalesces sparse
            gradients and updates `table` and `opt_state` in-place via
            `optimizer.apply_sparse_update(...)` without materializing a dense
            `[vocab_size, embedding_dim]` gradient table.
3.  **Phase 3 — TensorCore Post-processing (Outside SparseCore)**:
    *   In `nn.lookup`, calls
        `strategy.post_forward(activations, inputs, combiner)` on TensorCore and
        returns `(activations, residuals)`.
    *   In `nn.apply_and_update`, calls
        `optimizer.post_step(new_table, new_opt_state)` on TensorCore.

-----

## Picking a Strategy from `strategy/`

The `nn/strategy/` package provides five built-in strategies:

| Strategy | Input Format (`indices`) | Supported Execution Modes | Combiners | Backward (`apply_and_update`) | Typical Use Case |
| :-- | :-- | :-- | :-- | :-- | :-- |
| `DenseLookupStrategy` ([`strategy/dense.py`](strategy/dense.py)) | `jax.Array` of shape `[batch_size, valency]` (multivalent) or `[batch_size]` (univalent 1D) | Local (`mesh=None`) and SPMD sharded (`mesh` + `sharding`) | `SUM`, `MEAN`, `SQRTN` | Yes (and `jax.grad` on single device) | Default strategy (`strategy=None`) for fixed-valency dense ID tensors |
| `RaggedLookupStrategy` ([`strategy/ragged.py`](strategy/ragged.py)) | `(values, row_splits)` (normalized to `(values, row_lengths)` in `prepare_forward` / `prepare_backward`) | Local (`mesh=None`) and SPMD sharded (`mesh` + `sharding`) | `SUM`, `MEAN`, `SQRTN` | Yes (and `jax.grad` on single device) | Variable-length multivalent features represented with ragged `row_splits` |
| `DedupedCsrLookupStrategy` ([`strategy/csr.py`](strategy/csr.py)) | `(row_ptrs, indices, segment_ids, gains)` | Local and SPMD sharded (`num_shards >= 1`) | `SUM` only (fold `MEAN`/`SQRTN` into `gains` during CSR preprocessing) | Yes | Local or sharded training with host CSR bucketing and SparseCore hardware ID deduplication (`sparse_map_row`) |
| `ServingLookupStrategy` ([`strategy/serving.py`](strategy/serving.py)) | `gather_ids` (1D) or `(gather_ids[, scatter_ids][, gains][, row_lengths][, row_splits])` (pass `scatter_ids=None` for CSR row input) | Local / replicated (`mesh=None`, forward-only) | `SUM`, `MEAN`, `SQRTN` | No (`NotImplementedError`) | Low-latency inference with optional tail padding (`pad_value`, `PadMode`) and OOB handling (`OobPolicy`) |
| `PallasServingLookupStrategy` ([`strategy/pallas_serving.py`](strategy/pallas_serving.py)) | `gather_ids` (1D) or `(gather_ids, None[, gains][, row_lengths][, row_splits])` | Local / replicated (`mesh=None`, forward-only) | `SUM`, `MEAN`, `SQRTN` | No (`NotImplementedError`) | Fused SparseCore Pallas CSR/univalent serving lookup without intermediate HBM round-trips; mixable per table with `ServingLookupStrategy` |

### 1\. Default Dense Strategy (`DenseLookupStrategy`)

When `strategy=None` (the default), `nn.lookup` and `nn.apply_and_update` use
`nn.strategy.DenseLookupStrategy()`:

```python
import jax.numpy as jnp
from jax_tpu_embedding.spax import nn
from jax_tpu_embedding.spax import optimizer

table = jnp.ones((1024, 128), dtype=jnp.float32)
# 2D fixed-valency input: [batch_size=2, valency=3]
indices = jnp.array([[0, 5, 9], [2, 5, 7]], dtype=jnp.int32)

strategy = nn.strategy.DenseLookupStrategy()
opt = optimizer.AdaGrad(learning_rate=0.1)
opt_state = opt.init(table)

# Forward pass
activations, residuals = nn.lookup(
    table,
    indices,
    combiner=nn.Combiner.MEAN,
    strategy=strategy,
)

# Fused backward pass + in-place optimizer update
grad_output = jnp.ones_like(activations)
new_table, new_opt_state = nn.apply_and_update(
    table,
    opt_state,
    grad_output=grad_output,
    optimizer=opt,
    combiner=nn.Combiner.MEAN,
    strategy=strategy,
    residuals=residuals,
)
```

### 2\. Variable-Length Ragged Strategy (`RaggedLookupStrategy`)

Use `nn.strategy.RaggedLookupStrategy()` when each sample in the batch has a
variable number of IDs described by `values` (`[N]`) and `row_splits`
(`[batch_size + 1]`):

```python
values = jnp.array([10, 20, 30, 40, 50], dtype=jnp.int32)
row_splits = jnp.array([0, 2, 5], dtype=jnp.int32)  # batch_size = 2
ragged_strategy = nn.strategy.RaggedLookupStrategy()

# Forward lookup
activations, residuals = nn.lookup(
    table,
    (values, row_splits),
    mesh=mesh,
    sharding="model",
    sharding_mode=nn.ShardingMode.MOD,
    combiner=nn.Combiner.SQRTN,
    strategy=ragged_strategy,
)

# Backward + update reusing forward residuals (or pass `indices=(values, row_splits)`)
new_table, new_opt_state = nn.apply_and_update(
    table,
    opt_state,
    grad_output=grad_output,
    optimizer=opt,
    mesh=mesh,
    sharding="model",
    sharding_mode=nn.ShardingMode.MOD,
    combiner=nn.Combiner.SQRTN,
    strategy=ragged_strategy,
    residuals=residuals,
)
```

### 3\. Hardware-Deduplicated CSR Strategy (`DedupedCsrLookupStrategy`)

Use `nn.strategy.DedupedCsrLookupStrategy(local_batch_size=...,
max_ids_per_device=..., max_unique_ids_per_device=...)` for local or
multi-shard tables (`num_shards >= 1`) when inputs are pre-partitioned by
destination TPU device shard into CSR format
`(row_ptrs, indices, segment_ids, gains)`.

> NOTE: `row_ptrs[i]` is the END of shard `i`'s ids in `indices`; shard `i`
> starts at `row_ptrs[i-1]` rounded up to 8 (shard 0 at 0), and trailing entries
> repeat the aligned last end to pad `row_ptrs` to a fixed width. Because SPAX
> runs in SparseCore MegaCore mode (all SparseCores on a TPU device act as a
> single unit), each CSR row targets a TPU device shard rather than an
> individual SparseCore: `max_ids_per_device` bounds the ids a device sends to
> any one target TPU device shard, and `max_unique_ids_per_device` bounds the
> distinct ones, sizing the per-row SparseCore buffers and the exchange buffers.
> `DedupedCsrLookupStrategy` runs inside a single fused SparseCore region
> (`nn.lookup` / `nn.apply_and_update` open the region; `wrap_forward` /
> `wrap_backward` wrap standalone calls) using `primitives.sc_sparse_gather`
> and only supports `Combiner.SUM`; fold `MEAN` or `SQRTN` scaling into `gains`
> during host CSR preprocessing. Pad `indices` and `segment_ids` with the
> strategy's `pad_value` (default `INT32_MAX`), which must be larger than every
> real id and sample id; the strategy passes it on to the optimizer.

> IMPORTANT: Compile sharded lookups and updates (`DenseLookupStrategy`,
> `RaggedLookupStrategy`, and `DedupedCsrLookupStrategy`) with both
> `xla_tpu_sc_enable_collectives_in_tpu_embedding` and
> `xla_tpu_debug_disable_sparse_core_all_to_all_spmem_bounce_buffer` enabled,
> e.g. `jax.jit(..., compiler_options={...: True, ...: True})`.

```python
csr_strategy = nn.strategy.DedupedCsrLookupStrategy(
    local_batch_size=local_batch_size,
    max_ids_per_device=local_batch_size * valency,
    max_unique_ids_per_device=local_batch_size * valency,
    pad_value=PAD_VALUE,
)
csr_inputs = (row_ptrs, csr_indices, segment_ids, gains)

activations, residuals = nn.lookup(
    table,
    csr_inputs,
    mesh=mesh,
    sharding="model",
    strategy=csr_strategy,
)

new_table, new_opt_state = nn.apply_and_update(
    table,
    opt_state,
    grad_output=grad_output,
    optimizer=opt,
    mesh=mesh,
    sharding="model",
    strategy=csr_strategy,
    residuals=residuals,
)
```

### 4\. Forward-Only Serving Strategy (`ServingLookupStrategy`)

Use `nn.strategy.ServingLookupStrategy` (or `nn.lookup_serving`) for local or
replicated inference workloads. Pooled lookups accept either COO `scatter_ids`
or CSR `row_lengths` / `row_splits` (with `scatter_ids=None`, expanding
`row_lengths` or `row_splits` into sorted `scatter_ids` on SparseCore and
defaulting `batch_size` to the number of rows):

```python
serving_strategy = nn.strategy.ServingLookupStrategy(
    batch_size=2,
    pad_value=-1,
    pad_mode=nn.strategy.PadMode.MASK,
    oob_policy=nn.strategy.OobPolicy.ZERO,
    vocab_size=table.shape[0],
)

gather_ids = jnp.array([3, 7, 12, -1], dtype=jnp.int32)
scatter_ids = jnp.array([0, 0, 1, 0], dtype=jnp.int32)
gains = jnp.array([1.0, 0.5, 2.0, 0.0], dtype=jnp.float32)

# COO serving lookup with explicit scatter_ids
activations, _ = nn.lookup(
    table,
    (gather_ids, scatter_ids, gains),
    combiner=nn.Combiner.MEAN,
    strategy=serving_strategy,
)

# CSR serving lookup with row_lengths (no scatter_ids needed)
row_lengths = jnp.array([2, 1], dtype=jnp.int32)
activations_csr = nn.lookup_serving(
    table,
    gather_ids,
    gains=gains,
    row_lengths=row_lengths,
    pad_value=-1,
    oob_policy=nn.strategy.OobPolicy.ZERO,
    combiner=nn.Combiner.MEAN,
)

# Fused SparseCore Pallas serving lookup (mixable per table with ServingLookupStrategy)
activations_pallas = nn.lookup_serving(
    table,
    gather_ids,
    gains=gains,
    row_lengths=row_lengths,
    combiner=nn.Combiner.MEAN,
    strategy=nn.strategy.PallasServingLookupStrategy(
        pad_value=-1,
        oob_policy=nn.strategy.OobPolicy.ZERO,
    ),
)
```

### 5\. Multi-Table PyTree Execution

When `table` is a PyTree (for example, `dict[str, jax.Array]` or
`tuple[jax.Array, ...]`), `nn.lookup` and `nn.apply_and_update` execute all
tables together across both local/replicated (`mesh=None`) and distributed SPMD
(`mesh` + `sharding`) meshes. You can pass a single `LookupStrategy`,
`FusedOptimizer`, or `sharding` spec (broadcast across all tables) or a matching
PyTree of per-table configurations:

```python
tables = {"user": user_table, "item": item_table}
indices = {
    "user": user_dense_ids,
    "item": (item_values, item_row_splits),
}
strategies = {
    "user": nn.strategy.DenseLookupStrategy(),
    "item": nn.strategy.RaggedLookupStrategy(),
}
optimizers = {
    "user": optimizer.AdaGrad(learning_rate=0.05),
    "item": optimizer.SGD(learning_rate=0.01),
}
opt_states = {k: optimizers[k].init(tables[k]) for k in tables}

acts, residuals = nn.lookup(tables, indices, strategy=strategies)
new_tables, new_opt_states = nn.apply_and_update(
    tables,
    opt_states,
    grad_output=grads,
    optimizer=optimizers,
    strategy=strategies,
    residuals=residuals,
)
```

-----

## Defining a Custom Strategy

To customize how your model prepares inputs, routes/gathers embeddings, pools
activations, or computes backward updates, subclass either:

*   **`nn.strategy.DenseLookupStrategy`** (recommended when keeping standard
    local/all-to-all routing, `sc_gather`, and optimizer scatter stages, and
    only customizing input normalization, pooling, or TensorCore hooks).
*   **`nn.strategy.LookupStrategy`** ([`strategy/base.py`](strategy/base.py),
    when implementing all 5 forward stages and 3 backward adjoint stages from
    scratch).

### Core Data Containers & Contracts

Custom strategies exchange data across stages using three JAX PyTree dataclasses
defined in [`strategy/base.py`](strategy/base.py):

1.  **`PreparedInputs`**: Built by `prepare_forward` (in `nn.lookup`) or
    `prepare_backward` (in `nn.apply_and_update`) on TensorCore before entering
    the SparseCore pipeline, and passed as `inputs` to Stages 1, 5, 5\*, and
    `post_forward`.
    *   `indices: RawInputs` (`jax.Array | tuple[jax.Array, ...]`) — normalized
        lookup arrays. All tuple elements should be `jax.Array`s (for custom
        strategies with optional inputs, encode optionality via tuple length,
        e.g. `(ids,)` vs. `(ids, gains)`, rather than inserting `None`
        elements; `ServingLookupStrategy` and `PallasServingLookupStrategy` are
        the only built-in strategies that accept positional `None` placeholders,
        such as `scatter_ids=None` for CSR serving).
    *   `segment_ids: jax.Array | None` — `[N]` mapping from each lookup to its
        output batch row `[0, batch_size)` (or `None` when not needed, such as
        1D dense, CSR, or serving).
    *   `init_buf: jax.Array | None` — pre-allocated
        `[batch_size, embedding_dim]` zero buffer hoisted to TensorCore for
        `sc_scatter` pooling (`None` during the backward pass or when no scatter
        buffer is needed). Unwrap inside `reduce_vectors` via
        `nn.strategy.require(inputs, "init_buf")`.
2.  **`StrategyContext`**: Carries in-pipeline SparseCore intermediates from
    Stage 1 (`partition_and_sort_ids`) to Stage 5 (`reduce_vectors` and
    `local_gradient_reduction`).
    *   Built-in fields include `sort_idx`, `row_lengths`, `gains`, `rev_idx`,
        `send_counts`, and `scatter_ids`.
    *   If your strategy requires custom per-step state, subclass
        `StrategyContext` with `@jax.tree_util.register_dataclass` and
        `@dataclasses.dataclass(eq=False)` (marking any non-array compile-time
        constants with `jax.tree.static()`).
3.  **`RaggedA2ARoutingInfo`**: Returned by Stage 2 (`scatter_ids`) and passed
    to Stage 3 (`gather_vectors`) and Stage 4 (`exchange_vectors` and
    `exchange_gradient_vectors`) to avoid recomputing all-to-all buffer offsets.

### Methods to Override

Preparation, postprocessing, and pipeline wrappers are **per-table instance
methods**. If a wrapper returns a different callable, SPAX runs each table's
pipeline separately for that pass. To customize a stage across tables, override
its class method instead.

| Instance method | Purpose |
| :-- | :-- |
| `prepare_forward(self, inputs, *, embedding_dim=None, dtype=None)` | Normalize inputs and allocate `init_buf` on TensorCore. |
| `prepare_backward(self, inputs, *, grad_output=None, opt_state=None)` | Prepare inputs on TensorCore when forward residuals are unavailable. |
| `post_forward(self, activations, inputs, combiner=Combiner.SUM)` | Process pooled activations on TensorCore. |
| `wrap_forward(self, forward_fn)` / `wrap_backward(self, backward_fn)` | Wrap a table's full pipeline at trace time. |

Each **SparseCore stage** is a `@classmethod` that takes `cls` and `batch`.
SPAX groups adjacent tables of the same concrete strategy class in PyTree leaf
order. For example, `[dense, dense, ragged, dense]` gives three calls per
forward stage, with batch sizes 2, 1, and 1.

Each batch is a sequence of immutable `nn.strategy` records, one per table.
Read each table's settings from `item.strategy`; shapes and settings can differ
within a batch. Return one result per record in the same order. If your override
requires matching shapes, check them first and fall back to the inherited stage
(e.g., `super().gather_vectors(batch)`) when they differ.

| Class method | Record in `batch` | Result per table |
| :-- | :-- | :-- |
| `partition_and_sort_ids` | `PartitionInput` | `(send_ids, send_counts, send_offsets, context)` |
| `scatter_ids` | `ScatterInput` | `(received_ids, routing_info)` |
| `gather_vectors` | `GatherInput` | Gathered vectors |
| `exchange_vectors` | `ExchangeInput` | Vectors returned to the requesting shard |
| `reduce_vectors` | `ReduceInput` | Pooled activations |
| `local_gradient_reduction` | `GradientInput` | Per-lookup gradients |
| `exchange_gradient_vectors` | `ExchangeInput` | `(routed_grads, routed_indices)` |
| `fused_scatter_and_optimizer_update` | `UpdateInput` | `(new_table, new_opt_state)` |

Both exchange stages read `item.vectors`. For a direct call with one table,
pass a one-element sequence and unpack the single result:

```python
strategy = nn.strategy.DenseLookupStrategy()
received_ids = jnp.array([0, 1], dtype=jnp.int32)
(vectors,) = strategy.gather_vectors([
    nn.strategy.GatherInput(strategy, table, received_ids),
])
```

### End-to-End Example: Custom Weighted Strategy

`WeightedDenseLookupStrategy` takes `(indices, gains)`, both shaped
`[batch_size, valency]`. It keeps each table's gains in input order, weights
vectors before pooling, and applies the same weights to per-lookup gradients
before routing them back to the shard owners.

```python
from collections.abc import Sequence
from typing import Self, override

import jax
import jax.numpy as jnp
from jax_tpu_embedding.spax import nn
from jax_tpu_embedding.spax import optimizer
from jax_tpu_embedding.spax import primitives


class WeightedDenseLookupStrategy(nn.strategy.DenseLookupStrategy):
  """Custom strategy for 2D dense indices with per-lookup float gains."""

  @override
  def prepare_forward(
      self,
      inputs: jax.Array | tuple[jax.Array, ...] | nn.strategy.PreparedInputs,
      *,
      embedding_dim: int | None = None,
      dtype: jax.typing.DTypeLike | None = None,
  ) -> nn.strategy.PreparedInputs:
    if isinstance(inputs, nn.strategy.PreparedInputs):
      return inputs
    if not isinstance(inputs, (tuple, list)) or len(inputs) != 2:
      raise TypeError("Expected an (indices, gains) pair.")
    indices, gains = inputs
    if indices.ndim != 2 or indices.shape != gains.shape:
      raise ValueError("Expected matching 2D indices and gains.")
    batch_size, valency = indices.shape
    segment_ids = jnp.repeat(jnp.arange(batch_size, dtype=jnp.int32), valency)
    init_buf = None
    if embedding_dim is not None and dtype is not None and batch_size > 0:
      init_buf = jnp.zeros((batch_size, embedding_dim), dtype=dtype)
    return nn.strategy.PreparedInputs(
        indices=(indices.reshape(-1), gains.reshape(-1)),
        segment_ids=segment_ids,
        init_buf=init_buf,
    )

  @override
  def prepare_backward(
      self,
      inputs: jax.Array | tuple[jax.Array, ...] | nn.strategy.PreparedInputs,
      *,
      grad_output: jax.Array | None = None,
      opt_state: object = None,
  ) -> nn.strategy.PreparedInputs:
    del grad_output, opt_state
    # Without embedding_dim and dtype, preparation skips the pooling buffer.
    return self.prepare_forward(inputs)

  @classmethod
  @override
  def partition_and_sort_ids(
      cls, batch: Sequence[nn.strategy.PartitionInput[Self]]
  ) -> Sequence[
      tuple[jax.Array, jax.Array, jax.Array, nn.strategy.StrategyContext]
  ]:
    results = []
    for item in batch:
      if not isinstance(item.inputs.indices, tuple):
        raise TypeError("Expected prepared (flat_indices, flat_gains).")
      indices, gains = item.inputs.indices
      ids, counts, offsets, sort_idx = nn.partition_and_sort_ids(
          indices,
          vocab_size=item.vocab_size,
          num_shards=item.num_shards,
          mode=item.mode,
      )
      context = nn.strategy.StrategyContext(sort_idx=sort_idx, gains=gains)
      results.append((ids, counts, offsets, context))
    return results

  @classmethod
  @override
  def reduce_vectors(
      cls, batch: Sequence[nn.strategy.ReduceInput[Self]]
  ) -> Sequence[jax.Array]:
    results = []
    for item in batch:
      vectors = item.returned_vectors
      if item.context.sort_idx is not None:
        # Restore input order before matching each vector to its gain.
        inv_sort_idx = jnp.argsort(item.context.sort_idx)
        vectors = primitives.sc_gather(vectors, inv_sort_idx)
      gains = nn.strategy.require(item.context, "gains").astype(vectors.dtype)
      init_buf = nn.strategy.require(item.inputs, "init_buf")
      segment_ids = nn.strategy.require(item.inputs, "segment_ids")
      valency = segment_ids.shape[0] // max(init_buf.shape[0], 1)
      acts = primitives.sc_scatter(
          init_buf,
          segment_ids,
          vectors * gains[:, None],
          indices_are_sorted=True,
      )
      results.append(acts / nn.get_combiner_scale(item.combiner, valency))
    return results

  @classmethod
  @override
  def local_gradient_reduction(
      cls, batch: Sequence[nn.strategy.GradientInput[Self]]
  ) -> Sequence[jax.Array]:
    results = []
    for item in batch:
      segment_ids = nn.strategy.require(item.inputs, "segment_ids")
      valency = segment_ids.shape[0] // max(item.grad_output.shape[0], 1)
      scale = nn.get_combiner_scale(item.combiner, valency)
      grads = primitives.sc_gather(item.grad_output, segment_ids)
      gains = nn.strategy.require(item.context, "gains").astype(grads.dtype)
      grads = grads * (gains[:, None] / scale)
      if item.context.sort_idx is not None:
        grads = primitives.sc_gather(grads, item.context.sort_idx)
      results.append(grads)
    return results
```

You can then pass `WeightedDenseLookupStrategy()` directly into `nn.lookup` and
`nn.apply_and_update` inside your model's training step:

```python
custom_strategy = WeightedDenseLookupStrategy()
opt = optimizer.SGD(learning_rate=0.1)

table = jnp.arange(32, dtype=jnp.float32).reshape(8, 4)
opt_state = opt.init(table)
indices = jnp.array([[0, 1], [2, 3]], dtype=jnp.int32)
gains = jnp.array([[0.5, 1.5], [2.0, 0.25]], dtype=jnp.float32)

@jax.jit
def train_step(tbl, state, idx, w):
  acts, residuals = nn.lookup(
      tbl,
      (idx, w),
      combiner=nn.Combiner.SUM,
      strategy=custom_strategy,
  )
  loss, grad_output = jax.value_and_grad(lambda x: jnp.sum(x**2))(acts)
  new_tbl, new_state = nn.apply_and_update(
      tbl,
      state,
      grad_output=grad_output,
      optimizer=opt,
      combiner=nn.Combiner.SUM,
      strategy=custom_strategy,
      residuals=residuals,
  )
  return loss, new_tbl, new_state


loss, table, opt_state = train_step(table, opt_state, indices, gains)
```
