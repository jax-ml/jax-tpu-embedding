# SPAX (SparseCore API for JAX)

SPAX provides low-level JAX primitives and high-level embedding, optimizer, and
distributed layers for interacting with SparseCore on TPUs. It offers
flexibility and granular control over SparseCore execution in JAX.

## Package Architecture

*   **`primitives/`**: Low-level JAX primitives targeting SparseCore
    (`sc_gather`, `sc_sparse_gather`, `sc_scatter`, `sc_bincount`,
    `sc_all_to_all`, `sc_coo_to_csr`, `sc_sort_lexicographic`,
    `sparse_map_row`, `sparse_iota`, `dynamic_slice_csr`, `bounded_shape`).
*   **`kernels/`**: Fused Pallas SparseCore kernels (`sc_pallas_lookup`).
*   **[`nn/`](nn/README.md)**: High-level embedding operations (`core`,
    `strategy`, `combiner`, `sharding`, `collectives`, `sc_region`) featuring
    the 5-stage `LookupStrategy` pipeline aligned with XLA SparseCore
    decomposition. See [`nn/README.md`](nn/README.md) for choosing a built-in
    strategy or defining a custom `LookupStrategy`.
*   **`optimizer/`**: SparseCore-optimized optimizers implementing the
    `FusedOptimizer` protocol (`SGD`, `AdaGrad`, `Adam`, `FTRL`).
*   **`testing/`**: Test utilities and serving/mesh fixtures (`test_util`,
    `serving_fixtures`).
*   **`benchmarks/`**: Serving lookup benchmarks (`serving_bench`).
*   **`examples/`**:
    *   **`replicated/`**: Single-device/replicated embedding lookups and
        auto/manual differentiation examples.
    *   **`sharded/`**: Multi-device SPMD distributed embedding table examples.

-----

## 5-Stage XLA SparseCore Decomposition

The SPAX public API (`nn.lookup` and `nn.apply_and_update`) executes in three
phases: TensorCore pre-processing (`strategy.prepare_forward` in `nn.lookup`;
`optimizer.prepare_step` and `strategy.prepare_backward` in
`nn.apply_and_update`), a fused
`@xla_metadata_call(compute_type="tpu_embedding", inlineable="false")` region
running the 5-stage SparseCore pipeline below, and TensorCore post-processing
(`strategy.post_forward` and `optimizer.post_step`).

Inside the SparseCore region, the forward stages are:

1.  **Stage 1 (`partition_and_sort_ids`)**: Partitions global embedding IDs into
    local offsets per shard (`ShardingMode.MOD` or `ShardingMode.DIV`) and
    computes All-to-All send counts.
2.  **Stage 2 (`scatter_ids`)**: Coordinates metadata across the mesh and
    exchanges IDs with shard owners via `ragged_a2a_sc`.
3.  **Stage 3 (`gather_vectors`)**: Gathers embedding vectors locally from the
    table on SparseCore via `sc_gather` (or `sc_sparse_gather` for CSR inputs).
4.  **Stage 4 (`exchange_vectors`)**: Routes gathered embedding vectors back to
    origin devices via All-to-All communication.
5.  **Stage 5 (`reduce_vectors`)**: Reduces/pools returned vectors into output
    activations according to the chosen `Combiner` (`SUM`, `MEAN`, `SQRTN`).

In backward execution, the adjoint stages run in reverse:

*   **Stage 5\* (`local_gradient_reduction`)**: Backpropagates through combiner
    to unpool gradient vectors.
*   **Stage 4\* (`exchange_gradient_vectors`)**: Routes gradient vectors back to
    shard owners via All-to-All.
*   **Stage 3\* (`fused_scatter_and_optimizer_update`)**: Updates the embedding
    table in-place directly on SparseCore via `FusedOptimizer` (Zero HBM
    gradient table allocation).

-----

## Quickstart

### 1\. Forward Lookup

```python
from jax_tpu_embedding.spax import nn
import jax
import jax.numpy as jnp

# Define table and 2D batch inputs [batch_size, valency]
table = jnp.zeros((1024, 128), dtype=jnp.float32)
indices = jnp.array([[0, 2], [1, 3]], dtype=jnp.int32)

# Forward lookup (defaults to DenseLookupStrategy; pass a dict/PyTree of tables
# and indices to fuse multiple tables into a single SparseCore call)
acts, residuals = nn.lookup(
    table,
    indices,
    combiner=nn.Combiner.SUM,
    sharding_mode=nn.ShardingMode.MOD,
)

# Local JAX autograd prototyping (single-device dense/ragged strategies only;
# materializes a full [vocab_size, embedding_dim] gradient tensor).
# For sharded or CSR training and in-place updates without materializing a
# full gradient table, use nn.apply_and_update() below.
loss_fn = lambda tbl: jnp.sum(nn.lookup(tbl, indices)[0])
grad_table = jax.grad(loss_fn)(table)
```

### 2\. Fused Backward + In-Place SparseCore Optimizer Update

```python
from jax_tpu_embedding.spax import nn
from jax_tpu_embedding.spax import optimizer

opt = optimizer.SGD(learning_rate=0.01)
opt_state = opt.init(table)
grad_output = jnp.ones((2, 128), dtype=jnp.float32)

# Updates table and optimizer state in-place without materializing full
# grad_table, reusing `residuals` from `nn.lookup` (or pass `indices=indices`
# when running `apply_and_update` standalone).
new_table, new_opt_state = nn.apply_and_update(
    table,
    opt_state,
    grad_output=grad_output,
    optimizer=opt,
    sharding_mode=nn.ShardingMode.MOD,
    combiner=nn.Combiner.SUM,
    residuals=residuals,
)
```

### 3\. Ragged, CSR, Serving & Custom Lookup Strategies

Pass `strategy=...` to `nn.lookup` and `nn.apply_and_update` to select a lookup
strategy. See [`nn/README.md`](nn/README.md) for the full strategy comparison
table, multi-table PyTree examples, and instructions on defining a custom
`LookupStrategy`.

```python
# Variable-length ragged lookup with RaggedLookupStrategy
acts_ragged, residuals_ragged = nn.lookup(
    table,
    (
        jnp.array([0, 1, 2, 3], dtype=jnp.int32),
        jnp.array([0, 1, 4], dtype=jnp.int32),
    ),
    combiner=nn.Combiner.MEAN,
    strategy=nn.strategy.RaggedLookupStrategy(),
)

# Multi-shard CSR lookup with SparseCore sparse_map_row deduplication
acts_csr, residuals_csr = nn.lookup(
    table,
    (row_ptrs, csr_indices, segment_ids, gains),
    mesh=mesh,
    sharding="model",
    strategy=nn.strategy.DedupedCsrLookupStrategy(
        local_batch_size=local_batch_size,
        max_ids_per_device=max_ids_per_device,
        max_unique_ids_per_device=max_unique_ids_per_device,
    ),
)

# Forward-only serving lookup with fused gather-scatter
acts_serving = nn.lookup_serving(
    table,
    gather_ids=jnp.array([0, 1, 2, 3], dtype=jnp.int32),
    scatter_ids=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
    batch_size=2,
    combiner=nn.Combiner.MEAN,
)
```
