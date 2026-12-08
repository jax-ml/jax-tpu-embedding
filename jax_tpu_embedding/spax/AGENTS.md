# SPAX AI Agent Directives

> **Google-internal contributors:** This file is written for the open-source
> layout of the repository (`jax_tpu_embedding/spax/...` paths, `bazel`
> commands) and is exported to GitHub. The translation to the internal layout
> and all internal-only guidance live in
> [`google/AGENTS.md`](google/AGENTS.md), which is not exported. Never add
> internal paths, targets, or links to this file.

These directives define structural, API, and testing conventions for humans and
AI agents modifying SPAX (`jax_tpu_embedding/spax/`), the modular SparseCore API
for JAX. Read [`README.md`](README.md) for the public API overview,
[`nn/README.md`](nn/README.md) for `LookupStrategy` usage and custom strategy
examples, and the repository-root `AGENTS.md` for repository-wide change
description rules.

## Scope and Layering

**Rule**: SPAX is a functional library providing low-level SparseCore JAX
primitives, fused Pallas SparseCore kernels, a 5-stage embedding lookup/update
engine, and fused optimizers. Table stacking, feature stacking, checkpoint
resharding, and host input pipelines belong to higher-level frameworks (such as
`jax_tpu_embedding.sparsecore`). Within SPAX, dependencies flow strictly
downward:

Package       | Role                                                                                                                                                                                                    | Depends on
:------------ | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | :---------
`primitives/` | One `jax.extend.core.Primitive` per module (`sc_gather`, `sc_scatter`, `sc_sparse_gather`, `sc_all_to_all`, `sc_coo_to_csr`, `sc_sort_lexicographic`, `sc_bincount`, `sparse_map_row`, `sparse_iota`, `dynamic_slice_csr`): abstract eval, MLIR lowering, JVP/transpose rules. | JAX only
`kernels/`    | Fused Pallas SparseCore kernels (`sc_pallas_lookup`).                                                                                                                                                   | JAX only
`optimizer/`  | `FusedOptimizer` protocol (`base.py`) and one optimizer per file (`sgd.py`, `adagrad.py`, `adam.py`, `ftrl.py`).                                                                                        | `primitives`
`nn/`         | Public execution engine (`core.py`: `lookup`, `apply_and_update`, `lookup_serving`), `strategy/` (`LookupStrategy` and built-in strategies), `sharding.py`, `collectives.py`, `combiner.py`, `sc_region.py`. | `primitives`, `kernels`, `optimizer`
`testing/`    | Shared test helpers and fixtures (`test_util`, `serving_fixtures`).                                                                                                                                     | JAX only
`examples/`   | Replicated and sharded toy models (also runnable as TPU tests).                                                                                                                                         | `nn`, `optimizer`
`benchmarks/` | Serving lookup benchmarks (`serving_bench`).                                                                                                                                                            | `nn`, `testing`

**How**:

*   Keep `primitives/` and `kernels/` agnostic to `nn/` tables, strategies,
    meshes, and optimizers. A primitive change must make sense for any caller
    (e.g., a general keyword option or rank support), never encode strategy
    semantics. Prefer extending an existing primitive when the underlying HLO op
    is the same.
*   Keep `spax/` -> `sparsecore/` dependencies one-way (`sparsecore/` must not
    depend on `spax/`). `spax/` library targets may only import pure-Python
    `sparsecore/` leaf targets limited to stdlib, `jax`, and `numpy` transitive
    deps (extract shared code if needed; tests and examples are exempt).
*   Every `BUILD` file defaults visibility to the `spax` package tree; only the
    6 top-level public API targets (`spax_lib`, `primitives`, `kernels`,
    `optimizer`, `nn`, `nn/strategy`) expose `//visibility:public`. Keep
    internal sub-targets private to `spax`.

## SparseCore Placement and Execution

**Rule**: Embedding work (ID preprocessing, lookup, combiner, gradient
unpooling, and optimizer updates) executes on SparseCore inside a single fused
SparseCore computation whenever possible. Do not move per-ID work onto
TensorCore or bounce between host and device inside a step.

**How**:

*   Place SparseCore regions with
    `xla_metadata_call(compute_type="tpu_embedding", inlineable="false")`
    directly; do not add wrapper decorators or context managers around it.
*   `nn/core.py` wraps single- and multi-table pipelines in one `tpu_embedding`
    region. Strategies and helpers (`strategy.wrap_forward`,
    `strategy.wrap_backward`, `collectives.ragged_a2a_sc`,
    `csr._run_sparse_map_row`) wrap themselves only when
    `sc_region.in_sc_region()` is false. Never nest one non-inlineable
    `tpu_embedding` call inside another.
*   `prepare_forward`, `prepare_backward`, `post_forward`, `prepare_step`, and
    `post_step` run on TensorCore by design and should only normalize inputs,
    run pre/post hooks, and pre-allocate buffers (`init_buf`). Build per-ID
    logic inside the SparseCore region from `primitives.sc_gather`,
    `primitives.sc_scatter`, `jnp.cumsum`, and `jax.lax.iota` rather than
    `jnp.take`, `x[idx]`, or `x.at[idx]`.
*   SPAX operates in SparseCore MegaCore mode (all SparseCores on a TPU device
    act as one unit), so capacity limits are `*_per_device`, row and
    communication counts align to 8-element units (`PAD_WIDTH` /
    `SPARSE_GATHER_PAD_WIDTH`), metadata arrays should be at least 8 elements
    long and 8-aligned, and `INT32_MAX` is the default padding sentinel.
*   Single-device serving uses `ServingLookupStrategy` (`sc_gather` +
    `sc_scatter`) or `PallasServingLookupStrategy` (`kernels.sc_pallas_lookup`),
    which can be mixed per table in a multi-table PyTree lookup.
*   Sharded lookups and updates (`DenseLookupStrategy`, `RaggedLookupStrategy`,
    and `DedupedCsrLookupStrategy`) require
    `xla_tpu_sc_enable_collectives_in_tpu_embedding` and
    `xla_tpu_debug_disable_sparse_core_all_to_all_spmem_bounce_buffer` passed
    via `jax.jit(..., compiler_options=...)`.
*   Inside `sparse_map_row` callbacks, keep mapped functions pure (no captured
    Python constants), leave unused `(row_idx, nnz)` parameters unread, and mask
    CSR outputs against valid input IDs before reducing (alignment gaps hold
    `pad_value`). Pass `output_format="ell"` (`[rows, K]`) or `"csr"` (`[N]`)
    to select the output layout.

## Architecture Rules for `nn/` and `optimizer/`

*   `core.py` orchestrates; strategies implement. `nn.lookup` and
    `nn.apply_and_update` resolve per-table configuration (strategy, optimizer,
    combiner, sharding) as PyTrees and invoke strategy stages inside
    `jax.named_scope("spax:<n>_<stage>")` from one canonical closure per
    pipeline (`_run_forward_stages`, `_run_backward_stages`).
*   `LookupStrategy` abstract methods declare pure signatures; shared behavior
    lives in concrete strategies. Add new lookup algorithms by subclassing
    `DenseLookupStrategy`, `DedupedCsrLookupStrategy`, `ServingLookupStrategy`,
    or `LookupStrategy`. Do not add mode flags to unrelated strategies or
    ad-hoc entry points that bypass the 5-stage pipeline.
*   Backward stages are explicit strategy methods called by `apply_and_update`
    (`partition_and_sort_ids` -> `scatter_ids` -> `local_gradient_reduction` ->
    `exchange_gradient_vectors` -> `fused_scatter_and_optimizer_update`),
    reusing forward `residuals` when provided rather than relying on DCE.
*   Cross-stage state lives in the pytree dataclasses in `nn/strategy/base.py`:
    `PreparedInputs`, `StrategyContext`, and `RaggedA2ARoutingInfo`. Register
    new pytree dataclasses with `@jax.tree_util.register_dataclass` and
    `@dataclasses.dataclass(eq=False)`, mark compile-time constants with
    `jax.tree.static()`, and unwrap optional fields via
    `strategy.require(obj, "field")`.
*   Fusion granularity is fixed on the strategy (`wrap_forward` /
    `wrap_backward`), not a per-call knob.
*   Multi-table code relies on leaf-is-a-prefix `jax.tree.map` semantics (an
    unregistered frozen dataclass is a pytree leaf). Use `jax.shard_map` (not
    deprecated `jax.experimental.shard_map`); replica-axis `psum`s apply only to
    axes bound in `jax.sharding.get_abstract_mesh().manual_axes`.
*   `FusedOptimizer` is the only optimizer interface `core.py` accepts. Updates
    run in-place on SparseCore without materializing a dense `[vocab, dim]`
    gradient: `apply_sparse_update(param, state, scatter_indices, grad_vectors,
    *, pad_value=None)` is the default path, `apply_row_update` is per-row, and
    `apply_update` is the dense fallback. Argument order is always `(param,
    state, grad...) -> (new_param, new_state)`. `prepare_step` and `post_step`
    are the only TensorCore hooks. Keep one optimizer per file under
    `optimizer/` (no re-exports from `nn/`).

## Public API Shape and Naming

*   Pass configuration as typed instances (`strategy=DenseLookupStrategy()`,
    `optimizer=optimizer.SGD(...)`), not strings. Modes are `enum.StrEnum`s
    (`Combiner`, `ShardingMode`, `PadMode`, `OobPolicy`); accept `Enum | str`
    and normalize once at the public boundary.
*   Deduce what can be deduced (`vocab_size = table.shape[0]`, `embedding_dim =
    table.shape[1]`); keep batch sizes static and hardware capacity limits
    explicit and separate (`max_ids_per_device` and
    `max_unique_ids_per_device`), documented in `Args:`.
*   Strategy constructors hold only static configuration (no per-call arrays).
    Place keyword-only options after positional data arguments, and return
    cross-call state (such as `residuals`) explicitly rather than adding
    `return_*` flags.
*   Tables are 2-D `[vocab, dim]` arrays; ID inputs stay 1-D (except 2-D
    `[batch, valency]` dense inputs). Keep enumerated parameters closed
    (`Literal["csr", "ell"]`) and defaults hardware-native (`pad_value =
    INT32_MAX`).
*   Primitive modules (`primitives/<op>.py`) define `<op>` and `<op>_p =
    jex.core.Primitive("<op>")` (JAX `lax` style), with private helpers
    `_<op>_abstract_eval`, `_<op>_lowering`, `_<op>_jvp`, and
    `_<op>_transpose_rule`. Use the `sc_` prefix for SparseCore-specific ops
    (`sc_gather`, `sc_scatter`, `sc_sparse_gather`, `sc_all_to_all`,
    `sc_coo_to_csr`, `sc_sort_lexicographic`, `sc_bincount`) and keep
    established HLO custom-call names (`sparse_map_row`, `sparse_iota`,
    `dynamic_slice_csr`).
*   Strategies are named `<InputFormat>LookupStrategy` (`Dense`, `Ragged`,
    `DedupedCsr`, `Serving`, `PallasServing`). Preserve established stage method
    names and `spax:<n>_<stage>` / `spax:bwd_<n>_<stage>` `named_scope`
    prefixes.
*   Capacity parameters use `*_per_device`; boolean flags describe behavior
    (`is_univalent`). Avoid version suffixes in file or symbol names. Tests live
    under `<package>/tests/*_test.py` (typically one test file per module, with
    separate `*_tpu_test.py` files where CPU and TPU suites are split).

## Code Style and Minimal Changes

*   Default to direct use of JAX and existing primitives with the smallest diff
    that solves the problem. Every new class, wrapper, flag, or helper should be
    justified by a concrete need in the same change. Avoid `**kwargs` or `Any`
    on public inputs, `hasattr`/`getattr` probing of JAX internals,
    backward-compatibility aliases, or unrelated collateral edits.
*   Follow Google Python style (2-space indents, 80-column lines) and keep
    `ruff` and `pyrefly` clean with zero findings against `pyproject.toml`. Mark
    overridden methods with `@typing.override`; use targeted
    `# pyrefly: ignore[<code>]` only where runtime types are valid (e.g., MLIR
    builder arguments).
*   Name hardware constants (`PAD_WIDTH`, `SPARSE_GATHER_PAD_WIDTH`,
    `_INT32_MAX`) instead of using magic numbers, and avoid unbounded loops or
    Python loops over batch elements or shards inside jitted code (vectorize
    with `sc_scatter`, `cumsum`, and `iota`).
*   Comment non-obvious invariants and contracts rather than restating code.
    Remove debug `print` statements and temporary HLO-dump scaffolding before
    review (examples use `absl.logging`).

## Testing and Verification

*   CPU unit tests cover Python resolution logic, local numerics, and HLO
    placement. Multi-device CPU tests call
    `jax.config.update("jax_num_cpu_devices", 4)` in `setUpModule()` and build
    an Auto-axis mesh `jax.sharding.Mesh(np.asarray(jax.devices()).reshape(2,
    2), ("replicate", "shard"))`; because XLA:CPU cannot run
    `ragged_all_to_all`, sharded dense paths are trace-tested (`jax.eval_shape`,
    `jax.jit(f).lower(...)`).
*   TPU tests cover every primitive (`primitives/tests/<op>_test.py`), kernel
    (`kernels/tests/`), strategy (`nn/tests/`), and example (`examples/`). New
    strategies need CPU tests, TPU tests, and an HLO placement assertion.
*   Prove SparseCore placement by asserting on
    `jax.jit(f).lower(...).as_text("hlo")` that ops sit inside a computation
    annotated with `compute_type="tpu_embedding"` (see `nn/tests/core_test.py`),
    and on hardware via XProf or `--xla_dump_to` HLO dumps showing a single
    SparseCore computation without TensorCore compute fusions.
*   Verify numerics against an independent reference (NumPy, `jax.grad`, or
    `jax_tpu_embedding.sparsecore`) for both forward and backward passes;
    lowering-only checks are not full verification.
*   Support performance claims with before/after measurements (e.g., XProf
    traces or `benchmarks/serving_bench`).
*   Keep changes small and single-purpose, and follow `Concise Change
    Descriptions` in the repository-root `AGENTS.md`.
