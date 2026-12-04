.. currentmodule:: jax_tpu_embedding.spax.nn.strategy

Lookup Strategies
=================

``jax_tpu_embedding.spax.nn.strategy`` defines the pluggable 5-stage
:class:`LookupStrategy` interface and five built-in strategies for training and serving
on SparseCore.

Built-In Strategies
-------------------

.. list-table::
   :header-rows: 1
   :widths: 22 28 20 30

   * - Strategy
     - Input Format (``indices``)
     - Modes & Backward
     - Use Case
   * - :class:`DenseLookupStrategy`
     - ``jax.Array`` of shape ``[batch_size, valency]`` or ``[batch_size]``
     - Local & SPMD; training + single-device ``jax.grad``
     - Default strategy (``strategy=None``) for fixed-valency dense ID tensors.
   * - :class:`RaggedLookupStrategy`
     - ``(values, row_splits)``
     - Local & SPMD; training + single-device ``jax.grad``
     - Variable-length multivalent features with ragged ``row_splits``.
   * - :class:`DedupedCsrLookupStrategy`
     - ``(row_ptrs, indices, segment_ids, gains)`` in
       :ref:`Megacore CSR format <megacore-chip-level-csr-format>`
     - Local & SPMD (``num_shards >= 1``); training
     - Chip-level host CSR bucketing with SparseCore ``sparse_map_row``
       deduplication (``Combiner.SUM`` only; fold ``MEAN``/``SQRTN`` into
       ``gains``). Does not accept V1 per-SparseCore CSR buffers from
       :func:`~jax_tpu_embedding.sparsecore.lib.nn.embedding.preprocess_sparse_dense_matmul_input`.
   * - :class:`ServingLookupStrategy`
     - ``gather_ids`` or ``(gather_ids[, scatter_ids][, gains][, row_lengths][, row_splits])``
     - Local / replicated; forward-only
     - Low-latency serving with configurable :class:`PadMode` and :class:`OobPolicy`.
   * - :class:`PallasServingLookupStrategy`
     - ``gather_ids`` or ``(gather_ids, None[, gains][, row_lengths][, row_splits])``
     - Local / replicated; forward-only
     - Fused SparseCore Pallas CSR/univalent serving lookup without intermediate HBM
       round-trips; mixable per table with :class:`ServingLookupStrategy`.

.. important::

   When compiling sharded lookups and updates (:class:`DenseLookupStrategy`,
   :class:`RaggedLookupStrategy`, or :class:`DedupedCsrLookupStrategy`), enable
   SparseCore collectives in ``jax.jit``:

   .. code-block:: python

      compiler_options = {
          "xla_tpu_sc_enable_collectives_in_tpu_embedding": True,
          "xla_tpu_debug_disable_sparse_core_all_to_all_spmem_bounce_buffer": True,
      }
      step_fn = jax.jit(train_step, compiler_options=compiler_options)

Examples
--------

**Multi-Table Training:** Pass matching PyTrees of tables, inputs, strategies, and
optimizers to fuse multiple tables into a single SparseCore call.

.. code-block:: python

   from jax_tpu_embedding.spax import nn
   from jax_tpu_embedding.spax import optimizer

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

   activations, residuals = nn.lookup(tables, indices, strategy=strategies)
   new_tables, new_opt_states = nn.apply_and_update(
       tables,
       opt_states,
       grad_output=grads,
       optimizer=optimizers,
       strategy=strategies,
       residuals=residuals,
   )

**Forward-Only Serving:** Use :func:`~jax_tpu_embedding.spax.nn.lookup_serving` with
either :class:`ServingLookupStrategy` (default) or :class:`PallasServingLookupStrategy`.

.. code-block:: python

   activations = nn.lookup_serving(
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

Custom Strategies
-----------------

You can customize input preparation, routing, pooling, or backward updates by
subclassing either :class:`DenseLookupStrategy` (to override only the stages you need)
or :class:`LookupStrategy` (to implement all 5 forward and 3 backward stages from
scratch).

Stages communicate through three JAX PyTree containers:

* :class:`PreparedInputs`: Normalized inputs and pre-allocated output buffers created
  on the TensorCore.
* :class:`StrategyContext`: SparseCore intermediates passed from Stage 1 to Stage 5.
  Register custom subclasses that add fields with
  ``@jax.tree_util.register_dataclass``.
* :class:`RaggedA2ARoutingInfo`: Cached all-to-all routing metadata reused across
  forward and backward stages.

API
---

Built-In API
^^^^^^^^^^^^

.. autosummary::
   :nosignatures:

   DenseLookupStrategy
   RaggedLookupStrategy
   DedupedCsrLookupStrategy
   ServingLookupStrategy
   PallasServingLookupStrategy
   OobPolicy
   PadMode

.. autoclass:: DenseLookupStrategy

.. autoclass:: RaggedLookupStrategy

.. autoclass:: DedupedCsrLookupStrategy

.. autoclass:: ServingLookupStrategy

.. autoclass:: PallasServingLookupStrategy

.. autoclass:: OobPolicy
   :members:
   :undoc-members:

.. autoclass:: PadMode
   :members:
   :undoc-members:

Custom Strategy API
^^^^^^^^^^^^^^^^^^^

.. autosummary::
   :nosignatures:

   LookupStrategy
   PreparedInputs
   StrategyContext
   RaggedA2ARoutingInfo

.. autoclass:: LookupStrategy
   :members:

.. autoclass:: PreparedInputs

.. autoclass:: StrategyContext

.. autoclass:: RaggedA2ARoutingInfo
