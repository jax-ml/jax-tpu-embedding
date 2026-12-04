SPAX Overview
=============

In this section, we provide a high-level overview of SPAX
(``jax_tpu_embedding.spax``), a pure-Python JAX library for SparseCore embedding
lookups, fused optimizers, and low-level SparseCore primitives. For installation
instructions, see the :ref:`Installation <installation>` section on the home page.

Unlike the SparseCore V1 API (``jax_tpu_embedding.sparsecore``), which lowers
embedding lookups and updates through monolithic ``tpu_sparse_dense_matmul`` and
``tpu_sparse_dense_matmul_grad`` ops in XLA, SPAX expresses the 5-stage SparseCore
forward and backward pipeline directly in JAX inside a single SparseCore execution
region.

5-Stage SparseCore Pipeline
---------------------------

Each call to :func:`~jax_tpu_embedding.spax.nn.lookup` or
:func:`~jax_tpu_embedding.spax.nn.apply_and_update` prepares inputs and buffers on the
TensorCore, runs the fused lookup or update pipeline on the SparseCore, and runs any
optional post-processing hooks back on the TensorCore.

Inside the SparseCore region, the forward pass runs five stages:

1. ``partition_and_sort_ids``: Maps global IDs to shard-local offsets and computes
   all-to-all send counts.
2. ``scatter_ids``: Exchanges IDs with shard owners via SparseCore ragged all-to-all.
3. ``gather_vectors``: Gathers embedding rows from the local table shard.
4. ``exchange_vectors``: Routes gathered vectors back to the originating devices.
5. ``reduce_vectors``: Pools vectors using the chosen :class:`~jax_tpu_embedding.spax.nn.Combiner`
   (``SUM``, ``MEAN``, or ``SQRTN``).

The backward pass runs the reverse stages: ``local_gradient_reduction``,
``exchange_gradient_vectors``, and ``fused_scatter_and_optimizer_update``. Embedding
tables and optimizer state are updated in-place on the SparseCore without materializing
a dense ``[vocab_size, embedding_dim]`` gradient tensor in HBM.

Quickstart
----------

You can run a forward lookup and fused in-place update using
``jax_tpu_embedding.spax.nn`` and ``jax_tpu_embedding.spax.optimizer``:

.. code-block:: python

   from jax_tpu_embedding.spax import nn
   from jax_tpu_embedding.spax import optimizer
   import jax.numpy as jnp

   table = jnp.zeros((1024, 128), dtype=jnp.float32)
   indices = jnp.array([[0, 2], [1, 3]], dtype=jnp.int32)
   opt = optimizer.SGD(learning_rate=0.01)
   opt_state = opt.init(table)

   # Forward lookup (defaults to DenseLookupStrategy).
   activations, residuals = nn.lookup(table, indices, combiner=nn.Combiner.SUM)

   # Fused backward pass and in-place optimizer update on SparseCore.
   new_table, new_opt_state = nn.apply_and_update(
       table,
       opt_state,
       grad_output=jnp.ones_like(activations),
       optimizer=opt,
       combiner=nn.Combiner.SUM,
       residuals=residuals,
   )

You can also pass matching PyTrees (such as ``dict[str, ...]``) of tables, inputs,
strategies, and optimizers to fuse multiple tables into a single SparseCore call. For
single-device prototyping with ``DenseLookupStrategy`` or ``RaggedLookupStrategy``,
standard ``jax.grad`` on ``nn.lookup`` is also supported.

API
---

.. currentmodule:: jax_tpu_embedding.spax.nn

.. autosummary::
   :nosignatures:

   lookup
   apply_and_update
   lookup_serving
   Combiner
   ShardingMode

.. autofunction:: lookup

.. autofunction:: apply_and_update

.. autofunction:: lookup_serving

.. autoclass:: Combiner
   :members:
   :undoc-members:

.. autoclass:: ShardingMode
   :members:
   :undoc-members:

Next Steps
----------

* :doc:`strategies`: Compare built-in lookup strategies (dense, ragged, deduplicated
  CSR, serving, and Pallas serving) or implement a custom ``LookupStrategy``.
* :doc:`optimizers`: Configure fused SparseCore optimizers (``SGD``, ``AdaGrad``,
  ``Adam``, ``FTRL``) or implement the ``FusedOptimizer`` protocol.
* :doc:`primitives`: Explore experimental low-level SparseCore primitives and fused
  Pallas kernels (``sc_pallas_lookup``).
