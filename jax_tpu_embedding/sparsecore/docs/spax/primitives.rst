Primitives and Kernels (Experimental)
=====================================

.. note::

   ``jax_tpu_embedding.spax.primitives`` and ``jax_tpu_embedding.spax.kernels`` are
   low-level experimental APIs. Most users should prefer the higher-level
   ``jax_tpu_embedding.spax.nn`` engine and :doc:`strategies`.

SparseCore Primitives
---------------------

.. currentmodule:: jax_tpu_embedding.spax.primitives

``jax_tpu_embedding.spax.primitives`` exposes standalone JAX primitives with abstract
evaluation and StableHLO/MLIR lowering (plus JVP/transpose rules for :func:`sc_gather`
and :func:`sc_scatter`) for building custom SparseCore computations inside
``compute_type="tpu_embedding"`` regions:

.. code-block:: python

   import jax
   from jax.experimental import xla_metadata
   from jax_tpu_embedding.spax import primitives

   @jax.jit
   @xla_metadata.xla_metadata_call(
       compute_type="tpu_embedding", inlineable="false"
   )
   def custom_gather(table, indices):
     return primitives.sc_gather(table, indices)

The module groups operations into three categories:

* **Gather, scatter, and counting:** :func:`sc_gather`, :func:`sc_sparse_gather`,
  :func:`sc_scatter`, :func:`sc_bincount`, and :data:`SPARSE_GATHER_PAD_WIDTH`.
* **Cross-device collectives:** :func:`sc_all_to_all`.
* **CSR construction, sorting, and row mapping:** :func:`sc_coo_to_csr`,
  :func:`sc_sort_lexicographic`, :func:`sparse_map_row`, :func:`sparse_iota`, and
  :func:`dynamic_slice_csr`.

.. autosummary::
   :nosignatures:

   sc_gather
   sc_sparse_gather
   sc_scatter
   sc_bincount
   sc_all_to_all
   sc_coo_to_csr
   sc_sort_lexicographic
   sparse_map_row
   sparse_iota
   dynamic_slice_csr

.. autofunction:: sc_gather

.. autofunction:: sc_sparse_gather

.. autofunction:: sc_scatter

.. autofunction:: sc_bincount

.. autofunction:: sc_all_to_all

.. autofunction:: sc_coo_to_csr

.. autofunction:: sc_sort_lexicographic

.. autofunction:: sparse_map_row

.. autofunction:: sparse_iota

.. autofunction:: dynamic_slice_csr

.. py:data:: SPARSE_GATHER_PAD_WIDTH
   :value: 8

   Row alignment width (in elements) required by :func:`sc_sparse_gather` and
   :func:`sparse_map_row` CSR buffers.

Fused Pallas Kernels
--------------------

``jax_tpu_embedding.spax.kernels`` provides fused Pallas SparseCore kernels, including
:func:`~jax_tpu_embedding.spax.kernels.sc_pallas_lookup`, which backs
:class:`~jax_tpu_embedding.spax.nn.strategy.PallasServingLookupStrategy`.

.. currentmodule:: jax_tpu_embedding.spax.kernels

.. autosummary::
   :nosignatures:

   sc_pallas_lookup

.. autofunction:: sc_pallas_lookup
