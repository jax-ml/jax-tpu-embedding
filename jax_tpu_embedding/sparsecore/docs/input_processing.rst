.. currentmodule:: jax_tpu_embedding.sparsecore.lib.nn.embedding

Input Processing
================

The SparseCore accepts sparse inputs (ragged/list of list) packed into a
`COO <https://openxla.org/xla/sparsecore#3_conversion_to_coo_tensors>`__ format
(see below). To convert sparse inputs into this format we provide the
:func:`preprocess_sparse_dense_matmul_input` API.
This function also returns the input statistics (:class:`SparseDenseMatmulInputStats`)
to tune :doc:`FDO <advanced/fdo>`.

This preprocessed input can be directly fed to the :func:`tpu_sparse_dense_matmul`
and :func:`tpu_sparse_dense_matmul_grad` functions.

.. warning::

    JIT-ing this function with :func:`jax.jit` does not work.

.. note::

    The resultant preprocess input arrays are instances of :func:`numpy.ndarray`.

.. note::

    Dense 2D NumPy feature and weight arrays passed to
    :func:`preprocess_sparse_dense_matmul_input` must have contiguous rows
    (for example, C-contiguous arrays or row-strided / column-prefix slices);
    non-contiguous rows raise ``ValueError`` (convert with
    :func:`numpy.ascontiguousarray` if needed).

If you have an input that looks similar to
`tf.SparseTensor <http://www.tensorflow.org/api_docs/python/tf/sparse/SparseTensor>`__
you can use :func:`preprocess_sparse_dense_matmul_input_from_sparse_tensor`.

Internals
---------

Preprocessed Input format
^^^^^^^^^^^^^^^^^^^^^^^^^

The default per-SparseCore CSR format is used by the **SparseCore V1 API**
(:func:`tpu_sparse_dense_matmul` and :func:`tpu_sparse_dense_matmul_grad`).
Each SparseCore has its own preprocessed input buffer, all of which are
concatenated for a given device. Each SparseCore has a list of embedding IDs
that require lookup on another SparseCore based on the sharding of embedding
table. This requires a partitioning of these IDs into partitions for each
SparseCore being queried. The buffer for each SparseCore looks something like
this:

.. figure:: _images/CSR_Wrapped_COO.png

    CSR Wrapped COO Buffer per SparseCore

* The row pointers point to the end of the partition for each partition
  (rounded to a multiple of 8).
* The (local) embedding ID are with respect to the queried SparseCore.
* The gains are the weights for the combiner.
* The sample IDs are used to unflatten the list of samples and reconstruct the
  activations and gradients.

Some of the partitions may be empty leading to the wasted buffer space at the
end.

To optimize for memory, it is thus important to utilize the
``suggested_coo_buffer_size_per_device`` FDO parameter.

.. _megacore-chip-level-csr-format:

Megacore (Chip-Level) CSR Format
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The Megacore (chip-level) CSR format is used by **SPAX (SparseCore API V2)**
with :class:`~jax_tpu_embedding.spax.nn.strategy.DedupedCsrLookupStrategy`.
SparseCore V1 ops (:func:`tpu_sparse_dense_matmul` and
:func:`tpu_sparse_dense_matmul_grad`) require the default per-SparseCore CSR
format above and do not accept Megacore CSR. Other SPAX strategies (such as
:class:`~jax_tpu_embedding.spax.nn.strategy.DenseLookupStrategy` and
:class:`~jax_tpu_embedding.spax.nn.strategy.RaggedLookupStrategy`) take dense
or ragged IDs directly without host CSR preprocessing.

Megacore CSR generation is currently configured via
``enable_megacore_csr=True`` on the C++ ``FeatureMetadataInStack`` struct
(with a Python reference in
``jax_tpu_embedding.sparsecore.lib.core.input_preprocessing_megacore``) and is
not yet exposed in the Python :func:`preprocess_sparse_dense_matmul_input` API.
When enabled, host preprocessing merges all local SparseCores on a device into
a single chip-level CSR buffer instead of one buffer per SparseCore:

* ``row_pointers`` has one entry per destination device
  (``global_device_count``, padded to ``hbm_word_size_in_4b``). Row ``i``
  covers ``[round_up(row_pointers[i - 1], hbm_word_size_in_4b),
  row_pointers[i])``.
* Embedding IDs are linearized across destination SparseCores as
  ``dest_sc * rows_per_sc + emb_id`` (requiring ``max_col_id`` when
  ``num_sc_per_device > 1``), and sample IDs index the full device batch.
* Inter-row alignment gaps and trailing buffer capacity past the last aligned
  row are padded with ``(INT32_MAX, INT32_MAX, 0.0)`` so device consumers can
  scan or sort the whole COO buffer safely.
* Only single-minibatch modes (``DISABLED`` and ``DEVICE``) are supported;
  ``HOST`` minibatching is rejected.

Algorithm
^^^^^^^^^

The preprocessing algorithm groups the input embedding IDs by the target
SparseCore (based on table sharding) and prepares them for hardware access.
Here is a simplified pseudocode illustrating the core steps:

.. code-block:: python

    def preprocess_for_sparse_core(features, weights, num_sparse_cores, num_sc_per_device):
      # partitions: (local_sc, global_sc) -> dict of {(local_embedding_id, local_row_id): accumulated_weight}
      partitions = collections.defaultdict(lambda: collections.defaultdict(float))

      samples_per_sc = len(features) // num_sc_per_device

      # 1. Partition & De-duplicate
      for sample_id, (sample_features, sample_weights) in enumerate(
          zip(features, weights)
      ):
        # Data parallelism: assign samples to local SparseCores
        local_sc_id = sample_id // samples_per_sc
        local_row_id = sample_id % samples_per_sc

        for embedding_id, weight in zip(sample_features, sample_weights):
          # Model parallelism (sharding): find which SC holds this embedding ID
          global_sc_id = embedding_id % num_sparse_cores
          local_embedding_id = embedding_id // num_sparse_cores

          key = (local_sc_id, global_sc_id)

          # Accumulate weights (gains) for duplicate lookups in the same sample
          partitions[key][(local_embedding_id, local_row_id)] += weight

      # 2. Sort: Each partition must be sorted by embedding ID and sample ID
      sorted_partitions = {
          key: sorted(data.items()) for key, data in partitions.items()
      }

      # 3. Pack: Flatten and align partitions into CSR-wrapped COO buffers
      return pack_to_csr_buffers(sorted_partitions)
