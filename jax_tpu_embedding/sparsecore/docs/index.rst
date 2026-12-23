JAX TPU Embedding documentation
===============================

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Essentials

   overview
   embedding
   input_processing
   parameters

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Advanced Topics

   advanced/checkpointing
   advanced/fdo
   advanced/optimizers
   advanced/stacking
   advanced/minibatching
   advanced/embedding_pipelining

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Tutorials

   tutorials/shakespeare_flax
   tutorials/shakespeare_primitives

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: SPAX (SparseCore API V2)

   spax/overview
   spax/strategies
   spax/optimizers
   spax/primitives

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Contributor Guide

   developer

JAX SparseCore provides support for leveraging the SparseCore accelerators present in
TPU generations starting with TPU v5p. SparseCores are specialized processors designed
to accelerate workloads with sparse data access patterns, particularly large-scale
embedding lookups common in deep learning recommendation models and other areas.

In addition to the SparseCore V1 API (``jax_tpu_embedding.sparsecore``), this package
includes **SPAX (SparseCore API V2)** (``jax_tpu_embedding.spax``), a composable,
pure-Python JAX library for SparseCore primitives, pluggable 5-stage embedding lookup
strategies, and fused in-place SparseCore optimizers. See :doc:`spax/overview` to get
started.

.. _installation:

Installation
------------

Stable Release
^^^^^^^^^^^^^^

You can install JAX TPU Embedding from PyPI:

.. code-block:: sh

   pip install jax-tpu-embedding

Nightly Builds
^^^^^^^^^^^^^^

To install the latest nightly builds from the public JAX TPU Embedding registry:

.. code-block:: sh

   pip install --pre \
     --extra-index-url https://us-python.pkg.dev/ml-oss-artifacts-published/jax-tpu-embedding-public-nightly-artifacts-registry/simple/ \
     jax-tpu-embedding

To install SPAX (``jax_tpu_embedding.spax``, available starting in
``0.3.0.dev20261203``, requires Python >= 3.12 on Linux x86_64) with TPU support:

.. code-block:: sh

   pip install -U \
     --extra-index-url https://us-python.pkg.dev/ml-oss-artifacts-published/jax-tpu-embedding-public-nightly-artifacts-registry/simple/ \
     "jax[tpu]>=0.12.0" "jax-tpu-embedding[spax]>=0.3.0.dev20261203"

To install a specific nightly dev release version, pin the exact version specifier:

.. code-block:: sh

   pip install \
     --extra-index-url https://us-python.pkg.dev/ml-oss-artifacts-published/jax-tpu-embedding-public-nightly-artifacts-registry/simple/ \
     jax-tpu-embedding==0.2.0.devYYYYMMDD

.. _free-threaded-python:

Free-threaded Python (experimental)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Support for free-threaded Python 3.14 (``cp314t`` Linux ``x86_64`` wheels) is
currently **experimental** (available starting in nightly build
``0.3.0.dev20261223``). Expect rough edges as the ecosystem matures. On a default
install, ``flax`` currently pulls ``orbax-checkpoint >= 0.12.9``, whose transitive
``google-crc32c`` and ``grpcio`` dependencies do not publish ``cp314t`` wheels yet
and trigger source builds. Until they do, constrain ``orbax-checkpoint`` so all
dependencies install from wheels without blocking unrelated source-only packages:

.. code-block:: sh

   # From PyPI (once a release including cp314t wheels is published)
   pip install jax-tpu-embedding 'orbax-checkpoint<0.12.9'

   # From the nightly registry
   pip install --pre \
     --extra-index-url https://us-python.pkg.dev/ml-oss-artifacts-published/jax-tpu-embedding-public-nightly-artifacts-registry/simple/ \
     jax-tpu-embedding 'orbax-checkpoint<0.12.9'

Building from Source
^^^^^^^^^^^^^^^^^^^^

For building from source and developer instructions, see the :doc:`developer` guide.
