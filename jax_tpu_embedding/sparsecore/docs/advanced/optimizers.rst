.. currentmodule:: jax_tpu_embedding.sparsecore.lib.nn.embedding_spec

Optimizers
==========

JAX SparseCore supports several optimizers for training embedding tables. These optimizers
are specified in the :class:`TableSpec` for each table.

Introduction
------------

Optimizers are algorithms or methods used to change the attributes of the neural network
such as weights and learning rate in order to reduce the losses. JAX SparseCore supports
several common optimizers used for training large-scale recommendation models. You can specify
the optimizer for each embedding table via the ``optimizer`` field in the :class:`TableSpec`.

Choosing an Optimizer: ``OptimizerSpec`` vs. ``optax``
------------------------------------------------------

When training a model with JAX SparseCore, you will encounter two approaches to optimization:
the ``...OptimizerSpec`` classes provided by this library, and standard ``optax`` optimizers.

For training SparseCore embedding tables, we strongly encourage you to use the
``...OptimizerSpec`` classes detailed in this document (e.g., :class:`SGDOptimizerSpec`,
:class:`AdamOptimizerSpec`). These specs configure highly efficient optimizers where the
update logic is fused directly into the backward pass on the SparseCore hardware. This avoids
costly round-trips of gradients to the host and provides the best performance.

While ``optax`` is a powerful and flexible library for JAX, its role in a SparseCore model is
for any other non-embedding parameters your model might have. JAX SparseCore provides a helper
function, ``create_optimizer_for_sc_model``, which applies a given ``optax`` optimizer to your
model's other parameters, while ensuring the specialized ``...OptimizerSpec`` logic is used for
the embedding tables.

Custom Optimizers
-----------------

For update rules not covered by the built-in specs, use
:class:`CustomOptimizerSpec` to supply a Python function
(``custom_computation_fn``) or a ``stablehlo`` module that executes the
fused per-row update on SparseCore. Configure slot state with
``slot_variable_initializers_tuple`` and optional ``slot_shapes``
(``SlotShape``), and pass extra scalar parameters after the learning rate
via ``hyperparameters``.

Slot Variables
--------------

Each optimizer stores its per-table state in a ``NamedTuple`` of slot
arrays alongside the embedding table inside ``EmbeddingVariables``.

.. autosummary::
    SGDSlotVariables
    AdagradSlotVariables
    AdagradMomentumSlotVariables
    AdamSlotVariables
    F2ASlotVariables
    FTRLSlotVariables
    LaPropSlotVariables

.. autoclass:: SGDSlotVariables
   :members:

.. autoclass:: AdagradSlotVariables
   :members:

.. autoclass:: AdagradMomentumSlotVariables
   :members:

.. autoclass:: AdamSlotVariables
   :members:

.. autoclass:: F2ASlotVariables
   :members:

.. autoclass:: FTRLSlotVariables
   :members:

.. autoclass:: LaPropSlotVariables
   :members:

Weight Clamping (``embedding_var_limits``)
------------------------------------------

To clamp embedding weights after the optimizer update, pass
``embedding_var_limits`` to ``tpu_sparse_dense_matmul_grad`` as a mapping
from stacked table name to ``(min_value, max_value)`` tuples (use ``None``
for an unbounded side). When ``embedding_var_limits`` is provided with
built-in optimizers, include an entry for every stacked table (such as
``(None, None)`` for unconstrained tables).

API
---

.. autosummary::
    OptimizerSpec
    AdagradMomentumOptimizerSpec
    AdagradOptimizerSpec
    AdamOptimizerSpec
    CustomOptimizerSpec
    F2AOptimizerSpec
    FTRLOptimizerSpec
    LaPropOptimizerSpec
    SGDOptimizerSpec

.. autoclass:: OptimizerSpec
   :members:

.. autoclass:: AdagradMomentumOptimizerSpec
   :members:

.. autoclass:: AdagradOptimizerSpec
   :members:

.. autoclass:: AdamOptimizerSpec
   :members:

.. autoclass:: CustomOptimizerSpec
   :members:

.. autoclass:: F2AOptimizerSpec
   :members:

.. autoclass:: FTRLOptimizerSpec
   :members:

.. autoclass:: LaPropOptimizerSpec
   :members:

.. autoclass:: SGDOptimizerSpec
   :members:
