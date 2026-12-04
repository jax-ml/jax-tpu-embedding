.. currentmodule:: jax_tpu_embedding.spax.optimizer

Fused Optimizers
================

``jax_tpu_embedding.spax.optimizer`` defines the :class:`FusedOptimizer` protocol and
built-in SparseCore optimizers (:class:`SGD`, :class:`AdaGrad`, :class:`Adam`, and
:class:`FTRL`).

Fused SparseCore Updates vs. ``optax``
--------------------------------------

In SPAX, embedding gradient coalescing and parameter/state updates are fused during
the backward update stage of :func:`~jax_tpu_embedding.spax.nn.apply_and_update` via
:meth:`FusedOptimizer.apply_sparse_update`. Instead of materializing a dense
``[vocab_size, embedding_dim]`` gradient tensor in HBM, each optimizer updates only the
active rows in-place on SparseCore. Custom optimizers can be integrated by implementing
the :class:`FusedOptimizer` protocol.

For non-embedding dense model parameters (such as MLP or attention layers), continue
using ``optax`` on TensorCore alongside a SPAX :class:`FusedOptimizer` for embedding
tables:

.. code-block:: python

   import jax
   from jax_tpu_embedding.spax import nn
   from jax_tpu_embedding.spax import optimizer
   import optax

   emb_opt = optimizer.Adam(learning_rate=1e-3, b1=0.9, b2=0.999)
   emb_opt_state = emb_opt.init(table)

   dense_opt = optax.adam(learning_rate=1e-3)
   dense_opt_state = dense_opt.init(dense_params)

   # 1. SparseCore embedding lookup.
   activations, residuals = nn.lookup(table, indices)

   # 2. TensorCore forward/backward w.r.t. dense_params and activations.
   (loss, (dense_grads, act_grads)) = jax.value_and_grad(
       loss_fn, argnums=(0, 1)
   )(dense_params, activations)
   dense_updates, dense_opt_state = dense_opt.update(
       dense_grads, dense_opt_state, dense_params
   )
   dense_params = optax.apply_updates(dense_params, dense_updates)

   # 3. Fused SparseCore backward + in-place embedding update.
   table, emb_opt_state = nn.apply_and_update(
       table,
       emb_opt_state,
       grad_output=act_grads,
       optimizer=emb_opt,
       residuals=residuals,
   )

API
---

.. autosummary::
   :nosignatures:

   FusedOptimizer
   SGD
   AdaGrad
   Adam
   FTRL

.. autoclass:: FusedOptimizer()
   :members:

.. autoclass:: SGD

.. autoclass:: AdaGrad

.. autoclass:: Adam

.. autoclass:: FTRL
