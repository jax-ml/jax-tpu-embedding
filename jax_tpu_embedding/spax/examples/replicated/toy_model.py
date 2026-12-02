# Copyright 2024 The JAX SC Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Toy replicated embedding model for SPAX."""

from absl import app
from absl import logging
import jax
from jax.experimental import layout
import jax.numpy as jnp
from jax.sharding import Mesh
from jax.sharding import PartitionSpec
from jax_tpu_embedding.spax import nn
from jax_tpu_embedding.spax import optimizer


def main(argv):
  del argv

  # Hyperparameters
  vocab_size = 100
  embedding_dim = 8
  batch_size = 16
  num_ids = 128
  learning_rate = 0.5
  num_steps = 10

  # Initialize Variables
  key = jax.random.PRNGKey(0)
  k1, k2 = jax.random.split(key)

  embedding_table = jax.random.normal(k1, (vocab_size, embedding_dim))

  # SparseCore setup
  mesh = Mesh(jax.devices(), axis_names=("i",))
  sc_layout = layout.Layout(major_to_minor=(0, 1), tiling=((8,),))
  sharding = layout.Format(
      sc_layout,
      jax.sharding.NamedSharding(mesh, PartitionSpec()),
  )

  # Place table with SparseCore layout
  embedding_table = jax.device_put(embedding_table, sharding)

  # Toy target for loss
  target = jnp.ones((batch_size, embedding_dim))

  opt = optimizer.SGD(learning_rate)
  opt_state = opt.init(embedding_table)

  @jax.jit
  def compute_loss(acts):
    return jnp.mean(jnp.square(acts - target))

  grad_loss_wrt_activations = jax.grad(compute_loss)

  @jax.jit
  def train_step(table, opt_state, current_key):
    new_k2, subkey = jax.random.split(current_key)
    indices = jax.random.randint(
        subkey, (batch_size, num_ids // batch_size), 0, vocab_size
    )

    # --- Forward Pass ---
    activations, residuals = nn.lookup(table, indices, combiner="sum")

    # --- Backward Pass ---
    loss = compute_loss(activations)
    grad_acts = grad_loss_wrt_activations(activations)

    new_table, new_opt_state = nn.apply_and_update(
        table,
        opt_state,
        grad_output=grad_acts,
        optimizer=opt,
        combiner="sum",
        residuals=residuals,
    )

    return new_table, new_opt_state, loss, new_k2

  logging.info("Starting %d training steps...", num_steps)
  for step in range(num_steps):
    embedding_table, opt_state, loss_val, k2 = train_step(
        embedding_table, opt_state, k2
    )
    logging.info("Step %d: Loss = %.6f", step, float(loss_val))


if __name__ == "__main__":
  app.run(main)
