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
"""Toy replicated manual-gradient embedding model for SPAX."""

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
  batch_size = 4
  num_ids = 16
  learning_rate = 0.5
  num_steps = 10

  # Initialize Variables
  key = jax.random.PRNGKey(0)
  key, k_table = jax.random.split(key)
  k1, k2, k3 = jax.random.split(k_table, 3)

  embedding_table1 = jax.random.normal(k1, (vocab_size, embedding_dim))
  embedding_table2 = jax.random.normal(k2, (vocab_size, embedding_dim))
  embedding_table3 = jax.random.normal(k3, (vocab_size, embedding_dim))

  # SparseCore setup
  mesh = Mesh(jax.devices(), axis_names=("i",))
  sc_layout = layout.Layout(major_to_minor=(0, 1), tiling=((8,),))
  sharding = layout.Format(
      sc_layout,
      jax.sharding.NamedSharding(mesh, PartitionSpec()),
  )

  # Place tables with SparseCore layout
  embedding_table1 = jax.device_put(embedding_table1, sharding)
  embedding_table2 = jax.device_put(embedding_table2, sharding)
  embedding_table3 = jax.device_put(embedding_table3, sharding)

  # Toy target for loss
  target = jnp.ones((batch_size, embedding_dim))

  opt = optimizer.SGD(learning_rate)
  opt_state1 = opt.init(embedding_table1)
  opt_state2 = opt.init(embedding_table2)
  opt_state3 = opt.init(embedding_table3)

  @jax.jit
  def compute_loss(acts):
    return jnp.mean(jnp.square(acts - target))

  @jax.jit
  def train_step(t1, t2, t3, os1, os2, os3, current_key):
    new_key, subkey = jax.random.split(current_key)
    sk1, sk2, subkey = jax.random.split(subkey, 3)

    # Distinct indices for each table
    ids1 = jax.random.randint(sk1, (num_ids,), 0, vocab_size)
    ids2 = jax.random.randint(sk2, (num_ids,), 0, vocab_size)
    ids3 = jax.random.randint(subkey, (num_ids,), 0, vocab_size)

    valency = num_ids // batch_size
    idx1 = ids1.reshape(batch_size, valency)
    idx2 = ids2.reshape(batch_size, valency)
    idx3 = ids3.reshape(batch_size, valency)

    act1, res1 = nn.lookup(t1, idx1, combiner="sum")
    act2, res2 = nn.lookup(t2, idx2, combiner="sum")
    act3, res3 = nn.lookup(t3, idx3, combiner="sum")

    # Compute loss and manual gradient wrt activations.
    sum_acts = act1 + act2 + act3
    loss_val = compute_loss(sum_acts)
    grad_acts = 2.0 * (sum_acts - target) / (batch_size * embedding_dim)

    new_t1, new_os1 = nn.apply_and_update(
        t1,
        os1,
        grad_output=grad_acts,
        optimizer=opt,
        combiner="sum",
        residuals=res1,
    )
    new_t2, new_os2 = nn.apply_and_update(
        t2,
        os2,
        grad_output=grad_acts,
        optimizer=opt,
        combiner="sum",
        residuals=res2,
    )
    new_t3, new_os3 = nn.apply_and_update(
        t3,
        os3,
        grad_output=grad_acts,
        optimizer=opt,
        combiner="sum",
        residuals=res3,
    )

    return new_t1, new_t2, new_t3, new_os1, new_os2, new_os3, loss_val, new_key

  logging.info("Starting %d training steps...", num_steps)
  t1, t2, t3 = embedding_table1, embedding_table2, embedding_table3
  os1, os2, os3 = opt_state1, opt_state2, opt_state3
  curr_key = key

  for step in range(num_steps):
    t1, t2, t3, os1, os2, os3, loss_val, curr_key = train_step(
        t1, t2, t3, os1, os2, os3, curr_key
    )
    logging.info("Step %d: Loss = %.6f", step, float(loss_val))


if __name__ == "__main__":
  app.run(main)
