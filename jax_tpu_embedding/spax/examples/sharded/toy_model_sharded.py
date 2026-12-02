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
"""Toy model for the minimal V2 SparseCore embedding API with a sharded table."""

from absl import app
from absl import logging
import jax
from jax.experimental import layout
import jax.numpy as jnp
from jax.sharding import Mesh
from jax.sharding import PartitionSpec
from jax_tpu_embedding.spax import nn
from jax_tpu_embedding.spax import optimizer
import numpy as np


def sort_indices_by_target_device(
    indices: jax.Array, vocab_size: int, num_devices: int
) -> jax.Array:
  """Sorts input indices by their target devices (sharding partition)."""
  shard_size = vocab_size // num_devices
  flat_indices = indices.ravel()
  target_devices = flat_indices // shard_size
  sort_idx = jnp.argsort(target_devices)
  sorted_flat_indices = flat_indices[sort_idx]
  return sorted_flat_indices.reshape(indices.shape)


def main(argv):
  del argv

  # Hyperparameters
  vocab_size = 100000
  embedding_dim = 128
  num_devices = len(jax.devices())
  logging.info("num_devices: %d", num_devices)
  local_batch_size = 128
  valency = 4
  batch_size = local_batch_size * num_devices
  learning_rate = 0.5
  num_steps = 100

  # Initialize Variables
  key = jax.random.PRNGKey(0)
  k_table, k_indices = jax.random.split(key, 2)

  # Keep these for testing if needed.
  # embedding_table = jnp.array(
  #     [[1, 1], [2, 2], [3, 3], [4, 4], [5, 5], [6, 6], [7, 7], [8, 8]],
  #     dtype=jnp.float32,
  # )
  # raw_indices = (
  #     jnp.array([[1, 2], [6, 7], [0, 5], [3, 2]])
  #     if num_devices == 4
  #     else jnp.array([
  #         [1, 2],
  #         [6, 7],
  #         [5, 0],
  #         [2, 3],
  #         [1, 2],
  #         [6, 7],
  #         [5, 0],
  #         [2, 3],
  #     ])
  # )
  embedding_table = jax.random.uniform(
      k_table, shape=(vocab_size, embedding_dim), minval=-0.1, maxval=0.1
  )
  raw_indices = jax.random.randint(
      k_indices,
      shape=(batch_size, valency),
      minval=0,
      maxval=vocab_size,
  )
  logging.info("raw_indices: %s", raw_indices)

  lookup_indices = sort_indices_by_target_device(
      raw_indices, vocab_size, num_devices
  )
  logging.info("lookup_indices: %s", lookup_indices)
  logging.info("embedding_table: %s", embedding_table)

  # SparseCore setup
  devices = np.array(jax.devices()).reshape(-1, 1)
  mesh = Mesh(devices, axis_names=("i", "j"))
  sc_layout = layout.Layout(major_to_minor=(0, 1), tiling=((8,),))

  # Table is sharded along the vocabulary axis
  table_sharding = layout.Format(
      sc_layout,
      jax.sharding.NamedSharding(mesh, PartitionSpec("i", None)),
  )
  indices_sharding = jax.sharding.NamedSharding(mesh, PartitionSpec("i", None))

  # Place table with SparseCore layout
  embedding_table = jax.device_put(embedding_table, table_sharding)
  lookup_indices = jax.device_put(lookup_indices, indices_sharding)

  # Toy target for loss, sharded along batch axis to match activations
  target = jnp.ones((batch_size, embedding_dim))
  target_sharding = jax.sharding.NamedSharding(mesh, PartitionSpec("i", None))
  target = jax.device_put(target, target_sharding)

  opt = optimizer.SGD(learning_rate)
  opt_state = opt.init(embedding_table)

  @jax.jit
  def compute_loss(acts):
    return jnp.mean(jnp.square(acts - target))

  @jax.jit(
      compiler_options={
          "xla_tpu_sc_enable_collectives_in_tpu_embedding": True,
          "xla_tpu_debug_disable_sparse_core_all_to_all_spmem_bounce_buffer": (
              True
          ),
      },
  )
  def train_step(embedding_table, opt_state, key):
    acts, residuals = nn.lookup(
        embedding_table,
        lookup_indices,
        mesh=mesh,
        sharding="i",
        combiner="sum",
        sharding_mode="div",
    )

    loss, grad_output = jax.value_and_grad(compute_loss)(acts)

    new_table, new_opt_state = nn.apply_and_update(
        embedding_table,
        opt_state,
        grad_output=grad_output,
        optimizer=opt,
        mesh=mesh,
        sharding="i",
        combiner="sum",
        sharding_mode="div",
        residuals=residuals,
    )

    return new_table, new_opt_state, loss, key

  print(f"Starting {num_steps} training steps...")

  try:
    print("Lowering train_step...")
    lowered = train_step.lower(embedding_table, opt_state, k_indices)
    print("Lowering successful. Lowered StableHLO:")
    print(lowered.as_text())
  except RuntimeError as e:
    print("Lowering failed:", e)

  for step in range(num_steps):
    embedding_table, opt_state, loss_val, k_indices = train_step(
        embedding_table, opt_state, k_indices
    )
    if step % 10 == 0:
      print(f"Step {step}: Loss = {loss_val:.6f}")


if __name__ == "__main__":
  app.run(main)
