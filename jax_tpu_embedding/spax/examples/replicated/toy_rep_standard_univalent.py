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
"""Toy replicated univalent embedding model for SPAX."""

from collections.abc import Mapping, Sequence
import time
import typing

from absl import app
from absl import logging
from flax import linen as nn
import jax
import jax.numpy as jnp
from jax_tpu_embedding.sparsecore.lib.nn import embedding as jax_sc_embedding
from jax_tpu_embedding.sparsecore.lib.nn import embedding_spec
from jax_tpu_embedding.spax import nn as spax_nn
from jax_tpu_embedding.spax import optimizer as spax_optimizer
import numpy as np


class ReplicatedEmbedding(nn.Module):
  """Flax module for replicated embedding lookup (univalent / pure gather)."""

  vocab_size: int
  embedding_dim: int

  @nn.compact
  def __call__(self, ids: jax.Array, batch_size: int) -> jax.Array:
    table = self.param(
        "table",
        jax.nn.initializers.normal(),
        (self.vocab_size, self.embedding_dim),
    )
    if self.is_initializing():
      return jnp.zeros((batch_size, self.embedding_dim), dtype=table.dtype)
    # Univalent: 1D input bypasses segment_ids, repeat, and scatter pooling,
    # executing a pure gather on SparseCore directly.
    return spax_nn.lookup(
        table,
        ids.reshape(-1),
    )[0]


def stack_replicated_inputs(
    local_features: Mapping[str, jax.Array | np.ndarray],
    replicated_specs: Mapping[str, embedding_spec.FeatureSpec],
) -> jax.Array:
  """Stacks inputs for replicated tables on the fly (univalent).

  For univalent features (valency=1), segment_ids generation and jnp.repeat
  are completely bypassed, only returning stacked 1D IDs for pure gather.

  Args:
    local_features: Dictionary of raw dense IDs for the local batch.
    replicated_specs: Dictionary of FeatureSpecs for replicated tables.

  Returns:
    stacked_ids ready for univalent lookup.
  """
  all_ids = []
  offset = 0
  for feat_name, feat_spec in replicated_specs.items():
    raw_ids = local_features[feat_name]
    all_ids.append(raw_ids.reshape(-1) + offset)
    offset += feat_spec.table_spec.vocabulary_size

  return jnp.concatenate(all_ids)


def tc_loss_and_grad(
    acts: jax.Array, local_target: jax.Array
) -> tuple[jax.Array, jax.Array]:
  """Computes loss and activation gradients on TensorCore.

  Args:
    acts: Activations array from SparseCore forward pass.
    local_target: Target labels array for the local batch.

  Returns:
    A tuple of (loss, grad_acts) where loss is scalar loss and grad_acts is the
    gradient of loss with respect to activations.
  """

  def loss_fn(acts: jax.Array) -> jax.Array:
    return jnp.mean(jnp.square(acts - local_target))

  loss, vjp_fn_loss = jax.vjp(loss_fn, acts)
  return loss, vjp_fn_loss(jnp.ones(()))[0]


def main(argv: Sequence[str]) -> None:
  del argv

  # Hyperparameters
  valency = 1
  embedding_dim = 8
  batch_size = jax.device_count() * 4
  num_ids = 16
  learning_rate = 0.5
  num_steps = 100

  # Initialize Variables
  key = jax.random.PRNGKey(0)

  # SparseCore setup
  mesh = jax.sharding.Mesh(jax.devices(), axis_names=("i",))

  # Setup Feature and Table specs
  table_sizes = {
      "table1": 10,
      "table2": 100,
      "table3": 1000,
      "table4": 2000,
  }

  feature_specs_mod = {}
  feature_specs_rep = {}

  for name, size in table_sizes.items():
    table_spec = embedding_spec.TableSpec(
        vocabulary_size=size,
        embedding_dim=embedding_dim,
        initializer=jax.nn.initializers.normal(),
        optimizer=embedding_spec.SGDOptimizerSpec(learning_rate=learning_rate),
        combiner="sum",
        name=name,
        max_ids_per_partition=num_ids,
        max_unique_ids_per_partition=num_ids,
    )
    feature_spec = embedding_spec.FeatureSpec(
        table_spec=table_spec,
        input_shape=(batch_size, valency),
        output_shape=(batch_size, embedding_dim),
        name="feature_" + name,
    )

    if size < 1000:  # REPLICATE tables
      feature_specs_rep["feature_" + name] = feature_spec
    else:  # MOD tables
      feature_specs_mod["feature_" + name] = feature_spec

  feature_specs_mod = nn.FrozenDict(feature_specs_mod)
  feature_specs_rep = nn.FrozenDict(feature_specs_rep)

  jax_sc_embedding.prepare_feature_specs_for_training(
      feature_specs_mod,
      global_device_count=1,
      num_sc_per_device=4,
  )

  table_specs_mod = {
      v.table_spec.name: v.table_spec for v in feature_specs_mod.values()
  }

  mod_keys = {v.table_spec.name for v in feature_specs_mod.values()}

  k_mod, k_rep = jax.random.split(key)

  emb_variables_mod = jax_sc_embedding.init_embedding_variables(
      k_mod,
      table_specs_mod,
      jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("i", None)),
      4,
  )
  optimizer = spax_optimizer.SGD(learning_rate)
  total_vocab_size_rep = sum(
      v.table_spec.vocabulary_size for v in feature_specs_rep.values()
  )
  rep_emb = ReplicatedEmbedding(
      vocab_size=total_vocab_size_rep, embedding_dim=embedding_dim
  )
  # We need dummy inputs for init
  dummy_ids = jnp.zeros((num_ids,), dtype=jnp.int32)
  local_batch_size = batch_size // jax.device_count()

  rep_variables = rep_emb.init(k_rep, dummy_ids, local_batch_size)

  stack_name_rep = "table_rep_stacked"

  emb_variables_rep = {
      stack_name_rep: jax_sc_embedding.EmbeddingVariables(
          table=rep_variables["params"]["table"], slot=()
      )
  }

  emb_variables = {**emb_variables_mod, **emb_variables_rep}

  # Toy target for loss
  target = jnp.ones((batch_size, embedding_dim))

  opt_states_mod = {
      name: optimizer.init(var.table) for name, var in emb_variables_mod.items()
  }
  opt_states_rep = {
      stack_name_rep: optimizer.init(rep_variables["params"]["table"])
  }
  opt_states = {**opt_states_mod, **opt_states_rep}

  @jax.jit(
      compiler_options={
          "xla_tpu_sc_enable_collectives_in_tpu_embedding": True,
      }
  )
  def train_step(sparse_inputs_tuple, target_input, emb_variables, opt_states):
    mod_inputs, rep_inputs = sparse_inputs_tuple
    local_batch_size = batch_size // jax.device_count()

    def sc_fwd(mod_inputs_local, rep_inputs_local, emb_vars_local):
      total_activations = jnp.zeros((local_batch_size, embedding_dim))

      emb_vars_mod = {k: v for k, v in emb_vars_local.items() if k in mod_keys}
      s_inputs_mod = jax_sc_embedding.SparseDenseMatmulInput(
          lhs_row_pointers={
              k: v
              for k, v in mod_inputs_local.lhs_row_pointers.items()
              if k in mod_keys
          },
          lhs_embedding_ids={
              k: v
              for k, v in mod_inputs_local.lhs_embedding_ids.items()
              if k in mod_keys
          },
          lhs_sample_ids={
              k: v
              for k, v in mod_inputs_local.lhs_sample_ids.items()
              if k in mod_keys
          },
          lhs_gains={
              k: v
              for k, v in mod_inputs_local.lhs_gains.items()
              if k in mod_keys
          },
      )

      acts_mod = jax_sc_embedding.tpu_sparse_dense_matmul(
          s_inputs_mod,
          emb_vars_mod,
          feature_specs_mod,
          global_device_count=mesh.size,
          sharding_strategy="MOD",
          num_sc_per_device=4,
      )
      for acts in jax.tree.leaves(acts_mod):
        total_activations += acts

      ids = stack_replicated_inputs(rep_inputs_local, feature_specs_rep)

      acts_rep = typing.cast(
          jax.Array,
          rep_emb.apply(
              {"params": {"table": emb_vars_local[stack_name_rep].table}},
              ids,
              local_batch_size,
          ),
      )
      num_rep_features = len(feature_specs_rep)
      acts_rep = jnp.sum(
          jnp.reshape(
              acts_rep, (num_rep_features, local_batch_size, embedding_dim)
          ),
          axis=0,
      )

      total_activations += acts_rep
      return total_activations

    sparse_in_specs = jax.tree_util.tree_map(
        lambda _: jax.sharding.PartitionSpec("i"), mod_inputs
    )
    inputs_rep_in_specs = jax.tree_util.tree_map(
        lambda _: jax.sharding.PartitionSpec("i"), rep_inputs
    )
    emb_vars_in_specs = {
        name: (
            jax.sharding.PartitionSpec("i", None)
            if name in mod_keys
            else jax.sharding.PartitionSpec()
        )
        for name in emb_variables.keys()
    }

    activations = jax.shard_map(
        sc_fwd,
        mesh=mesh,
        in_specs=(sparse_in_specs, inputs_rep_in_specs, emb_vars_in_specs),
        out_specs=jax.sharding.PartitionSpec("i", None),
        check_vma=False,
    )(mod_inputs, rep_inputs, emb_variables)

    loss, grad_acts = jax.shard_map(
        tc_loss_and_grad,
        mesh=mesh,
        in_specs=(
            jax.sharding.PartitionSpec("i", None),
            jax.sharding.PartitionSpec("i", None),
        ),
        out_specs=(
            jax.sharding.PartitionSpec(),
            jax.sharding.PartitionSpec("i", None),
        ),
        check_vma=False,
    )(activations, target_input)

    def sc_bwd(
        mod_inputs_local,
        inputs_rep_local,
        grad_acts_local,
        emb_vars_local,
        opt_sts_local,
    ):
      new_emb_vars = {}
      new_opt_sts = {}

      mod_keys_set = set(mod_keys)
      s_inputs_mod = jax_sc_embedding.SparseDenseMatmulInput(
          lhs_row_pointers={
              k: v
              for k, v in mod_inputs_local.lhs_row_pointers.items()
              if k in mod_keys_set
          },
          lhs_embedding_ids={
              k: v
              for k, v in mod_inputs_local.lhs_embedding_ids.items()
              if k in mod_keys_set
          },
          lhs_sample_ids={
              k: v
              for k, v in mod_inputs_local.lhs_sample_ids.items()
              if k in mod_keys_set
          },
          lhs_gains={
              k: v
              for k, v in mod_inputs_local.lhs_gains.items()
              if k in mod_keys_set
          },
      )

      emb_vars_mod = {
          k: v for k, v in emb_vars_local.items() if k in mod_keys_set
      }
      grad_acts_mod = dict.fromkeys(feature_specs_mod, grad_acts_local)

      new_emb_vars_mod = jax_sc_embedding.tpu_sparse_dense_matmul_grad(
          grad_acts_mod,
          s_inputs_mod,
          emb_vars_mod,
          feature_specs_mod,
          sharding_strategy="MOD",
          num_sc_per_device=4,
      )
      new_emb_vars.update(new_emb_vars_mod)

      ids = stack_replicated_inputs(inputs_rep_local, feature_specs_rep)

      o_state = opt_sts_local[stack_name_rep]

      # Grad acts is broadcast to each replicated feature (since activations
      # were summed)
      num_rep_features = len(feature_specs_rep)
      grad_acts_rep = jnp.tile(grad_acts_local, (num_rep_features, 1))

      # 1D univalent inputs bypass unpooling and repeat in DenseLookupStrategy
      # backward.
      new_table, new_o_state = spax_nn.apply_and_update(
          emb_vars_local[stack_name_rep].table,
          o_state,
          grad_output=grad_acts_rep,
          indices=ids.reshape(-1),
          optimizer=optimizer,
          mesh=mesh,
          sharding=jax.sharding.PartitionSpec(),
      )

      new_emb_vars[stack_name_rep] = jax_sc_embedding.EmbeddingVariables(
          table=new_table, slot=()
      )
      new_opt_sts[stack_name_rep] = new_o_state

      for table_name in mod_keys:
        new_opt_sts[table_name] = opt_sts_local[table_name]

      return new_emb_vars, new_opt_sts

    new_emb_vars, new_opt_sts = jax.shard_map(
        sc_bwd,
        mesh=mesh,
        in_specs=(
            sparse_in_specs,
            inputs_rep_in_specs,
            jax.sharding.PartitionSpec("i", None),
            emb_vars_in_specs,
            jax.sharding.PartitionSpec(),
        ),
        out_specs=(emb_vars_in_specs, jax.sharding.PartitionSpec()),
        check_vma=False,
    )(mod_inputs, rep_inputs, grad_acts, emb_variables, opt_states)

    return new_emb_vars, new_opt_sts, loss

  logging.info("Preprocessing inputs for %d steps...", num_steps)
  all_inputs = []
  all_feature_specs = {**feature_specs_mod, **feature_specs_rep}
  for _ in range(num_steps):
    inputs = {
        feat_name: np.random.randint(
            0,
            all_feature_specs[feat_name].table_spec.vocabulary_size,
            size=(batch_size, valency),
            dtype=np.int32,
        )
        for feat_name in all_feature_specs.keys()
    }

    sparse_inputs, _ = jax_sc_embedding.preprocess_sparse_dense_matmul_input(
        features={k: inputs[k] for k in feature_specs_mod.keys()},
        features_weights=None,
        feature_specs=feature_specs_mod,
        local_device_count=jax.local_device_count(),
        global_device_count=jax.device_count(),
        num_sc_per_device=4,
        sharding_strategy="MOD",
    )

    inputs_rep = {k: inputs[k] for k in feature_specs_rep.keys()}

    all_inputs.append((sparse_inputs.sparse_dense_matmul_input, inputs_rep))

  logging.info("Starting %d training steps...", num_steps)
  t0 = time.time()

  for step in range(num_steps):
    current_input = all_inputs[step]
    emb_variables, opt_states, loss_val = train_step(
        current_input, target, emb_variables, opt_states
    )
    logging.info("Step %d, loss: %.6f", step, float(loss_val))

  jax.tree.map(lambda x: x.block_until_ready(), emb_variables)

  t1 = time.time()
  logging.info("Total time for %d steps: %.6f seconds", num_steps, t1 - t0)
  logging.info("Average time per step: %.6f seconds", (t1 - t0) / num_steps)


if __name__ == "__main__":
  app.run(main)
