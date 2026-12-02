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
"""Toy model for the minimal V2 SparseCore embedding API."""

import time
from typing import cast

from absl import app
from flax import linen as nn
import jax
import jax.numpy as jnp
from jax_tpu_embedding.sparsecore.lib.nn import embedding as jax_sc_embedding
from jax_tpu_embedding.sparsecore.lib.nn import embedding_pipelining_utils as ep_utils
from jax_tpu_embedding.sparsecore.lib.nn import embedding_spec
from jax_tpu_embedding.spax import nn as spax_nn
from jax_tpu_embedding.spax import optimizer as spax_optimizer
import numpy as np


class ReplicatedEmbedding(nn.Module):
  """Flax module for replicated embedding lookup."""

  vocab_size: int
  embedding_dim: int

  @nn.compact
  def __call__(self, ids, batch_size):
    table = self.param(
        "table",
        jax.nn.initializers.normal(),
        (self.vocab_size, self.embedding_dim),
    )
    if self.is_initializing():
      return jnp.zeros((batch_size, self.embedding_dim), dtype=table.dtype)
    return spax_nn.lookup(
        table,
        ids.reshape(batch_size, -1),
        combiner="sum",
    )[0]


def stack_replicated_inputs(
    local_features, replicated_specs, batch_size_per_device
):
  """Stacks inputs for replicated tables on the fly.

  Args:
    local_features: Dictionary of raw dense IDs for the local batch.
    replicated_specs: Dictionary of FeatureSpecs for replicated tables.
    batch_size_per_device: The batch size on this specific device.

  Returns:
    A tuple of (stacked_ids, stacked_segment_ids) ready for lookup.
  """
  all_ids = []
  all_segment_ids = []
  offset = 0
  for feat_name, feat_spec in replicated_specs.items():
    raw_ids = local_features[feat_name]
    valency = raw_ids.shape[1]
    all_ids.append(raw_ids.reshape(-1) + offset)
    all_segment_ids.append(
        jnp.repeat(jnp.arange(batch_size_per_device), valency)
    )
    offset += feat_spec.table_spec.vocabulary_size

  stacked_ids = jnp.concatenate(all_ids)
  stacked_segment_ids = jnp.concatenate(all_segment_ids)
  return stacked_ids, stacked_segment_ids


def main(argv):
  del argv

  # Hyperparameters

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
        input_shape=(batch_size, 1),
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

  feature_specs_mod = nn.FrozenDict(feature_specs_mod)
  feature_specs_rep = nn.FrozenDict(feature_specs_rep)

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
      vocab_size=total_vocab_size_rep, embedding_dim=8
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

  def sc_fwd_fn(sparse_inputs_tuple, emb_variables):
    mod_inputs, rep_inputs = sparse_inputs_tuple
    local_batch_size = batch_size // jax.device_count()

    def sc_fwd_sc(mod_inputs_local, rep_inputs_local, emb_vars_local):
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

      ids, _ = stack_replicated_inputs(
          rep_inputs_local, feature_specs_rep, local_batch_size
      )

      acts_rep = cast(
          jax.Array,
          rep_emb.apply(
              {"params": {"table": emb_vars_local[stack_name_rep].table}},
              ids,
              local_batch_size,
          ),
      )
      total_activations += acts_rep
      total_activations = jax.lax.pmean(total_activations, axis_name="i")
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

    total_activations = jax.shard_map(
        sc_fwd_sc,
        mesh=mesh,
        in_specs=(sparse_in_specs, inputs_rep_in_specs, emb_vars_in_specs),
        out_specs=jax.sharding.PartitionSpec("i", None),
        check_vma=False,
    )(mod_inputs, rep_inputs, emb_variables)

    return total_activations, None

  def tc_fn(activations, target_input, opt_states, sc_fwd_aux=None):
    del sc_fwd_aux

    def tc_sc(acts, local_target):

      def loss_fn(acts):
        return jnp.mean(jnp.square(acts - local_target))

      loss, vjp_fn_loss = jax.vjp(loss_fn, acts)
      grad_acts = vjp_fn_loss(jnp.ones(()))[0]
      return loss, grad_acts

    loss, grad_acts = jax.shard_map(
        tc_sc,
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

    return grad_acts, loss, opt_states, opt_states

  def sc_bwd_fn(sparse_inputs_tuple, grad_acts, emb_variables, tc_aux):
    mod_inputs, rep_inputs = sparse_inputs_tuple
    opt_states = tc_aux
    local_batch_size = batch_size // jax.device_count()

    def sc_bwd_sc(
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

      ids, _ = stack_replicated_inputs(
          inputs_rep_local, feature_specs_rep, local_batch_size
      )

      o_state = opt_sts_local[stack_name_rep]

      new_table, new_o_state = spax_nn.apply_and_update(
          emb_vars_local[stack_name_rep].table,
          o_state,
          grad_output=grad_acts_local,
          indices=ids.reshape(local_batch_size, -1),
          optimizer=optimizer,
          combiner="sum",
      )

      new_emb_vars[stack_name_rep] = jax_sc_embedding.EmbeddingVariables(
          table=new_table, slot=()
      )
      new_opt_sts[stack_name_rep] = new_o_state

      for table_name in mod_keys:
        new_opt_sts[table_name] = opt_sts_local[table_name]

      return new_emb_vars, new_opt_sts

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

    new_emb_vars, new_opt_sts = jax.shard_map(
        sc_bwd_sc,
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

    return new_emb_vars, new_opt_sts

  def train_step_fn(pi, os, ev, ps, ft):
    return ep_utils.step(
        pipeline_input=pi,
        tc_train_state=os,
        embedding_variables=ev,
        pipeline_state=ps,
        sc_fwd_function=sc_fwd_fn,  # pyrefly: ignore[bad-argument-type]
        tc_function=tc_fn,  # pyrefly: ignore[bad-argument-type]
        sc_bwd_function=sc_bwd_fn,  # pyrefly: ignore[bad-argument-type]
        fake_tc_step=ft,
    )

  train_step = jax.jit(train_step_fn, static_argnames=["ft"])

  print(f"Preprocessing inputs for {num_steps} steps...")
  all_inputs = []
  valency = 4
  for _ in range(num_steps):
    all_feature_specs = {**feature_specs_mod, **feature_specs_rep}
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

  dummy_pipeline_input = ep_utils.CurrentStepInput(
      sparse_inputs=all_inputs[0],
      dense_inputs=target,
  )

  pipeline_state = ep_utils.get_initial_state(
      pipeline_input=dummy_pipeline_input,
      tc_train_state=opt_states,
      embedding_variables=emb_variables,
      sc_fwd_function=sc_fwd_fn,  # pyrefly: ignore[bad-argument-type]
      tc_function=tc_fn,  # pyrefly: ignore[bad-argument-type]
  )

  print(f"Starting {num_steps + 2} pipelined training steps...")
  t0 = time.time()

  step_counter = 0
  while step_counter < num_steps + 2:
    if step_counter < num_steps:
      current_input = all_inputs[step_counter]
    else:
      current_input = jax.tree.map(jnp.zeros_like, all_inputs[0])

    pipeline_input = ep_utils.CurrentStepInput(
        sparse_inputs=current_input,
        dense_inputs=target,
    )

    fake_tc_step = not ep_utils.is_output_valid(step_counter, num_steps)
    print("fake_tc_step", fake_tc_step)
    _, sc_bwd_aux, _, emb_variables, pipeline_state = train_step(
        pipeline_input, opt_states, emb_variables, pipeline_state, fake_tc_step
    )

    if not fake_tc_step:
      opt_states = sc_bwd_aux

    step_counter += 1

  jax.tree.map(lambda x: x.block_until_ready(), emb_variables)

  t1 = time.time()
  print(f"Total time for {num_steps + 2} steps: {t1 - t0:.6f} seconds")
  print(f"Average time per step: {(t1 - t0)/(num_steps + 2):.6f} seconds")


if __name__ == "__main__":
  app.run(main)
