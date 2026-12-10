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
"""Sharded CSR table pipelined toy model for SPAX using sparse_map_row."""

from absl import app
from absl import logging
import jax
from jax.experimental import layout
import jax.numpy as jnp
from jax.sharding import Mesh
from jax.sharding import PartitionSpec
from jax_tpu_embedding.sparsecore.lib.nn import embedding_pipelining_utils as ep_utils
from jax_tpu_embedding.spax import nn
from jax_tpu_embedding.spax import optimizer
import numpy as np

PAD_WIDTH = 16
ROW_ALIGN = 8
PAD_VALUE = int(np.iinfo(np.int32).max)


def pad_length_numpy(arr: np.ndarray, length: int, value: float) -> np.ndarray:
  """Pads a numpy array with value up to the length size."""
  if length <= 0 or arr.shape[0] % length == 0:
    return arr
  pad_len = length - (arr.shape[0] % length)
  return np.pad(arr, (0, pad_len), constant_values=value)


def prepare_csr_data_host(
    inputs: np.ndarray,
    segment_ids: np.ndarray,
    gains: np.ndarray,
    num_devices: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """Prepares sharded CSR metadata on the host CPU for all target devices."""
  local_batch_size = inputs.shape[0] // num_devices

  all_row_ptrs = []
  all_indices = []
  all_segment_ids = []
  all_gains = []

  # Calculate CSR layouts for each device slice on host CPU
  for d in range(num_devices):
    device_inputs = inputs[d * local_batch_size : (d + 1) * local_batch_size]
    device_segment_ids = (
        segment_ids[d * local_batch_size : (d + 1) * local_batch_size]
        - d * local_batch_size
    )
    device_gains = gains[d * local_batch_size : (d + 1) * local_batch_size]

    # Sort device inputs by target device sharding partition
    device_inputs_flat = device_inputs.ravel()
    device_targets = device_inputs_flat % num_devices
    sort_idx = np.lexsort((device_inputs_flat, device_targets))

    sorted_indices = device_inputs_flat[sort_idx]
    sorted_segment_ids = device_segment_ids.ravel()[sort_idx]
    sorted_gains = device_gains.ravel()[sort_idx]

    # Searchsorted boundaries
    row_ptrs_local = np.searchsorted(
        device_targets[sort_idx], np.arange(num_devices + 1)
    )
    row_ptrs_local = row_ptrs_local[:-1]

    row_ptrs_list = []
    indices_list = []
    segment_ids_list = []
    gains_list = []

    for i in range(num_devices):
      start = row_ptrs_local[i]
      if i == num_devices - 1:
        end = len(sorted_indices)
      else:
        end = row_ptrs_local[i + 1]

      local_indices = sorted_indices[start:end]
      local_segment_ids = sorted_segment_ids[start:end]
      local_gains = sorted_gains[start:end]

      indices_targets = local_indices // num_devices

      local_sort_idx = np.lexsort((local_indices, indices_targets))
      local_indices = local_indices[local_sort_idx] // num_devices
      local_segment_ids = local_segment_ids[local_sort_idx]
      local_gains = local_gains[local_sort_idx]

      padded_indices = pad_length_numpy(local_indices, ROW_ALIGN, PAD_VALUE)
      padded_segment_ids = pad_length_numpy(
          local_segment_ids, ROW_ALIGN, PAD_VALUE
      )
      padded_gains = pad_length_numpy(local_gains, ROW_ALIGN, 0.0)

      # Row i ends at current length + local count.
      row_ptrs_list.append(len(indices_list) + len(local_indices))
      indices_list.extend(padded_indices)
      segment_ids_list.extend(padded_segment_ids)
      gains_list.extend(padded_gains)

    all_row_ptrs.append(np.array(row_ptrs_list, dtype=np.int32))
    all_indices.append(np.array(indices_list, dtype=np.int32))
    all_segment_ids.append(np.array(segment_ids_list, dtype=np.int32))
    all_gains.append(np.array(gains_list, dtype=np.float32))

  # Pad all arrays to the same length, leaving at least `ROW_ALIGN` elements
  # after the last row: `sparse_map_row` starts each trailing empty row's
  # output stream at `round_up(last_row_end, ROW_ALIGN)`, which must lie inside
  # the buffer.
  max_len = max(len(arr) for arr in all_indices) + ROW_ALIGN

  for i in range(num_devices):
    pad_needed = max_len - len(all_indices[i])
    filler_val = (
        -(-all_row_ptrs[i][-1] // ROW_ALIGN) * ROW_ALIGN
        if len(all_row_ptrs[i]) > 0
        else 0
    )
    all_row_ptrs[i] = pad_length_numpy(all_row_ptrs[i], PAD_WIDTH, filler_val)
    if pad_needed > 0:
      all_indices[i] = np.pad(
          all_indices[i], (0, pad_needed), constant_values=PAD_VALUE
      )
      all_segment_ids[i] = np.pad(
          all_segment_ids[i], (0, pad_needed), constant_values=PAD_VALUE
      )
      all_gains[i] = np.pad(all_gains[i], (0, pad_needed), constant_values=0.0)

  # Concatenate arrays into global flat 1D shapes
  return (
      np.concatenate(all_row_ptrs),
      np.concatenate(all_indices),
      np.concatenate(all_segment_ids),
      np.concatenate(all_gains),
  )


def main(argv):
  del argv

  # Hyperparameters
  vocab_size = 100000
  embedding_dim = 128
  num_devices = len(jax.devices())
  local_batch_size = 128
  valency = 4
  batch_size = local_batch_size * num_devices
  # A device never sends more than its own lookups to one shard.
  max_ids_per_device = local_batch_size * valency
  max_unique_ids_per_device = local_batch_size * valency
  learning_rate = 0.5
  num_steps = 100

  # Initialize Variables
  key = jax.random.PRNGKey(0)
  k_table, k_indices = jax.random.split(key, 2)

  embedding_table = jax.random.uniform(
      k_table, shape=(vocab_size, embedding_dim), minval=-0.1, maxval=0.1
  )
  inputs = jax.random.randint(
      k_indices,
      shape=(batch_size, valency),
      minval=0,
      maxval=vocab_size,
  )

  segment_ids = np.repeat(np.arange(inputs.shape[0]), valency).reshape(
      inputs.shape
  )
  rng_gains = np.random.default_rng(1)
  gains = rng_gains.normal(0, 1, size=inputs.shape).astype(np.float32)

  # Host CPU precomputation of CSR layouts
  inputs_np = np.array(inputs)
  segment_ids_np = np.array(segment_ids)
  gains_np = np.array(gains)
  (
      row_ptrs_np,
      indices_np,
      segment_ids_np,
      gains_np,
  ) = prepare_csr_data_host(inputs_np, segment_ids_np, gains_np, num_devices)

  # SparseCore setup
  devices = np.array(jax.devices()).reshape(-1, 1)
  mesh = Mesh(devices, axis_names=("i", "j"))
  sc_layout = layout.Layout(major_to_minor=(0, 1), tiling=((8,),))

  # Table is sharded along the vocabulary axis
  table_sharding = layout.Format(
      sc_layout,
      jax.sharding.NamedSharding(mesh, PartitionSpec("i", None)),
  )
  input_sharding_1d = jax.sharding.NamedSharding(mesh, PartitionSpec("i"))

  # Place table with SparseCore layout
  embedding_table = jax.device_put(embedding_table, table_sharding)
  indices = jax.device_put(indices_np, input_sharding_1d)
  segment_ids = jax.device_put(segment_ids_np, input_sharding_1d)
  gains = jax.device_put(gains_np, input_sharding_1d)
  row_ptrs = jax.device_put(row_ptrs_np, input_sharding_1d)

  # Toy target for loss, sharded along batch axis to match activations
  target = jnp.ones((batch_size, embedding_dim))
  target_sharding = jax.sharding.NamedSharding(mesh, PartitionSpec("i", None))
  target = jax.device_put(target, target_sharding)

  opt = optimizer.SGD(learning_rate)
  opt_state = opt.init(embedding_table)

  compiler_options = {
      "xla_tpu_sc_enable_collectives_in_tpu_embedding": True,
      "xla_tpu_debug_disable_sparse_core_all_to_all_spmem_bounce_buffer": True,
  }

  strategy = nn.strategy.DedupedCsrLookupStrategy(
      local_batch_size=local_batch_size,
      max_ids_per_device=max_ids_per_device,
      max_unique_ids_per_device=max_unique_ids_per_device,
      pad_value=PAD_VALUE,
  )

  def sc_fwd_fn(sparse_inputs, emb_vars):
    table, _ = emb_vars
    return nn.lookup(
        table,
        sparse_inputs,
        mesh=mesh,
        sharding="i",
        strategy=strategy,
    )

  def tc_fn(acts, dense_target, tc_state, sc_fwd_aux):
    def compute_loss(activations):
      return jnp.mean(jnp.square(activations - dense_target))

    loss, grad_output = jax.value_and_grad(compute_loss)(acts)
    return grad_output, loss, tc_state, sc_fwd_aux

  def sc_bwd_fn(sparse_inputs, grad_output, emb_vars, tc_aux):
    del sparse_inputs
    table, cur_opt_state = emb_vars
    new_table, new_opt_state = nn.apply_and_update(
        table,
        cur_opt_state,
        grad_output=grad_output,
        optimizer=opt,
        mesh=mesh,
        sharding="i",
        strategy=strategy,
        residuals=tc_aux,
    )
    return (new_table, new_opt_state), None

  replicated_sharding = jax.sharding.NamedSharding(mesh, PartitionSpec())
  pipeline_input_sharding = ep_utils.CurrentStepInput(
      sparse_inputs=input_sharding_1d,
      dense_inputs=target_sharding,
  )
  emb_vars_sharding = (table_sharding, None)
  pipeline_state_sharding = ep_utils.get_pipeline_state_sharding(
      pipeline_state_cls=ep_utils.PipelineState,
      dense_input_sharding=input_sharding_1d,
      sparse_input_sharding=input_sharding_1d,
      pipeline_output_sharding=replicated_sharding,
      tc_aux_sharding=input_sharding_1d,
  )

  @jax.jit(
      in_shardings=(
          pipeline_input_sharding,
          None,
          emb_vars_sharding,
          pipeline_state_sharding,
      ),
      out_shardings=(
          replicated_sharding,
          None,
          None,
          emb_vars_sharding,
          pipeline_state_sharding,
      ),
      donate_argnums=(2, 3),
      static_argnames=("fake_tc_step",),
      compiler_options=compiler_options,
  )
  def train_step(
      pipeline_input, tc_state, emb_vars, pipeline_state, fake_tc_step
  ):
    return ep_utils.step(
        pipeline_input=pipeline_input,
        tc_train_state=tc_state,
        embedding_variables=emb_vars,
        pipeline_state=pipeline_state,
        sc_fwd_function=sc_fwd_fn,
        tc_function=tc_fn,
        sc_bwd_function=sc_bwd_fn,
        fake_tc_step=fake_tc_step,
    )

  emb_variables = (embedding_table, opt_state)
  tc_train_state = None
  real_input = ep_utils.CurrentStepInput(
      sparse_inputs=(row_ptrs, indices, segment_ids, gains),
      dense_inputs=target,
  )
  # Empty CSR batch for pipeline draining steps.
  dummy_input = ep_utils.CurrentStepInput(
      sparse_inputs=(
          jax.device_put(np.zeros_like(row_ptrs_np), input_sharding_1d),
          jax.device_put(
              np.full_like(indices_np, PAD_VALUE), input_sharding_1d
          ),
          jax.device_put(
              np.full_like(segment_ids_np, PAD_VALUE), input_sharding_1d
          ),
          jax.device_put(np.zeros_like(gains_np), input_sharding_1d),
      ),
      dense_inputs=jnp.zeros_like(target),
  )
  pipeline_state = ep_utils.get_initial_state(
      pipeline_input=dummy_input,
      tc_train_state=tc_train_state,
      embedding_variables=emb_variables,
      sc_fwd_function=sc_fwd_fn,
      tc_function=tc_fn,
      dense_input_sharding=input_sharding_1d,
      sparse_input_sharding=input_sharding_1d,
      pipeline_output_sharding=replicated_sharding,
  )
  pipeline_state = jax.device_put(pipeline_state, pipeline_state_sharding)

  total_steps = ep_utils.get_pipeline_train_steps(num_steps)
  logging.info("Starting %d pipelined training steps...", total_steps)

  for step in range(total_steps):
    pipeline_input = real_input if step < num_steps else dummy_input
    is_valid = ep_utils.is_output_valid(step, num_steps)
    loss_val, _, tc_train_state, emb_variables, pipeline_state = train_step(
        pipeline_input,
        tc_train_state,
        emb_variables,
        pipeline_state,
        not is_valid,
    )
    if is_valid and (step - 1) % 10 == 0:
      logging.info("Step %d: Loss = %.6f", step - 1, float(loss_val))


if __name__ == "__main__":
  app.run(main)
