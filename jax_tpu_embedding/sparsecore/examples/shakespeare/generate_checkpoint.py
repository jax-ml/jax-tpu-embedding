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
"""Generates a deterministic Shakespeare NNX checkpoint on CPU for testing.

Simulates a multi-device TPU topology on CPU using `jax_num_cpu_devices` and
resolves SparseCore hardware metadata via `jax.sharding.AbstractMesh`.
"""

from collections.abc import Sequence

from absl import app
from absl import flags
from absl import logging
from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
from jax_tpu_embedding.sparsecore.examples.models.shakespeare import config as shakespeare_config
from jax_tpu_embedding.sparsecore.examples.models.shakespeare import flax_nnx_model as shakespeare_model
from jax_tpu_embedding.sparsecore.lib.flax.nnx import checkpoint_utils
from jax_tpu_embedding.sparsecore.lib.flax.nnx import embed
from jax_tpu_embedding.sparsecore.utils import utils
import numpy as np
import optax
import orbax.checkpoint as ocp

_OUTPUT_CHECKPOINT = flags.DEFINE_string(
    'output_checkpoint',
    default=None,
    help='Directory where the generated Orbax checkpoint is written.',
    required=True,
)
_NUM_DEVICES = flags.DEFINE_integer(
    'num_devices',
    default=8,
    help='Number of simulated devices in the source topology.',
    lower_bound=1,
)
_DEVICE_KIND = flags.DEFINE_string(
    'device_kind',
    default='TPU_v5',
    help='Target TPU device kind (underscores replaced with spaces).',
)
_STEP = flags.DEFINE_integer(
    'step',
    default=1000,
    help='Checkpoint step number to write.',
    lower_bound=0,
)


def _resolve_tpu_sc_info(device_kind: str) -> tuple[int, int, int]:
  """Resolves SparseCore parameters for `device_kind` via AbstractMesh."""
  abstract_device = jax.sharding.AbstractDevice(
      device_kind=device_kind, num_cores=1, platform='tpu'
  )
  with jax.sharding.use_abstract_mesh(
      jax.sharding.AbstractMesh((), (), abstract_device=abstract_device)
  ):
    return (
        utils.num_sparsecores_per_device(),
        utils.sparsecore_simd_width(),
        utils.hbm_word_size_in_4b(),
    )


def generate_checkpoint(
    output_checkpoint: str,
    num_devices: int,
    device_kind: str,
    step: int,
) -> None:
  """Generates and saves a deterministic Shakespeare NNX checkpoint on CPU."""
  jax.config.update('jax_platforms', 'cpu')
  jax.config.update('jax_num_cpu_devices', num_devices)

  normalized_device_kind = device_kind.replace('_', ' ')
  num_sc_per_device, sc_simd_width, hbm_word_size_in_4b = _resolve_tpu_sc_info(
      normalized_device_kind
  )

  global_devices = jax.devices()
  local_devices = jax.local_devices()
  global_batch_size = 256
  config = shakespeare_config.Config(
      global_devices=global_devices,
      local_devices=local_devices,
      num_global_devices=len(global_devices),
      num_local_devices=len(local_devices),
      num_sc_per_device=num_sc_per_device,
      sc_simd_width=sc_simd_width,
      hbm_word_size_in_4b=hbm_word_size_in_4b,
      num_processes=1,
      process_id=0,
      sharding_axis='device',
      vocab_size=2048,
      global_batch_size=global_batch_size,
      local_batch_size=global_batch_size,
      device_batch_size=global_batch_size // len(global_devices),
      seq_len=16,
      embedding_size=8,
      learning_rate=0.005,
      num_steps=1,
      log_frequency=1,
      loss_reset_frequency=1,
      enable_minibatching=False,
  )

  mesh = Mesh(
      np.array(config.global_devices), axis_names=[config.sharding_axis]
  )
  feature_specs = shakespeare_config.create_feature_specs(config)
  model = shakespeare_model.Model(
      feature_specs=feature_specs,
      global_batch_size=config.global_batch_size,
      vocab_size=config.vocab_size,
      seq_len=config.seq_len,
      embedding_size=config.embedding_size,
      enable_minibatching=config.enable_minibatching,
      mesh=mesh,
      feature_name=config.feature_name,
      sharding_axis=config.sharding_axis,
      num_sc_per_device=num_sc_per_device,
  )
  optimizer = embed.PartitionedOptimizer(
      model, optax.adam(learning_rate=config.learning_rate)
  )

  replicated_sharding = jax.sharding.NamedSharding(
      mesh, jax.sharding.PartitionSpec()
  )

  # Populate Adam optimizer slots with deterministic non-zero values (strictly
  # positive for second moments) so resharding bugs in slot state are not
  # masked by all-zero tensors.
  def _key_name(key_entry: jax.tree_util.KeyEntry) -> object:
    if isinstance(key_entry, jax.tree_util.DictKey):
      return key_entry.key
    if isinstance(key_entry, jax.tree_util.GetAttrKey):
      return key_entry.name
    return None

  def _init_slot(
      path: jax.tree_util.KeyPath, x: jax.Array, key: jax.Array
  ) -> jax.Array:
    target_sharding = (
        x.sharding
        if isinstance(x.sharding, jax.sharding.NamedSharding)
        else replicated_sharding
    )
    path_keys = {_key_name(p) for p in path}
    if jnp.issubdtype(x.dtype, jnp.integer):
      val = jnp.full(x.shape, step, dtype=x.dtype)
    elif 'velocity' in path_keys or 'nu' in path_keys:
      val = jax.random.uniform(
          key, x.shape, dtype=x.dtype, minval=0.01, maxval=1.0
      )
    elif 'momentum' in path_keys or 'mu' in path_keys:
      val = jax.random.normal(key, x.shape, dtype=x.dtype)
    else:
      val = x
    return jax.device_put(val, target_sharding)

  def _place_on_mesh(obj: nnx.Module | nnx.Optimizer, seed: int) -> None:
    state = nnx.state(obj)
    leaves_with_path, treedef = jax.tree_util.tree_flatten_with_path(state)
    keys = jax.random.split(jax.random.key(seed), len(leaves_with_path))
    updated_leaves = [
        _init_slot(path, leaf, key)
        for (path, leaf), key in zip(leaves_with_path, keys, strict=True)
    ]
    nnx.update(obj, treedef.unflatten(updated_leaves))

  _place_on_mesh(model, seed=100)
  _place_on_mesh(optimizer, seed=200)

  cp_manager = checkpoint_utils.create_checkpoint_manager(
      cp_path=output_checkpoint,
      cp_options=ocp.CheckpointManagerOptions(max_to_keep=1),
  )
  checkpoint_utils.save_checkpoint(
      cp_manager=cp_manager,
      step=step,
      model=model,
      optimizer=optimizer,
      feature_specs=feature_specs,
      num_global_devices=config.num_global_devices,
      num_sc_per_device=num_sc_per_device,
  )
  cp_manager.wait_until_finished()
  logging.info(
      'Generated %d-device (%s, %d SC/device) checkpoint at %s (step %d).',
      num_devices,
      normalized_device_kind,
      num_sc_per_device,
      output_checkpoint,
      step,
  )


def main(argv: Sequence[str]) -> None:
  if len(argv) > 1:
    raise app.UsageError(f'Too many command-line arguments: {argv[1:]}')
  generate_checkpoint(
      output_checkpoint=_OUTPUT_CHECKPOINT.value,
      num_devices=_NUM_DEVICES.value,
      device_kind=_DEVICE_KIND.value,
      step=_STEP.value,
  )


if __name__ == '__main__':
  app.run(main)
