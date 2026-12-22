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
"""Primitive tpu_sparse_dense_matmul_csr_with_stats.

NOTE: This primitive is temporary. The FDO statistics will be returned by the
device input preprocessing once it is available, and this primitive will be
migrated to it.
"""

import functools
import json
from typing import Sequence

import jax
from jax import core
import jax.extend as jex
from jax.extend.mlir import ir
from jax.extend.mlir.dialects import stablehlo as hlo
from jax.interpreters import mlir
from jax.interpreters import xla
import jax.numpy as jnp
from jax_tpu_embedding.sparsecore.lib.core import constants
from jax_tpu_embedding.sparsecore.lib.core.primitives import sparse_dense_matmul_csr
from jax_tpu_embedding.sparsecore.lib.core.primitives import utils
import numpy as np

# Define the sparse dense matmul primitive that also returns FDO statistics and
# whether the device dropped the batch.
#
# It takes the same operands as the sparse dense matmul primitive and returns
# `[activations, max_ids, max_unique_ids, id_dropped]`. The last three results
# are int32 arrays that hold one HBM word per SparseCore of the device, i.e.
# `num_sc_per_device * hbm_word_size_in_4b` elements, and every element in a
# SparseCore's word holds the same value:
#
# * For the FDO statistics `max_ids` and `max_unique_ids`: the maximum, over the
#   partitions the SparseCore sends IDs to, of the number of IDs (or of unique
#   IDs) sent to that partition.
# * For `id_dropped`: 1 if the device dropped the batch because its IDs did not
#   fit in a buffer, and 0 otherwise. The device drops the batch on all
#   SparseCores at once: the activations are then zero and the FDO statistics
#   still hold the values of the dropped batch.
#
# The TPU compiler infers these outputs from the number of results. FDO
# statistic calculation and ID dropping must be enabled in the TPU compiler,
# otherwise compilation fails. With minibatching, the TPU compiler requires a
# single minibatch per step and checks it at runtime.
tpu_sparse_dense_matmul_csr_with_stats_primitive = jex.core.Primitive(
    "sparse_dense_matmul_csr_with_stats"
)
tpu_sparse_dense_matmul_csr_with_stats_primitive.multiple_results = True


# Define the impl function for the primitive.
tpu_sparse_dense_matmul_csr_with_stats_primitive.def_impl(
    functools.partial(
        xla.apply_primitive,
        tpu_sparse_dense_matmul_csr_with_stats_primitive,
    )
)


# Define the abstract eval function for the primitive.
def _tpu_sparse_dense_matmul_csr_with_stats_abstract_eval(
    lhs_row_pointers: core.ShapedArray,
    lhs_local_embedding_ids: core.ShapedArray,
    lhs_local_sample_ids: core.ShapedArray,
    lhs_gains: core.ShapedArray,
    num_minibatches_per_physical_sparse_core: core.ShapedArray,
    embedding_table: core.ShapedArray,
    *,
    device_batch_size: int,
    max_ids_per_partition: int,
    max_unique_ids_per_partition: int,
    num_sc_per_device: int,
    hbm_word_size_in_4b: int,
    sharding_strategy: int = 1,
    quantization_config: (
        sparse_dense_matmul_csr.QuantizationConfigProtocol | None
    ) = None,
    # NOMUTANTS -- unused param for abstract eval.
    enable_minibatching: bool = False,
    table_name: str | None = None,
    minibatching_mode: str = "disabled",
) -> list[core.ShapedArray]:
  """Abstract eval for sdmm_csr with FDO statistics and ID dropped."""

  del enable_minibatching, table_name

  utils.validate_minibatching_mode(minibatching_mode)

  if num_sc_per_device <= 0:
    raise ValueError(
        f"`num_sc_per_device` must be positive, got {num_sc_per_device}."
    )
  if hbm_word_size_in_4b <= 0:
    raise ValueError(
        f"`hbm_word_size_in_4b` must be positive, got {hbm_word_size_in_4b}."
    )

  embedding_dim = utils.get_embedding_dim(embedding_table)
  utils.validate_abstract_eval_params(
      lhs_row_pointers,
      lhs_local_embedding_ids,
      lhs_local_sample_ids,
      lhs_gains,
      num_minibatches_per_physical_sparse_core,
      embedding_table,
      activations_grad=core.ShapedArray(
          (device_batch_size, embedding_dim), np.float32
      ),  # Not used in the forward pass.
      max_ids_per_partition=max_ids_per_partition,
      max_unique_ids_per_partition=max_unique_ids_per_partition,
      computation_name="fwd-pass",  # Not used in the forward pass.
      sharding_strategy=sharding_strategy,
      allowed_embedding_table_dtypes=(np.float32, jnp.bfloat16),
  )

  if quantization_config is not None:
    if not isinstance(
        quantization_config, sparse_dense_matmul_csr.QuantizationConfigProtocol
    ):
      raise ValueError(
          f"Unsupported quantization_config: {quantization_config!r}"
      )
    quantization_config.validate_table(embedding_dim)

  if embedding_table.dtype == jnp.bfloat16:
    if len(embedding_table.shape) == 1:
      raise ValueError(
          "1D embedding tables are not supported for bfloat16 embeddings."
      )
    if embedding_dim % 16 != 0:
      raise ValueError(
          "bfloat16 embedding tables require feature width to be a multiple of"
          f" 16, got {embedding_dim}."
      )
    if quantization_config is not None:
      raise ValueError(
          "Quantization is not supported for bfloat16 embedding tables."
      )

  shape = (
      (device_batch_size, embedding_dim)
      if len(embedding_table.shape) > 1
      else (device_batch_size,)
  )
  activations = core.ShapedArray(shape, dtype=embedding_table.dtype)
  # Each FDO statistic holds one HBM word per SparseCore of the device.
  fdo_statistic = core.ShapedArray(
      (num_sc_per_device * hbm_word_size_in_4b,), dtype=jnp.int32
  )
  # The ID dropped output has the same layout as an FDO statistic.
  return [activations, fdo_statistic, fdo_statistic, fdo_statistic]


tpu_sparse_dense_matmul_csr_with_stats_primitive.def_abstract_eval(
    _tpu_sparse_dense_matmul_csr_with_stats_abstract_eval
)


# Define the mlir lowering rule for the primitive.
def _tpu_sparse_dense_matmul_csr_with_stats_lowering(
    ctx: mlir.LoweringRuleContext,
    lhs_row_pointers: ir.BlockArgument,
    lhs_local_embedding_ids: ir.BlockArgument,
    lhs_local_sample_ids: ir.BlockArgument,
    lhs_gains: ir.BlockArgument,
    num_minibatches_per_physical_sparse_core: ir.BlockArgument,
    embedding_table: ir.BlockArgument,
    *,
    device_batch_size: int,
    max_ids_per_partition: int,
    max_unique_ids_per_partition: int,
    num_sc_per_device: int,
    hbm_word_size_in_4b: int,
    sharding_strategy: int = 1,
    quantization_config: (
        sparse_dense_matmul_csr.QuantizationConfigProtocol | None
    ) = None,
    enable_minibatching: bool = False,
    table_name: str | None = None,
    minibatching_mode: str = "disabled",
) -> Sequence[ir.Value]:
  """Lowering for tpu_sparse_dense_matmul_csr_with_stats."""
  # The FDO statistics and ID dropped outputs are already in `ctx.avals_out`.
  del num_sc_per_device, hbm_word_size_in_4b

  activations_aval = ctx.avals_out[0]
  constant_op = mlir.ir_constant(np.zeros((), dtype=activations_aval.dtype))
  embedding_table_type = ir.RankedTensorType(embedding_table.type)
  if embedding_table_type.rank > 1:
    activation_init = hlo.broadcast(
        constant_op,
        mlir.dense_int_array([
            device_batch_size,
            embedding_table_type.get_dim_size(1),
        ]),
    )
  else:
    activation_init = hlo.broadcast(
        constant_op,
        mlir.dense_int_array([
            device_batch_size,
        ]),
    )

  sdmm_csr_config = {
      "max_ids_per_partition": max_ids_per_partition,
      "max_unique_ids_per_partition": max_unique_ids_per_partition,
      "sharding_strategy": sharding_strategy,
      "pad_value": constants.PADDING_VALUE,
  }
  # Add quantization params only when enabled
  if quantization_config is not None:
    sdmm_csr_config = {
        **sdmm_csr_config,
        "quantization_config": quantization_config.to_backend_config(),
    }
  if table_name is not None:
    sdmm_csr_config = {**sdmm_csr_config, "table_name": table_name}
  backend_config = json.dumps({
      "sparse_dense_matmul_config": sdmm_csr_config,
      "device_type": "DEVICE_TYPE_SPARSECORE",
  })
  operands = (
      [
          lhs_row_pointers,
          lhs_local_embedding_ids,
          lhs_local_sample_ids,
          lhs_gains,
      ]
      + (
          [num_minibatches_per_physical_sparse_core]
          if enable_minibatching
          else []
      )
      + [
          embedding_table,
          activation_init,
      ]
  )

  if enable_minibatching:  # Buffer contains minibatches
    call_target = "SparseDenseMatmulWithMinibatchingOp"
  else:  # Buffer contains per SC buffer
    call_target = "SparseDenseMatmulOp"

  # The TPU compiler infers the FDO statistics and ID dropped outputs from the
  # number of results.
  results = jax.ffi.ffi_lowering(
      call_target,
      result_types=[
          mlir.aval_to_ir_type(ctx.module_context, aval)
          for aval in ctx.avals_out
      ],
      extra_attributes={
          "mhlo.frontend_attributes": ir.DictAttr.get(
              {"_xla_minibatching_mode": ir.StringAttr.get(minibatching_mode)}
          )
      },
      api_version=1,
      backend_config=backend_config,
      skip_ffi_layout_processing=True,
  )(ctx, *operands)
  return utils.to_value_sequence(results)


mlir.register_lowering(
    tpu_sparse_dense_matmul_csr_with_stats_primitive,
    _tpu_sparse_dense_matmul_csr_with_stats_lowering,
)
