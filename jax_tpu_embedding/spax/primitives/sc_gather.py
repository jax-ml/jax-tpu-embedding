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
"""Primitive sc_gather."""

import functools

import jax
from jax import core
import jax.extend as jex
from jax.extend.mlir import ir
from jax.extend.mlir.dialects import stablehlo as hlo
from jax.interpreters import ad
from jax.interpreters import mlir
from jax.interpreters import xla
import jax.numpy as jnp

sc_gather_p = jex.core.Primitive("sc_gather")

# HLO frontend attribute carrying the padding sentinel of `sc_gather` /
# `sc_scatter` indices, for a SparseCore compiler pass to translate into
# `gather_config` / `scatter_config.filter_index` (hardware pad skipping).
FILTER_INDEX_FRONTEND_ATTR = "_xla_sc_filter_index"


def sc_gather(
    operand: jax.Array,
    indices: jax.Array,
    *,
    pad_value: int | None = None,
) -> jax.Array:
  """Gather on SparseCore.

  Args:
    operand: `[vocab_size, dim]` table to gather rows from, or a `[vocab_size]`
      vector to gather elements from.
    indices: `[N]` (or `[N, 1]`) row indices into `operand`.
    pad_value: Optional sentinel index marking padding entries. When set, the
      lowered HLO gather carries the frontend attribute
      `_xla_sc_filter_index=<pad_value>` so a SparseCore compiler pass can skip
      padded indices in hardware. This is annotation only: until the compiler
      honours the attribute, callers must keep `indices` in bounds themselves.

  Returns:
    `[N, dim]` gathered rows, or `[N]` gathered elements for a 1D `operand`.
  """
  # `jnp.squeeze` without an axis does not support symbolic (polymorphic) dims,
  # so leave 1-D indices as-is.
  if indices.ndim != 1:
    indices = jnp.atleast_1d(jnp.squeeze(indices))
  return sc_gather_p.bind(operand, indices, pad_value=pad_value)


def set_filter_index_attr(op: ir.OpView, pad_value: int | None) -> None:
  """Attaches the `_xla_sc_filter_index` frontend attribute to `op` if set."""
  if pad_value is None:
    return
  op.attributes["mhlo.frontend_attributes"] = ir.DictAttr.get(
      {FILTER_INDEX_FRONTEND_ATTR: ir.StringAttr.get(str(int(pad_value)))}
  )


sc_gather_p.def_impl(functools.partial(xla.apply_primitive, sc_gather_p))


# Define the abstract eval function for the sc_gather primitive.
def _sc_gather_abstract_eval(
    operand: jnp.ndarray,
    indices: jnp.ndarray,
    *_,
    pad_value: int | None = None,
):
  """Abstract eval for sc_gather."""
  del pad_value
  if len(operand.shape) not in (1, 2):
    raise ValueError(
        f"operand must have rank 1 or 2 for sc_gather, got {operand.shape}"
    )
  if len(indices.shape) == 1:
    num_indices = indices.shape[0]
  elif len(indices.shape) == 2 and indices.shape[1] == 1:
    num_indices = indices.shape[0]
  else:
    raise ValueError(
        "indices must have rank 1 or rank 2 with trailing dim 1 for sc_gather,"
        f" got {indices.shape}"
    )
  return core.ShapedArray(
      (num_indices, *operand.shape[1:]),
      dtype=operand.dtype,
  )


sc_gather_p.def_abstract_eval(_sc_gather_abstract_eval)


# Define the mlir lowering rule for the sc_gather primitive.
def _sc_gather_lowering(
    unused_ctx,
    operand: ir.Value,
    indices: ir.Value,
    *,
    pad_value: int | None = None,
) -> list[ir.Value]:
  """Lowering for sc_gather."""
  operand_shape = ir.RankedTensorType(operand.type).shape
  gather_dnums = hlo.GatherDimensionNumbers.get(
      # operand dim 0 is sliced, dim 1 (if any) is carried through
      collapsed_slice_dims=[0],
      offset_dims=[1] if len(operand_shape) == 2 else [],
      start_index_map=[0],
      index_vector_dim=1,
      operand_batching_dims=[],
      start_indices_batching_dims=[],
  )
  slice_sizes = mlir.dense_int_array([1, *operand_shape[1:]])
  gather_result = hlo.GatherOp(
      operand,
      indices,
      gather_dnums,
      slice_sizes,
  )
  set_filter_index_attr(gather_result, pad_value)
  return list(gather_result.results)


mlir.register_lowering(
    sc_gather_p,
    _sc_gather_lowering,
)


def _sc_gather_jvp(primals, tangents, *, pad_value=None):
  operand, indices = primals
  g_operand, g_indices = tangents
  del g_indices  # indices are non-differentiable

  primal_out = sc_gather(operand, indices, pad_value=pad_value)
  if isinstance(g_operand, ad.Zero):
    return primal_out, ad.Zero(primal_out.aval)
  else:
    tangent_out = sc_gather(g_operand, indices, pad_value=pad_value)
    return primal_out, tangent_out


ad.primitive_jvps[sc_gather_p] = _sc_gather_jvp


def _sc_gather_transpose_rule(t, operand, indices, *, pad_value=None):
  """Transpose rule for sc_gather."""
  assert not ad.is_undefined_primal(indices)

  operand_aval = operand.aval

  if isinstance(t, ad.Zero):
    operand_t = ad.Zero(operand_aval)
  else:
    from jax_tpu_embedding.spax.primitives.sc_scatter import sc_scatter  # pylint: disable=g-import-not-at-top

    zeros = jnp.zeros(operand_aval.shape, dtype=t.dtype)
    operand_t = sc_scatter(zeros, indices, t, mode="add", pad_value=pad_value)

  return [operand_t, None]


ad.primitive_transposes[sc_gather_p] = _sc_gather_transpose_rule
