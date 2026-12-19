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
"""Primitive sc_scatter."""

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
from jax_tpu_embedding.spax.primitives.sc_gather import sc_gather
from jax_tpu_embedding.spax.primitives.sc_gather import set_filter_index_attr

sc_scatter_p = jex.core.Primitive("sc_scatter")


def sc_scatter(
    operand: jax.Array,
    indices: jax.Array,
    updates: jax.Array,
    mode: str = "add",
    *,
    indices_are_sorted: bool = False,
    unique_indices: bool = False,
    pad_value: int | None = None,
) -> jax.Array:
  """Scatter on SparseCore.

  Args:
    operand: The array to be scattered into.
    indices: The indices where updates are applied.
    updates: The updates to apply.
    mode: Scatter reduction mode: ``"add"`` (default) adds updates to existing
      values; ``"overwrite"`` replaces existing values with updates. Autodiff
      with ``"overwrite"`` requires ``unique_indices=True``.
    indices_are_sorted: Whether indices are sorted.
    unique_indices: Whether indices are known to be unique (e.g. univalent
      scatter-overwrite), letting the compiler skip conflict handling.
    pad_value: Optional sentinel index marking padding entries. When set, the
      lowered HLO scatter attaches a padding-sentinel frontend attribute as a
      hint for SparseCore hardware filtering. Support is backend-dependent;
      non-padded ``indices`` (and all ``indices`` on backends that do not honor
      the attribute) must be in bounds.

  Returns:
    The operand array with updates applied.
  """
  if mode not in ["add", "overwrite"]:
    raise ValueError(f"Unsupported mode: {mode}. Must be 'add' or 'overwrite'.")
  # `jnp.squeeze` without an axis does not support symbolic (polymorphic) dims,
  # so leave 1-D indices as-is.
  if indices.ndim != 1:
    indices = jnp.atleast_1d(jnp.squeeze(indices))
  return sc_scatter_p.bind(
      operand,
      indices,
      updates,
      mode=mode,
      indices_are_sorted=indices_are_sorted,
      unique_indices=unique_indices,
      pad_value=pad_value,
  )


sc_scatter_p.def_impl(functools.partial(xla.apply_primitive, sc_scatter_p))


# Define the abstract eval function for the sc_scatter primitive.
def _sc_scatter_abstract_eval(
    operand: jnp.ndarray,
    indices: jnp.ndarray,
    updates: jnp.ndarray,
    *_,
    mode: str = "add",
    indices_are_sorted: bool = False,
    unique_indices: bool = False,
    pad_value: int | None = None,
):
  """Abstract eval for sc_scatter."""
  del mode, indices_are_sorted, unique_indices, pad_value  # Unused.
  if len(operand.shape) not in (1, 2):
    raise ValueError(
        f"operand must have rank 1 or 2 for sc_scatter, got {operand.shape}"
    )
  if len(indices.shape) == 1:
    pass
  elif len(indices.shape) == 2 and indices.shape[1] == 1:
    pass
  elif (
      len(indices.shape) == 3
      and indices.shape[1] == 1
      and indices.shape[2] == 1
  ):
    pass
  else:
    raise ValueError(
        "indices must have rank 1, 2, or 3 with trailing dims 1 for"
        f" sc_scatter, got {indices.shape}"
    )

  # Validate updates shape
  if len(operand.shape) == 1:
    if len(updates.shape) != 1:
      raise ValueError(
          f"updates must be 1D for 1D operand, got {updates.shape}"
      )
    if updates.shape[0] != indices.shape[0]:
      raise ValueError(
          f"updates shape[0] ({updates.shape[0]}) must match indices shape[0]"
          f" ({indices.shape[0]})"
      )
  else:  # operand.shape is 2D
    if len(updates.shape) != 2:
      raise ValueError(
          f"updates must be 2D for 2D operand, got {updates.shape}"
      )
    if updates.shape[0] != indices.shape[0]:
      raise ValueError(
          f"updates shape[0] ({updates.shape[0]}) must match indices shape[0]"
          f" ({indices.shape[0]})"
      )
    if updates.shape[1] != operand.shape[1]:
      raise ValueError(
          f"updates shape[1] ({updates.shape[1]}) must match operand shape[1]"
          f" ({operand.shape[1]})"
      )

  return core.ShapedArray(
      operand.shape,
      dtype=operand.dtype,
  )


sc_scatter_p.def_abstract_eval(_sc_scatter_abstract_eval)


# Define the mlir lowering rule for the sc_scatter primitive.
def _sc_scatter_lowering(
    ctx,
    operand: ir.Value,
    indices: ir.Value,
    updates: ir.Value,
    *,
    mode: str = "add",
    indices_are_sorted: bool = False,
    unique_indices: bool = False,
    pad_value: int | None = None,
) -> list[ir.Value]:
  """Lowering for sc_scatter."""
  result_type = mlir.aval_to_ir_type(ctx.module_context, ctx.avals_out[0])

  operand_aval = ctx.avals_in[0]
  operand_rank = operand_aval.ndim

  if operand_rank == 1:
    update_window_dims = []
  elif operand_rank == 2:
    update_window_dims = [1]
  else:
    raise ValueError(f"Unsupported operand rank: {operand_rank}")

  scatter_dnums = hlo.ScatterDimensionNumbers.get(
      update_window_dims=update_window_dims,
      inserted_window_dims=[0],
      input_batching_dims=[],
      scatter_indices_batching_dims=[],
      scattered_dims_to_operand_dims=[0],
      index_vector_dim=1,
  )
  scatter_result = hlo.ScatterOp(
      [result_type],
      [operand],
      indices,
      [updates],
      scatter_dnums,
      indices_are_sorted=ir.BoolAttr.get(indices_are_sorted),
      unique_indices=ir.BoolAttr.get(unique_indices),
  )
  set_filter_index_attr(scatter_result, pad_value)
  element_type = ir.RankedTensorType(operand.type).element_type
  tensor_scalar_type = ir.RankedTensorType.get([], element_type)
  # The block takes two arguments: (current_value, update_value)
  update_block = scatter_result.update_computation.blocks.append(
      tensor_scalar_type, tensor_scalar_type
  )
  with ir.InsertionPoint(update_block):
    if mode == "add":
      add_op = hlo.AddOp(update_block.arguments[0], update_block.arguments[1])
      hlo.return_([add_op.result])
    elif mode == "overwrite":
      hlo.return_([update_block.arguments[1]])

  return list(scatter_result.results)


mlir.register_lowering(
    sc_scatter_p,
    _sc_scatter_lowering,
)


def _sc_scatter_jvp(
    primals,
    tangents,
    *,
    mode: str = "add",
    indices_are_sorted: bool = False,
    unique_indices: bool = False,
    pad_value: int | None = None,
):
  """JVP rule for sc_scatter."""
  operand, indices, updates = primals
  g_operand, g_indices, g_updates = tangents
  del g_indices

  primal_out = sc_scatter(
      operand,
      indices,
      updates,
      mode=mode,
      indices_are_sorted=indices_are_sorted,
      unique_indices=unique_indices,
      pad_value=pad_value,
  )

  if isinstance(g_operand, ad.Zero) and isinstance(g_updates, ad.Zero):
    return primal_out, ad.Zero(primal_out.aval)

  if mode == "overwrite" and not unique_indices:
    raise NotImplementedError(
        "Autodiff for sc_scatter with mode='overwrite' requires"
        " unique_indices=True."
    )

  if mode == "add" and isinstance(g_updates, ad.Zero):
    return primal_out, g_operand

  g_operand_val = ad.instantiate_zeros(g_operand)
  g_updates_val = ad.instantiate_zeros(g_updates)
  tangent_out = sc_scatter(
      g_operand_val,
      indices,
      g_updates_val,
      mode=mode,
      indices_are_sorted=indices_are_sorted,
      unique_indices=unique_indices,
      pad_value=pad_value,
  )
  return primal_out, tangent_out


ad.primitive_jvps[sc_scatter_p] = _sc_scatter_jvp


def _sc_scatter_transpose_rule(
    t,
    operand,
    indices,
    updates,
    *,
    mode: str = "add",
    indices_are_sorted: bool = False,
    unique_indices: bool = False,
    pad_value: int | None = None,
):
  """Transpose rule for sc_scatter."""
  assert not ad.is_undefined_primal(indices)

  if mode == "overwrite" and not unique_indices:
    raise NotImplementedError(
        "Transpose for sc_scatter with mode='overwrite' requires"
        " unique_indices=True."
    )

  if isinstance(t, ad.Zero):
    operand_t = (
        ad.Zero(operand.aval) if ad.is_undefined_primal(operand) else None
    )
    updates_t = (
        ad.Zero(updates.aval) if ad.is_undefined_primal(updates) else None
    )
    return [operand_t, None, updates_t]

  operand_t = None
  if ad.is_undefined_primal(operand):
    if mode == "overwrite":
      updates_shape = (
          updates.aval.shape
          if ad.is_undefined_primal(updates)
          else updates.shape
      )
      operand_t = sc_scatter(
          t,
          indices,
          jnp.zeros(updates_shape, dtype=t.dtype),
          mode="overwrite",
          indices_are_sorted=indices_are_sorted,
          unique_indices=True,
          pad_value=pad_value,
      )
    else:
      operand_t = t

  updates_t = (
      sc_gather(t, indices, pad_value=pad_value)
      if ad.is_undefined_primal(updates)
      else None
  )
  return [operand_t, None, updates_t]


ad.primitive_transposes[sc_scatter_p] = _sc_scatter_transpose_rule
