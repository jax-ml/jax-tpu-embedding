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
"""Primitive sc_all_to_all."""

import functools

import jax
from jax import core
import jax.extend as jex
from jax.extend.mlir import ir
from jax.extend.mlir.dialects import stablehlo as hlo
from jax.interpreters import mlir
from jax.interpreters import xla

_sc_all_to_all_p = jex.core.Primitive("sc_all_to_all")


def sc_all_to_all(
    operand: jax.Array,
    starts: jax.Array,
    limits: jax.Array,
    dst_offsets: jax.Array,
) -> jax.Array:
  """Dynamic all-to-all across devices on SparseCore.

  Args:
    operand: 1D or 2D local array of elements to exchange across devices.
    starts: 1D array of start indices for each slice in ``operand``.
    limits: 1D array of exclusive end indices for each slice in ``operand``.
    dst_offsets: 1D array of destination offsets for each slice.

  Returns:
    A local array with the same shape and dtype as ``operand`` holding received
    slices.
  """
  return _sc_all_to_all_p.bind(operand, starts, limits, dst_offsets)


_sc_all_to_all_p.def_impl(
    functools.partial(xla.apply_primitive, _sc_all_to_all_p)
)


# Define the abstract eval function for the sc_all_to_all primitive.
def _sc_all_to_all_abstract_eval(
    operand: core.ShapedArray,
    starts: core.ShapedArray,
    limits: core.ShapedArray,
    dst_offsets: core.ShapedArray,
) -> core.ShapedArray:
  """Abstract eval for sc_all_to_all."""
  if operand.ndim not in (1, 2):
    raise ValueError(
        f"operand must have rank 1 or 2 for sc_all_to_all, got {operand.shape}"
    )
  if starts.ndim != 1 or limits.ndim != 1 or dst_offsets.ndim != 1:
    raise ValueError(
        "starts, limits, and dst_offsets must be 1D for sc_all_to_all, got"
        f" {starts.shape}, {limits.shape}, {dst_offsets.shape}"
    )
  if not (starts.shape == limits.shape == dst_offsets.shape):
    raise ValueError(
        "starts, limits, and dst_offsets must have the same shape for"
        f" sc_all_to_all, got {starts.shape}, {limits.shape},"
        f" {dst_offsets.shape}"
    )
  return core.ShapedArray(operand.shape, operand.dtype)


_sc_all_to_all_p.def_abstract_eval(_sc_all_to_all_abstract_eval)


# Define the mlir lowering rule for the sc_all_to_all primitive.
def _sc_all_to_all_lowering(
    ctx: mlir.LoweringRuleContext,
    operand: ir.Value,
    starts: ir.Value,
    limits: ir.Value,
    dst_offsets: ir.Value,
) -> list[ir.Value]:
  """Lowering for sc_all_to_all."""
  out_aval = ctx.avals_out[0]
  out_type = mlir.aval_to_ir_type(ctx.module_context, out_aval)

  custom_call = hlo.CustomCallOp(
      [out_type],
      [operand, starts, limits, dst_offsets],
      call_target_name=ir.StringAttr.get("AllToAllDynamic"),
      api_version=ir.IntegerAttr.get(ir.IntegerType.get_signless(32), 1),
  )
  return list(custom_call.results)


mlir.register_lowering(
    _sc_all_to_all_p, _sc_all_to_all_lowering, platform="tpu"
)
