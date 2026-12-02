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
"""Bounded dynamic shape abstraction for JAX.

Defines BoundedShapedArray and its MLIR type handler for emitting bounded
dynamic shapes in StableHLO, e.g. `tensor<?xi32, #stablehlo.bounds<16>>` for
rank 1 and `tensor<?x8xf32, #stablehlo.bounds<16, ?>>` for rank 2. The dynamic
dimension is always dimension 0.
"""

import dataclasses
from typing import Any, override
import jax
from jax import core
from jax.extend.mlir import ir
from jax.interpreters import mlir
import jax.numpy as jnp


class BoundedShapedArray(core.ShapedArray):
  """Abstract value for an array whose leading dimension is bounded dynamic.

  Supports rank 1 and rank 2. The dynamic dimension is always dimension 0;
  trailing dimensions are static, matching XLA's TPU bounded dynamism
  constraint that only dimension 0 may be bounded dynamic.

  Attributes:
    shape: The physical upper-bound shape, e.g. `(bound,)` or `(bound, D)`.
    dtype: The element dtype.
    bound: The integer upper bound of dimension 0.
  """

  _MAX_RANK = 2

  __slots__ = ["bound"]
  bound: int

  def __new__(
      cls,
      shape: tuple[int, ...] | int,
      dtype: Any,
      bound: int | tuple[int, ...] | None = None,
      bounds: int | tuple[int, ...] | None = None,
      weak_type: bool = False,
      **kwargs: Any,
  ):
    if isinstance(shape, int):
      shape = (shape,)
    if not 1 <= len(shape) <= cls._MAX_RANK:
      raise ValueError(
          "BoundedShapedArray supports rank 1 and rank 2 shapes, got rank"
          f" {len(shape)}: {shape}"
      )
    base = core.ShapedArray(shape, dtype, weak_type=weak_type, **kwargs)
    obj = object.__new__(cls)
    object.__setattr__(obj, "shape", base.shape)
    object.__setattr__(obj, "dtype", base.dtype)
    object.__setattr__(obj, "weak_type", base.weak_type)
    object.__setattr__(obj, "sharding", base.sharding)
    object.__setattr__(obj, "manual_axis_type", base.manual_axis_type)
    object.__setattr__(obj, "memory_space", base.memory_space)
    object.__setattr__(obj, "layout", base.layout)
    object.__setattr__(obj, "_stripped_weak_type", None)
    effective_bound = bound if bound is not None else bounds
    if effective_bound is None:
      b = base.shape[0]
    elif isinstance(effective_bound, (tuple, list)):
      # A per-dimension spec is accepted, but only dim 0 may be bounded;
      # trailing entries must be None (static) or equal the static size.
      for i, trailing in enumerate(effective_bound[1:], start=1):
        if trailing is not None and int(trailing) != base.shape[i]:
          raise ValueError(
              "BoundedShapedArray only supports bounded dynamism on dimension"
              f" 0; got bound {trailing} on dimension {i} of shape"
              f" {base.shape}"
          )
      b = int(effective_bound[0])
    else:
      b = int(effective_bound)
    if b != base.shape[0]:
      raise ValueError(
          f"bound ({b}) must equal the padded size of dimension 0"
          f" ({base.shape[0]}) in shape {base.shape}"
      )
    object.__setattr__(obj, "bound", b)
    return obj

  @property
  def bounds(self) -> tuple[int | None, ...]:
    """Per-dimension bounds: the dim-0 bound, then None for static dims."""
    return (self.bound,) + (None,) * (len(self.shape) - 1)

  @override
  def __repr__(self) -> str:
    return f"BoundedShapedArray({self.shape}, {self.dtype}, bound={self.bound})"

  def __eq__(self, other: Any) -> bool:
    return (
        isinstance(other, BoundedShapedArray)
        and self.shape == other.shape
        and self.dtype == other.dtype
        and self.bound == other.bound
    )

  def __hash__(self) -> int:
    return hash((self.shape, self.dtype, self.bound))


def _bounded_array_ir_types(aval: BoundedShapedArray) -> ir.Type:
  """Lowers to `tensor<?x...xT, #stablehlo.bounds<L, ?...>>` (dim 0 dynamic)."""
  dyn_size = ir.ShapedType.get_dynamic_size()
  ir_shape = [dyn_size, *aval.shape[1:]]
  # One bounds entry per dimension; `?` marks a statically-sized dimension.
  bounds_spec = ", ".join([str(aval.bound), *["?"] * (len(aval.shape) - 1)])
  encoding = ir.Attribute.parse(f"#stablehlo.bounds<{bounds_spec}>")
  return ir.RankedTensorType.get(
      ir_shape, mlir.dtype_to_ir_type(aval.dtype), encoding=encoding
  )


mlir.ir_type_handlers[BoundedShapedArray] = _bounded_array_ir_types


@dataclasses.dataclass(frozen=True)
class BoundedArray:
  """Represents an array with a bounded dynamic size along dimension 0.

  The buffer may be rank 1 or rank 2; only dimension 0 is dynamic. For a rank-2
  buffer of shape `(max_bound, D)`, `valid_size` counts valid *rows*.

  Attributes:
    buffer: The underlying physical device buffer padded to `max_bound` along
      dimension 0.
    valid_size: A scalar integer holding the runtime size S of dimension 0
      (where S <= max_bound).
  """

  buffer: jax.Array
  valid_size: jax.Array

  @property
  def max_bound(self) -> int:
    """The padded (upper-bound) size of dimension 0."""
    return self.buffer.shape[0]

  @property
  def shape(self) -> tuple[int, ...]:
    """The padded shape of the underlying buffer."""
    return self.buffer.shape

  @property
  def dtype(self) -> jnp.dtype:
    """The element dtype of the underlying buffer."""
    return self.buffer.dtype

  def valid_slice(self) -> jax.Array:
    """Extracts only the valid leading S entries along dimension 0."""
    return self.buffer[: self.valid_size]

  def __getitem__(self, item: Any) -> jax.Array:
    return self.buffer[item]


# Register BoundedArray as a JAX PyTree node
jax.tree_util.register_pytree_node(
    BoundedArray,
    lambda b: ((b.buffer, b.valid_size), None),
    lambda _, children: BoundedArray(children[0], children[1]),
)
