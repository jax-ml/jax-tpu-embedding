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
"""Autopipelining decorator.

This decorator is used to automatically transform a train step function to use
SparseCore pipelining.

Example:

```python
@auto_pipelining.auto_pipelining
def train_step(carry: Carry, ...) -> tuple[Carry, ...]:
  ...
  return new_carry, ...
```

With the decorator, the `train_step` function will be transformed to take
pipelining state as the first argument, before the carry. It also returns a new
pipelining state as the first return value.

```python
def train_step(state: EmbeddingPipeliningState, carry: Carry, ...) ->
    tuple[EmbeddingPipeliningState, Carry, ...]:
  ...
  return new_pipelining_state, new_carry, ...
```

**Notice** that we expect that the train step function returns multiple values,
with carry as the first value. We don't support the train_step that only returns
the carry. This is because the carry may be defined as a NamedTuple. We can not
diferentiate a single carry result, vs multiple results.


# Carry

The training function should take carry as the first argument, and return a new
carry as the first return value.

The carry should include all the training states. Specifically, embedding tables
should be part of carry.

Usually, the carry should be donated to the train step function in each step.
And the function should return a new updated carry with exactly the same
structure. There's usually only one carry instance at one time.

On the other hand, args should be the "data" fed into each train step. It
should be ok for the pipelining system to keep them for up to three steps.

A typical training loop looks like this:

```
carry = init_carry()
for (data1, data2) in dataset:
  carry, loss, metrics = train_step(carry, data1, data2)
```

With pipelining, the training loop should be modified to pass pipelining state:

```
carry = init_carry()
state = auto_pipelining.init_state()
for (data1, data2) in dataset:
  state, (carry, loss, metrics) = train_step(state, carry, data1, data2)
```

This carry assumption may be avoidable, but it greatly simplifies the
implementation and use of auto-pipelining system:

1. Training data and training state are naturally separated. We know what part
of the input should be reused across steps, and what part is step specific.

2. For all training state arrays, we can easily map them from inputs to the
outputs. This helps create a "no-op" training step. This is useful for the first
and last few steps, where we only run part of the SparseCore forward, dense,
or the SparseCore backward.


# Limitations on embedding lookups and updates

1. There should be only one embedding lookup and embedding update for each
embedding table.

2. The embedding lookups and updates should not be wrapped in any ops, e.g.
`jax.lax.cond`, or nested `jax.jit`.

3. Each embedding lookup and update shard_map should not contain other
operations.

4. Embedding table should be the last argument to lookup and update shard_map.

The easiest way to comply to these limitations is to use our Flax API.
"""

from __future__ import annotations

import dataclasses
import functools
import logging
import os
from typing import Any, Callable, Concatenate, Generic, NamedTuple, ParamSpec, TypeVar, cast, overload

from etils import epath
import jax
import jax.extend as jex
from jax_tpu_embedding.sparsecore.lib.auto_pipelining import decompose


def dump_jaxpr(jaxpr: jex.core.ClosedJaxpr | jex.core.Jaxpr, name: str) -> None:
  """Dumps a Jaxpr to a file, if the TEST_UNDECLARED_OUTPUTS_DIR is set."""
  dirname = os.environ.get('TEST_UNDECLARED_OUTPUTS_DIR')
  if not dirname:
    return
  dump_path = os.fspath(epath.Path(dirname) / f'jaxpr_{name}.txt')

  logging.info('Writing %s Jaxpr to %s', name, dump_path)

  with open(dump_path, 'w') as f:
    f.write(jaxpr.pretty_print(source_info=True))


class EmbeddingPipeliningState(NamedTuple):
  activations_1: list[jax.Array] | None = None
  args_1: tuple[object, ...] | None = None
  updates_0: list[jax.Array] | None = None


_CarryT = TypeVar('_CarryT')
_ResultT = TypeVar('_ResultT')
FunctionArgs = ParamSpec('FunctionArgs')
FunctionResults = TypeVar('FunctionResults')


TrainStepFunc = Callable[
    Concatenate[EmbeddingPipeliningState, FunctionArgs],
    tuple[EmbeddingPipeliningState, FunctionResults],
]
FinalizeFunc = Callable[
    [EmbeddingPipeliningState, object],
    tuple[EmbeddingPipeliningState, FunctionResults],
]


@dataclasses.dataclass
class PipeliningFunction(Generic[FunctionArgs, FunctionResults]):
  """Wrapper class that encapsulates the pipelined train step and finalize call."""
  train_step_func: TrainStepFunc[FunctionArgs, FunctionResults]
  finalize: FinalizeFunc[FunctionResults]

  def __call__(
      self,
      state: EmbeddingPipeliningState,
      *args: FunctionArgs.args,
      **kwargs: FunctionArgs.kwargs,
  ) -> tuple[EmbeddingPipeliningState, FunctionResults]:
    return self.train_step_func(state, *args, **kwargs)


def init_state() -> EmbeddingPipeliningState:
  """Initializes the EmbeddingPipeliningState."""
  return EmbeddingPipeliningState()


def _run(
    runner: decompose.FunctionRunner,
    state: EmbeddingPipeliningState,
    carry: _CarryT,
    args_2: tuple[object, ...] | None,
):
  """Runs one step of the pipelined training loop."""
  if args_2 is not None:
    if state.updates_0 is not None:
      # Run combined update and lookup (SparseCore backward then forward).
      activations_2, carry = runner.embedding_update_lookup(
          state.updates_0, carry, *args_2
      )
    else:
      # Run lookup only (SparseCore forward).
      activations_2 = runner.embedding_lookup(carry, *args_2)
  else:
    activations_2 = None
    if state.updates_0 is not None:
      # Run update only (SparseCore backward).
      carry = runner.embedding_update(state.updates_0, carry)

  if state.args_1 is not None and state.activations_1 is not None:
    # Run dense layer.
    updates_1, carry, *func_results = runner.dense(
        state.activations_1, carry, *state.args_1
    )
  else:
    # No dense computation needed, create empty results.
    updates_1 = None
    _, *func_results = runner.none_result()

  # Prepare data for the next step.
  next_state = EmbeddingPipeliningState(
      activations_1=activations_2,
      # During finalization, args_2 is None. Keep the last args_1 for tracing
      # This can be removed if we move to one program setting.
      args_1=args_2 or state.args_1,
      updates_0=updates_1,
  )

  return next_state, (
      carry,
      *func_results,
  )


def finalize_pipelining(
    fn: PipeliningFunction[FunctionArgs, tuple[_CarryT, *tuple[_ResultT, ...]]],
    state: EmbeddingPipeliningState,
    carry: _CarryT,
) -> tuple[EmbeddingPipeliningState, tuple[_CarryT, *tuple[_ResultT, ...]]]:
  """Finalizes the pipelining run."""
  assert isinstance(
      fn, PipeliningFunction
  ), 'The function is not auto-pipelining wrapped.'
  state, (carry, *res) = fn.finalize(state, carry)
  state, (carry, *_) = fn.finalize(state, carry)
  return state, (carry, *res)


# Direct wrapper form: auto_pipelining(fn, out_shardings=...).
@overload
def auto_pipelining(
    fn: Callable[FunctionArgs, FunctionResults],
    out_shardings: tuple[Any, ...],
    static_argnums: tuple[int, ...] = (),
) -> PipeliningFunction[FunctionArgs, FunctionResults]:
  ...


# Decorator-factory form: @auto_pipelining(out_shardings=...).
@overload
def auto_pipelining(
    fn: None = None,
    *,
    out_shardings: tuple[Any, ...],
    static_argnums: tuple[int, ...] = (),
) -> Callable[
    [Callable[FunctionArgs, FunctionResults]],
    PipeliningFunction[FunctionArgs, FunctionResults],
]:
  ...


def auto_pipelining(
    fn: Callable[FunctionArgs, FunctionResults] | None = None,
    out_shardings: tuple[Any, ...] = (),
    static_argnums: tuple[int, ...] = (),
) -> (
    PipeliningFunction[FunctionArgs, FunctionResults]
    | Callable[
        [Callable[FunctionArgs, FunctionResults]],
        PipeliningFunction[FunctionArgs, FunctionResults],
    ]
):
  """A decorator to transform a function for SparseCore pipelining."""
  if fn is None:

    def decorator(
        target_fn: Callable[FunctionArgs, FunctionResults],
    ) -> PipeliningFunction[FunctionArgs, FunctionResults]:
      """Applies auto_pipelining to target_fn with captured options."""
      return auto_pipelining(
          target_fn,
          out_shardings=out_shardings,
          static_argnums=static_argnums,
      )

    return decorator

  def _build_runner(carry: object, args_2: tuple[object, ...]):
    """Compile the function if it's not compiled yet."""
    closed_jaxpr, res_shape = jax.make_jaxpr(
        fn, static_argnums=static_argnums, return_shape=True
    )(carry, *args_2)
    dump_jaxpr(closed_jaxpr, 'original')
    assert isinstance(res_shape, tuple), 'train_step should return a tuple.'
    assert jax.tree.structure(carry) == jax.tree.structure(res_shape[0]), (
        'The structure of the first argument (carry) should be the same as'
        ' the first return value.'
    )

    res_structure = jax.tree.structure(res_shape)
    carry_structure = jax.tree.structure(carry)
    runner = decompose.decompose(closed_jaxpr, res_structure, carry_structure)

    dump_jaxpr(runner.lookup_jaxpr, 'lookup')
    dump_jaxpr(runner.dense_jaxpr, 'dense')
    dump_jaxpr(runner.update_jaxpr, 'update')
    dump_jaxpr(runner.update_lookup_jaxpr, 'update_lookup')

    return runner

  @functools.wraps(fn)
  def train_pipeline(state: EmbeddingPipeliningState, carry: object, *args_2):
    """Runs a single pipelined training step."""
    runner = _build_runner(carry, args_2)
    return _run(runner, state, carry, args_2)

  def finalize_pipeline(state: EmbeddingPipeliningState, carry: object):
    """Flushes the remaining pipelined stages after the final input batch."""
    assert state.args_1, (
        'Args_1 should not be None. This is likely caused by a bug in the'
        ' auto-pipelining system.'
    )

    runner = _build_runner(carry, state.args_1)
    return _run(runner, state, carry, None)

  train_step_func = cast(
      TrainStepFunc[FunctionArgs, FunctionResults],
      jax.jit(
          train_pipeline,
          out_shardings=out_shardings,
          donate_argnames=('carry',),
      ),
  )
  finalize_func = cast(
      FinalizeFunc[FunctionResults],
      jax.jit(
          finalize_pipeline,
          out_shardings=out_shardings,
          donate_argnames=('carry',),
      ),
  )

  return PipeliningFunction(train_step_func, finalize_func)
