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
"""Tracks whether tracing is happening inside a fused SparseCore region.

Some strategies fuse their entire forward pipeline into a single SparseCore
computation by wrapping it in one `xla_metadata_call`. Helpers that are shared
with non-fusing strategies (for example the collectives in `collectives.py`)
still have to wrap themselves individually so that they land on SparseCore, but
must *not* do so when they are already inside such a region: nesting an
`xla_metadata_call` inside another one splits the fused region into separate
non-inlineable calls, which is exactly what the fusion is trying to avoid.

This module holds the trace-time flag those helpers consult.
"""

from collections.abc import Iterator
import contextlib
import contextvars

# Temporary trace-time guard while per-op `xla_metadata_call` wrappers remain
# in `csr._run_sparse_map_row` and `collectives.ragged_a2a_sc` for strategies
# that do not wrap their full pipeline in one `tpu_embedding` region.
_in_sc_region = contextvars.ContextVar("spax_in_sc_region", default=False)


def in_sc_region() -> bool:
  """Returns True if tracing inside an already-fused SparseCore region."""
  return _in_sc_region.get()


@contextlib.contextmanager
def sc_region() -> Iterator[None]:
  """Marks the enclosed tracing as happening inside a fused SparseCore region."""
  token = _in_sc_region.set(True)
  try:
    yield
  finally:
    _in_sc_region.reset(token)
