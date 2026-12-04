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
"""Pooling combiners for SparseCore embedding lookups."""

import enum
import math


class Combiner(enum.StrEnum):
  """Supported reduction combiners for SparseCore embedding pooling."""

  #: Sum embeddings for each sample without scaling.
  SUM = "sum"
  #: Average embeddings across each sample's valid IDs.
  MEAN = "mean"
  #: Scale each sample's summed embeddings by ``1 / sqrt(valid_id_count)``.
  SQRTN = "sqrtn"


def get_combiner_scale(combiner: Combiner | str, valency: int) -> float:
  """Returns the scaling factor for embedding combinations."""
  combiner_enum = Combiner(combiner) if isinstance(combiner, str) else combiner
  match combiner_enum:
    case Combiner.SUM:
      return 1.0
    case Combiner.MEAN:
      return float(valency)
    case Combiner.SQRTN:
      return math.sqrt(valency)
    case _:
      raise ValueError(
          f"Unsupported combiner: {combiner}. Must be 'sum', 'mean', or"
          " 'sqrtn'."
      )
