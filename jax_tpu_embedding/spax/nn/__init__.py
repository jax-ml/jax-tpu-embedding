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
"""SPAX Neural Network module for SparseCore embedding execution."""

from jax_tpu_embedding.spax.nn import collectives
from jax_tpu_embedding.spax.nn import combiner
from jax_tpu_embedding.spax.nn import core
from jax_tpu_embedding.spax.nn import quantization
from jax_tpu_embedding.spax.nn import sharding
from jax_tpu_embedding.spax.nn import strategy
from jax_tpu_embedding.spax.nn.combiner import Combiner
from jax_tpu_embedding.spax.nn.combiner import get_combiner_scale
from jax_tpu_embedding.spax.nn.core import apply_and_update
from jax_tpu_embedding.spax.nn.core import lookup
from jax_tpu_embedding.spax.nn.core import lookup_serving
from jax_tpu_embedding.spax.nn.quantization import AbsmaxQuantizationConfig
from jax_tpu_embedding.spax.nn.quantization import FixedQuantizationConfig
from jax_tpu_embedding.spax.nn.quantization import QuantizationConfig
from jax_tpu_embedding.spax.nn.sharding import partition_and_sort_ids
from jax_tpu_embedding.spax.nn.sharding import resolve_mesh_context
from jax_tpu_embedding.spax.nn.sharding import ShardingMode

__all__ = [
    "AbsmaxQuantizationConfig",
    "Combiner",
    "FixedQuantizationConfig",
    "QuantizationConfig",
    "ShardingMode",
    "apply_and_update",
    "collectives",
    "combiner",
    "core",
    "get_combiner_scale",
    "lookup",
    "lookup_serving",
    "partition_and_sort_ids",
    "quantization",
    "resolve_mesh_context",
    "sharding",
    "strategy",
]
