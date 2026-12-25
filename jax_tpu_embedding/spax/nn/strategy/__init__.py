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
"""SPAX 5-stage decomposition interfaces and strategy implementations."""

from jax_tpu_embedding.spax.nn.strategy.base import ExchangeInput
from jax_tpu_embedding.spax.nn.strategy.base import GatherInput
from jax_tpu_embedding.spax.nn.strategy.base import GradientInput
from jax_tpu_embedding.spax.nn.strategy.base import LookupStrategy
from jax_tpu_embedding.spax.nn.strategy.base import PartitionInput
from jax_tpu_embedding.spax.nn.strategy.base import PreparedInputs
from jax_tpu_embedding.spax.nn.strategy.base import RaggedA2ARoutingInfo
from jax_tpu_embedding.spax.nn.strategy.base import ReduceInput
from jax_tpu_embedding.spax.nn.strategy.base import require
from jax_tpu_embedding.spax.nn.strategy.base import Residuals
from jax_tpu_embedding.spax.nn.strategy.base import ScatterInput
from jax_tpu_embedding.spax.nn.strategy.base import StageInput
from jax_tpu_embedding.spax.nn.strategy.base import StrategyContext
from jax_tpu_embedding.spax.nn.strategy.base import UpdateInput
from jax_tpu_embedding.spax.nn.strategy.csr import DedupedCsrLookupStrategy
from jax_tpu_embedding.spax.nn.strategy.dense import DenseLookupStrategy
from jax_tpu_embedding.spax.nn.strategy.pallas_serving import PallasServingLookupStrategy
from jax_tpu_embedding.spax.nn.strategy.ragged import RaggedLookupStrategy
from jax_tpu_embedding.spax.nn.strategy.serving import OobPolicy
from jax_tpu_embedding.spax.nn.strategy.serving import PadMode
from jax_tpu_embedding.spax.nn.strategy.serving import ServingLookupStrategy

__all__ = [
    "DedupedCsrLookupStrategy",
    "DenseLookupStrategy",
    "ExchangeInput",
    "GatherInput",
    "GradientInput",
    "LookupStrategy",
    "OobPolicy",
    "PadMode",
    "PallasServingLookupStrategy",
    "PartitionInput",
    "PreparedInputs",
    "RaggedA2ARoutingInfo",
    "RaggedLookupStrategy",
    "ReduceInput",
    "Residuals",
    "ScatterInput",
    "ServingLookupStrategy",
    "StageInput",
    "StrategyContext",
    "UpdateInput",
    "require",
]
