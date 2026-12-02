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
"""SparseCore-optimized optimizers for SPAX."""

from jax_tpu_embedding.spax.optimizer.adagrad import AdaGrad
from jax_tpu_embedding.spax.optimizer.adam import Adam
from jax_tpu_embedding.spax.optimizer.adam import AdamState
from jax_tpu_embedding.spax.optimizer.base import FusedOptimizer
from jax_tpu_embedding.spax.optimizer.ftrl import FTRL
from jax_tpu_embedding.spax.optimizer.ftrl import FTRLState
from jax_tpu_embedding.spax.optimizer.sgd import SGD

__all__ = [
    "AdaGrad",
    "Adam",
    "AdamState",
    "FTRL",
    "FTRLState",
    "FusedOptimizer",
    "SGD",
]
