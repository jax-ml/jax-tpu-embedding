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
"""Stdlib-only quantization configuration types for SparseCore embeddings."""

import abc
import dataclasses
from typing import TypeAlias, TypedDict, override


class FixedQuantizationParams(TypedDict):
  """Parameters for fixed-range quantization in backend config."""

  min_value: float
  max_value: float
  num_buckets: int


class FixedQuantizationBackendConfig(TypedDict):
  """Backend config payload for fixed-range quantization."""

  fixed: FixedQuantizationParams


class AbsmaxQuantizationParams(TypedDict):
  """Parameters for dynamic absmax quantization in backend config."""

  num_buckets: int


class AbsmaxQuantizationBackendConfig(TypedDict):
  """Backend config payload for dynamic absmax quantization."""

  absmax: AbsmaxQuantizationParams


QuantizationBackendConfig: TypeAlias = (
    FixedQuantizationBackendConfig | AbsmaxQuantizationBackendConfig
)


class QuantizationConfig(metaclass=abc.ABCMeta):
  """Base class for embedding quantization configurations."""

  __slots__ = ()

  @abc.abstractmethod
  def validate_table(
      self, embedding_dim: int, table_name: str | None = None
  ) -> None:
    """Validates that this quantization config is compatible with the table."""
    raise NotImplementedError

  @abc.abstractmethod
  def to_backend_config(self) -> QuantizationBackendConfig:
    """Returns the backend config for this quantization config."""
    raise NotImplementedError


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class FixedQuantizationConfig(QuantizationConfig):
  """Fixed-range (static) quantization configuration."""

  min_value: float
  max_value: float
  num_buckets: int = 256

  def __post_init__(self):
    if self.num_buckets < 2:
      raise ValueError(f"num_buckets must be >= 2, got {self.num_buckets}.")
    if self.min_value >= self.max_value:
      raise ValueError(
          "Fixed quantization requires min_value < max_value, got "
          f"{self.min_value} and {self.max_value}."
      )

  @property
  def supports_scalar_embeddings(self) -> bool:
    """Whether fixed quantization supports 1D scalar embeddings."""
    return True

  @override
  def validate_table(
      self, embedding_dim: int, table_name: str | None = None
  ) -> None:
    """Validates that this quantization config is compatible with the table."""
    del embedding_dim, table_name

  @override
  def to_backend_config(self) -> FixedQuantizationBackendConfig:
    return {
        "fixed": {
            "min_value": self.min_value,
            "max_value": self.max_value,
            "num_buckets": self.num_buckets,
        }
    }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class AbsmaxQuantizationConfig(QuantizationConfig):
  """Dynamic-range (absmax) quantization configuration."""

  num_buckets: int = 256

  def __post_init__(self):
    # The symmetric integer bound is floor((num_buckets - 1) / 2), which must be
    # positive for the scale to be well-defined.
    if self.num_buckets < 3:
      raise ValueError(f"num_buckets must be >= 3, got {self.num_buckets}.")

  @property
  def supports_scalar_embeddings(self) -> bool:
    """Whether absmax quantization supports 1D scalar embeddings."""
    return False

  @override
  def validate_table(
      self, embedding_dim: int, table_name: str | None = None
  ) -> None:
    """Validates that this quantization config is compatible with the table."""
    if embedding_dim == 1:
      table_suffix = (
          f" (table '{table_name}' has embedding_dim=1)" if table_name else ""
      )
      raise ValueError(
          "Dynamic quantization (absmax) is not supported for 1D scalar"
          f" embeddings{table_suffix}."
      )

  @override
  def to_backend_config(self) -> AbsmaxQuantizationBackendConfig:
    return {
        "absmax": {
            "num_buckets": self.num_buckets,
        }
    }
