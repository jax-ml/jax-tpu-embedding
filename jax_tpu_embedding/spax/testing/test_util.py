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
"""Test utilities for SPAX."""

import math
import re
import unittest

import jax
from jax import sharding
import numpy as np


def device_under_test() -> str:
  """Return the platform of the first available device."""
  devices = jax.devices()
  if not devices:
    return "unknown"
  return devices[0].platform


def get_tpu_version() -> int:
  """Return the TPU version of the first available device."""
  if device_under_test() != "tpu":
    raise ValueError("Device is not TPU")
  kind = jax.devices()[0].device_kind
  match = re.match(r"TPU[^\d]*(\d+)", kind)
  if match is None:
    raise ValueError(f"Device kind {kind} is not supported")
  return int(match.group(1))


def is_device_tpu_at_least(version: int) -> bool:
  """Return True if the first available device is a TPU of at least the given version."""
  if device_under_test() != "tpu":
    return False
  try:
    return get_tpu_version() >= version
  except ValueError:
    return False


def has_sparsecore() -> bool:
  """Return True if the first available device is a TPU with SparseCore."""
  if device_under_test() != "tpu":
    return False
  return jax.devices()[0].device_kind == "TPU v5" or is_device_tpu_at_least(6)


def entry_sparsecore_offloads(hlo_text: str) -> list[str]:
  """Return SparseCore offload lines in the HLO ENTRY computation."""
  parts = hlo_text.split("\nENTRY ", maxsplit=1)
  if len(parts) < 2:
    raise ValueError("HLO text does not contain an ENTRY computation.")
  entry = parts[1].split("\n}", maxsplit=1)[0]
  return [
      line
      for line in entry.splitlines()
      if 'async_execution_thread="sparsecore"' in line
  ]


def create_mesh(
    mesh_shape: tuple[int, ...],
    axis_names: tuple[str, ...],
    iota_order: bool = False,
    axis_types: tuple[sharding.AxisType, ...] | None = None,
) -> sharding.Mesh:
  """Return a mesh of the given shape and axis names."""
  size = math.prod(mesh_shape)
  devices = jax.devices()
  if len(devices) < size:
    raise unittest.SkipTest(
        f"Test requires {size} global devices and found {len(devices)}."
    )
  if iota_order:
    sorted_devices = sorted(devices, key=lambda d: d.id)
    mesh_devices = np.array(sorted_devices[:size]).reshape(mesh_shape)
    return sharding.Mesh(mesh_devices, axis_names, axis_types=axis_types)
  else:
    return jax.make_mesh(mesh_shape, axis_names, axis_types=axis_types)
