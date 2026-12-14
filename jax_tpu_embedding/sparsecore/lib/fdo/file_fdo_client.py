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
"""An FDO client implementation that uses NPZ files as storage."""

import abc
import collections
from collections.abc import Generator, Mapping
import contextlib
import dataclasses
import glob
import itertools
import os
import re
import tempfile
import threading
import time
from typing import Any, IO, override

from absl import logging
from etils import epath
import jax
from jax_tpu_embedding.sparsecore.lib.fdo import fdo_client
from jax_tpu_embedding.sparsecore.lib.nn import embedding
import numpy as np

_PARAM_FIELDS = dataclasses.fields(embedding.SparseDenseMatmulInputStats)


def _empty_params() -> dict[str, dict[str, np.ndarray]]:
  return {field.name: {} for field in _PARAM_FIELDS}


class BaseFileFDOClient(fdo_client.FDOClient):
  """Base FDO client for file-based storage implementations.

  `record`, `publish`, and `load` are synchronized with an internal lock so
  background input threads and the training thread can call them safely from
  different threads. `load` returns fresh dictionary copies that are isolated
  from later `record` calls.
  """

  _FILE_NAME: str = 'fdo_stats'
  _FILE_EXTENSION: str = ''

  def __init__(
      self,
      base_dir: epath.PathLike,
      retain_history: bool = True,
  ):
    self._base_dir = epath.Path(base_dir)
    self._retain_history = retain_history
    # Serializes `record`, `publish`, and `load` (reentrant so subclasses can
    # hold it while calling base methods).
    self._lock = threading.RLock()
    self._last_file_timestamp = 0
    # We store the params in a dict for easy updation and as an intermediate
    # format between SparseDenseMatmulInputStats and separate files.
    # param_name -> table_name -> stats
    self._params: dict[str, dict[str, np.ndarray]] = _empty_params()

  def _should_collapse_history(self) -> bool:
    """Returns whether recorded stats should be collapsed to elementwise max."""
    return not self._retain_history

  def _merge_params_locked(
      self, incoming: Mapping[str, Mapping[str, np.ndarray]]
  ) -> None:
    """Merges `incoming` stats into `_params`. Caller must hold `_lock`."""
    for param_name, param_value in incoming.items():
      if param_name not in self._params:
        logging.warning('Unsupported FDO stats: %s', param_name)
        continue
      target = self._params[param_name]
      for table_name, stats in param_value.items():
        if table_name not in target:
          target[table_name] = stats
        else:
          target[table_name] = np.vstack((target[table_name], stats))

    if self._should_collapse_history():
      self._collapse_history()

  @override
  def record(self, data: embedding.SparseDenseMatmulInputStats) -> None:
    """Records stats per process.

    Accumulates the max ids observed per process per sparsecore per device for
    each embedding table.
    Accumulates the max unique ids observed per process per sparsecore per
    device for each embedding table.
    Args:
      data: A mapping representing data to be recorded.
    """
    # Convert the dataclass to normalized arrays before taking `_lock`.
    incoming: dict[str, dict[str, np.ndarray]] = {}
    for param_name, param_value in dataclasses.asdict(data).items():
      table_stats: dict[str, np.ndarray] = {}
      for table_name, stats in param_value.items():
        logging.vlog(
            2,
            'Recording observed %s for table: %s -> %s',
            param_name,
            table_name,
            stats,
        )
        table_stats[table_name] = np.asarray(stats, dtype=np.int64)
      incoming[param_name] = table_stats

    with self._lock:
      self._merge_params_locked(incoming)

  def _take_axis_max(self, x: np.ndarray) -> np.ndarray:
    if not np.isscalar(x) and x.ndim > 1:
      return np.max(x, axis=0)
    return x

  def _collapse_history(self) -> None:
    """Collapses multi-row stat arrays along axis 0 to their elementwise max.

    The caller must hold `_lock`.
    """
    for param_name, param_value in self._params.items():
      self._params[param_name] = {
          k: self._take_axis_max(v) for k, v in param_value.items()
      }

  # LINT.IfChange(generate_file_name)
  def _generate_file_name(self) -> str:
    """Generates a unique, monotonically ordered file name for the stats."""
    # File Format: `fdo_stats_<process_id>_<timestamp>.<ext>`
    with self._lock:
      timestamp = max(time.time_ns(), self._last_file_timestamp + 1)
      self._last_file_timestamp = timestamp
    filename = '{}_{}_{}.{}'.format(
        self._FILE_NAME,
        jax.process_index(),
        timestamp,
        self._FILE_EXTENSION,
    )
    return os.fspath(self._base_dir / filename)

  # LINT.ThenChange(:_get_latest_files_by_process)

  # LINT.IfChange(_get_latest_files_by_process)
  def _get_latest_files_by_process(self, files: list[str]) -> list[str]:
    """Returns the latest file for each process."""
    # Note: This function depends on the file name format generated by
    # _generate_file_name.
    # Returns a list of latest file in each `fdo_stats_<process_id>` group.
    if not files:
      return []
    # Read files that match the file creation pattern.
    dir_path = epath.Path(files[0]).parent
    dir_prefix = len(os.fspath(dir_path)) + 1
    pattern = rf'{self._FILE_NAME}_(\d+)_(\d+)\.{self._FILE_EXTENSION}'
    # Group files as list of (process_idx, timestamp, files)
    file_groups = []
    for file in files:
      match = re.search(pattern, file[dir_prefix:])
      if match:
        file_groups.append((match.group(1), int(match.group(2)), file))
    if not file_groups:
      return []
    # Sort the files in descending order to get latest files first.
    file_groups = sorted(file_groups, reverse=True)
    latest_files = []
    for _, file_group in itertools.groupby(file_groups, key=lambda x: x[0]):
      # Get the first item in the group since already sorted by timestamp
      _, _, file_name = next(file_group)
      latest_files.append(file_name)
    return latest_files
  # LINT.ThenChange(:generate_file_name)

  @abc.abstractmethod
  def _write_to_file(self, stats: Mapping[str, np.ndarray]) -> None:
    """Writes stats to a file."""
    raise NotImplementedError

  @abc.abstractmethod
  def _read_file(self, file_name: str) -> Mapping[str, np.ndarray]:
    """Reads stats from a single file."""
    raise NotImplementedError

  def _read_from_file(self, files_glob: str) -> Mapping[str, np.ndarray]:
    """Reads stats from files matching files_glob."""
    files = self._get_latest_files_by_process(glob.glob(files_glob))
    if not files:
      raise FileNotFoundError('No stats files found in %s' % files_glob)
    stats = collections.defaultdict(lambda: np.zeros(0, dtype=np.int32))
    for file_name in files:
      logging.info('Reading stats from %s', file_name)
      loaded_d = self._read_file(file_name)
      for key, value in loaded_d.items():
        if stats.get(key) is None:
          stats[key] = value
        else:
          stats[key] = np.max(np.vstack((stats[key], value)), axis=0)
    return stats

  def _clear_params_locked(self) -> None:
    """Resets per-field stats dicts while preserving outer field keys."""
    self._params = _empty_params()

  @contextlib.contextmanager
  def _atomic_write_file(
      self, mode: str = 'wb', *, newline: str | None = None
  ) -> Generator[IO[Any]]:
    """Yields a temp file and atomically replaces the target file on success."""
    file_name = self._generate_file_name()
    logging.info('Write stats to %s', file_name)
    tmp_path: str | None = None
    try:
      with tempfile.NamedTemporaryFile(
          mode=mode,
          newline=newline,
          dir=os.path.dirname(file_name) or '.',
          prefix='.tmp_',
          suffix=f'.{self._FILE_EXTENSION}',
          delete=False,
      ) as tmp_f:
        tmp_path = tmp_f.name
        yield tmp_f
      os.replace(tmp_path, file_name)
    except BaseException:
      if tmp_path is not None:
        try:
          os.unlink(tmp_path)
        except OSError:
          pass
      raise

  def _merged_stats_locked(self) -> dict[str, np.ndarray]:
    """Returns `{table_suffix: stats}` from `_params`; caller holds `_lock`."""
    merged_stats: dict[str, np.ndarray] = {}
    for field in _PARAM_FIELDS:
      param_value = self._params.get(field.name)
      if not param_value:
        continue
      for table_name, stats in param_value.items():
        merged_stats[f'{table_name}{field.metadata["suffix"]}'] = stats
    return merged_stats

  @override
  def publish(self) -> None:
    """Publishes locally accumulated stats to a file in the base_dir."""
    with self._lock:
      self._write_to_file(self._merged_stats_locked())

  @override
  def load(self) -> embedding.SparseDenseMatmulInputStats:
    """Loads state of local FDO client from disk.

    Reads all files in the base_dir and aggregates stats.

    Returns:
      A `SparseDenseMatmulInputStats` populated with fresh dictionary copies
      isolated from future `record` calls.
    Raises:
      FileNotFoundError: If no stats files are found in the base_dir.
      ValueError: If the stats files do not have expected keys for max ids and
      max unique ids.
    """
    # TODO(b/393435682): Fallback to default limits if no stats on disk.
    with self._lock:
      files_glob = os.fspath(
          self._base_dir
          / '{}*.{}'.format(self._FILE_NAME, self._FILE_EXTENSION)
      )
      stats = self._read_from_file(files_glob)
      # Convert the files back to the intermediate dict.
      result = _empty_params()
      for file_name, file_stats in stats.items():
        valid_file_name = False
        for field in _PARAM_FIELDS:
          if file_name.endswith(field.metadata['suffix']):
            table_name = file_name[: -len(field.metadata['suffix'])]
            result[field.name][table_name] = file_stats
            valid_file_name = True
            break
        if not valid_file_name:
          raise ValueError(
              f'Unexpected file name: {file_name}, expected to end with'
              f' {[field.metadata["suffix"] for field in _PARAM_FIELDS]}'
          )
      self._params = result
      return embedding.SparseDenseMatmulInputStats(
          max_ids_per_partition=dict(self._params['max_ids_per_partition']),
          max_unique_ids_per_partition=dict(
              self._params['max_unique_ids_per_partition']
          ),
          required_buffer_size_per_sc=dict(
              self._params['required_buffer_size_per_sc']
          ),
          # Files already max-merge drop counts; collapse to scalar int schema.
          id_drop_counters={
              k: int(np.max(v)) if v.size else 0
              for k, v in self._params['id_drop_counters'].items()
          },
      )


class NPZFileFDOClient(BaseFileFDOClient):
  """FDO client that writes stats to a file in .npz format.

  Usage:
    # Create a FDO client.
    client = NPZFileFDOClient(base_dir='/path/to/base/dir')

    # Record observed stats from sparse input processing
    _, stats = embedding.preprocess_sparse_dense_matmul_input(...)
    client.record(stats)

    # Publish process local stats to a file.
    client.publish()

    # Load stats from all files in the base_dir.
    stats = client.load()
  """

  _FILE_EXTENSION: str = 'npz'

  def __init__(
      self,
      base_dir: epath.PathLike,
      retain_history: bool = True,
  ):
    super().__init__(base_dir, retain_history=retain_history)

  @override
  def _write_to_file(self, stats: Mapping[str, np.ndarray]) -> None:
    """Writes stats atomically to a npz file via a temporary file."""
    with self._atomic_write_file(mode='wb') as tmp_f:
      # Typeshed stubs for savez do not accept dictionary unpacking of
      # Mapping[str, np.ndarray].
      jax.numpy.savez(tmp_f, **stats)  # pyrefly: ignore[bad-argument-type]

  @override
  def _read_file(self, file_name: str) -> Mapping[str, np.ndarray]:
    """Reads stats from a single npz file."""
    with np.load(file_name) as loaded:
      return {key: loaded[key] for key in loaded.files}
