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
"""Unit tests for file based FDO client."""

from collections.abc import Callable, Mapping
from concurrent import futures
import os
import sys
import threading
from typing import override
from unittest import mock

from absl.testing import absltest
from etils import epath
from jax_tpu_embedding.sparsecore.lib.fdo import file_fdo_client
from jax_tpu_embedding.sparsecore.lib.nn import embedding
import numpy as np


def _single_value_stats(
    table_name: str, value: int
) -> embedding.SparseDenseMatmulInputStats:
  """Returns stats that hold `value` for `table_name` in every array field."""
  return embedding.SparseDenseMatmulInputStats(
      max_ids_per_partition={table_name: np.array([value])},
      max_unique_ids_per_partition={table_name: np.array([value])},
      required_buffer_size_per_sc={table_name: np.array([value])},
  )


def _run_in_threads(target: Callable[[int], None], num_threads: int) -> None:
  """Calls `target(thread_index)` from `num_threads` threads concurrently."""
  barrier = threading.Barrier(num_threads)

  def run(thread_index: int) -> None:
    barrier.wait()
    target(thread_index)

  # Switch between threads as often as possible, so that unsynchronized updates
  # collide even when the GIL lets only one thread run at a time.
  switch_interval = sys.getswitchinterval()
  sys.setswitchinterval(1e-6)
  try:
    with futures.ThreadPoolExecutor(num_threads) as executor:
      # Consuming the results re-raises exceptions from the threads.
      list(executor.map(run, range(num_threads)))
  finally:
    sys.setswitchinterval(switch_interval)


class _InMemoryFDOClient(file_fdo_client.BaseFileFDOClient):
  """Keeps the most recently published stats in memory."""

  def __init__(self, base_dir: epath.PathLike):
    super().__init__(base_dir)
    self.last_published: Mapping[str, np.ndarray] = {}

  @override
  def _write_to_file(self, stats: Mapping[str, np.ndarray]) -> None:
    self.last_published = dict(stats)

  @override
  def _read_file(self, file_name: str) -> Mapping[str, np.ndarray]:
    raise NotImplementedError


class NpzFdoClientTest(absltest.TestCase):

  @override
  def setUp(self):
    super().setUp()
    self.base_dir = self.create_tempdir(
        cleanup=absltest.TempFileCleanup.OFF
    ).full_path

  def _assert_stats_equal(self, actual, expected):
    self.assertLen(actual, len(expected))
    for key in expected:
      self.assertIn(key, actual)
      np.testing.assert_array_equal(expected[key], actual[key])

  def test_record_and_publish_load(self):
    fdo_client = file_fdo_client.NPZFileFDOClient(self.base_dir)
    stats = embedding.SparseDenseMatmulInputStats(
        max_ids_per_partition={"tab_one": np.array([10, 20, 30, 40])},
        max_unique_ids_per_partition={"tab_one": np.array([1, 2, 3, 4])},
        required_buffer_size_per_sc={},
        id_drop_counters={"tab_one": 3},
    )
    fdo_client.record(stats)
    fdo_client.publish()
    loaded_stats = fdo_client.load()
    self._assert_stats_equal(
        loaded_stats.max_ids_per_partition, stats.max_ids_per_partition
    )
    self._assert_stats_equal(
        loaded_stats.max_unique_ids_per_partition,
        stats.max_unique_ids_per_partition,
    )
    self._assert_stats_equal(
        loaded_stats.required_buffer_size_per_sc,
        stats.required_buffer_size_per_sc,
    )
    self.assertEqual(loaded_stats.id_drop_counters, {"tab_one": 3})
    self.assertIsInstance(loaded_stats.id_drop_counters["tab_one"], int)

  def test_multiple_record(self):
    fdo_client = file_fdo_client.NPZFileFDOClient(self.base_dir)
    stats = embedding.SparseDenseMatmulInputStats(
        max_ids_per_partition={"tab_one": np.array([10, 20, 30, 40])},
        max_unique_ids_per_partition={"tab_one": np.array([1, 2, 3, 4])},
        required_buffer_size_per_sc={"tab_one": np.array([256])},
    )
    fdo_client.record(stats)
    fdo_client.record(stats)  # intentional
    fdo_client.publish()
    stats = fdo_client.load()

    self._assert_stats_equal(
        stats.max_ids_per_partition,
        {"tab_one": np.array([[10, 20, 30, 40], [10, 20, 30, 40]])},
    )
    self._assert_stats_equal(
        stats.max_unique_ids_per_partition,
        {"tab_one": np.array([[1, 2, 3, 4], [1, 2, 3, 4]])},
    )
    self._assert_stats_equal(
        stats.required_buffer_size_per_sc, {"tab_one": np.array([[256], [256]])}
    )

  def test_load_multiple_files(self):
    base_dir = epath.Path(self.create_tempdir().full_path)
    np.savez(
        base_dir / "fdo_stats_0_10.npz",
        **{
            "t_one_max_ids": np.array([10, 20, 30, 40]),
            "t_two_max_ids": np.array([50, 60, 70, 80]),
            "t_one_max_unique_ids": np.array([1, 2, 3, 4]),
            "t_two_max_unique_ids": np.array([5, 6, 7, 8]),
            "t_one_required_buffer_size": np.array([64]),
            "t_two_required_buffer_size": np.array([128]),
        },
    )
    np.savez(
        base_dir / "fdo_stats_1_11.npz",
        **{
            "t_one_max_ids": np.array([20, 10, 40, 30]),
            "t_two_max_ids": np.array([60, 60, 80, 70]),
            "t_one_max_unique_ids": np.array([2, 1, 4, 3]),
            "t_two_max_unique_ids": np.array([6, 5, 8, 7]),
            "t_one_required_buffer_size": np.array([128]),
            "t_two_required_buffer_size": np.array([256]),
        },
    )

    fdo_client = file_fdo_client.NPZFileFDOClient(base_dir)
    loaded_stats = fdo_client.load()
    self._assert_stats_equal(
        loaded_stats.max_ids_per_partition,
        {
            "t_one": np.array([20, 20, 40, 40]),
            "t_two": np.array([60, 60, 80, 80]),
        },
    )
    self._assert_stats_equal(
        loaded_stats.max_unique_ids_per_partition,
        {
            "t_one": np.array([2, 2, 4, 4]),
            "t_two": np.array([6, 6, 8, 8]),
        },
    )
    self._assert_stats_equal(
        loaded_stats.required_buffer_size_per_sc,
        {"t_one": np.array([128]), "t_two": np.array([256])},
    )

  def test_files_not_found(self):
    fdo_client = file_fdo_client.NPZFileFDOClient(self.base_dir)
    with self.assertRaises(FileNotFoundError):
      _ = fdo_client.load()

  def test_latest_files_by_process(self):
    files = [
        "temp/fdo_dumps/fdo_stats_0_10.npz",
        "temp/fdo_dumps/fdo_stats_0_20.npz",
        "temp/fdo_dumps/fdo_stats_0_30.npz",
        "temp/fdo_dumps/fdo_stats_1_09.npz",
        "temp/fdo_dumps/fdo_stats_0_40.npz",
        "temp/fdo_dumps/fdo_stats_2_10.npz",
    ]
    fdo_client = file_fdo_client.NPZFileFDOClient(self.base_dir)
    latest_files = fdo_client._get_latest_files_by_process(files)
    self.assertEqual(
        latest_files,
        [
            "temp/fdo_dumps/fdo_stats_2_10.npz",
            "temp/fdo_dumps/fdo_stats_1_09.npz",
            "temp/fdo_dumps/fdo_stats_0_40.npz",
        ],
    )

  def test_concurrent_record_keeps_every_row(self) -> None:
    num_threads = 4
    records_per_thread = 100
    fdo_client = file_fdo_client.NPZFileFDOClient(self.base_dir)

    def record_rows(thread_index: int) -> None:
      for i in range(records_per_thread):
        fdo_client.record(
            _single_value_stats(
                "tab_one", thread_index * records_per_thread + i
            )
        )

    _run_in_threads(record_rows, num_threads)
    fdo_client.publish()
    loaded_stats = fdo_client.load()

    # The rows arrive in any order, but none of them may be lost.
    expected_rows = np.arange(num_threads * records_per_thread)
    np.testing.assert_array_equal(
        np.sort(loaded_stats.max_ids_per_partition["tab_one"], axis=None),
        expected_rows,
    )
    np.testing.assert_array_equal(
        np.sort(
            loaded_stats.max_unique_ids_per_partition["tab_one"], axis=None
        ),
        expected_rows,
    )
    np.testing.assert_array_equal(
        np.sort(loaded_stats.required_buffer_size_per_sc["tab_one"], axis=None),
        expected_rows,
    )

  def test_concurrent_record_without_history_keeps_every_table(self) -> None:
    num_threads = 4
    tables_per_thread = 100
    fdo_client = file_fdo_client.NPZFileFDOClient(
        self.base_dir, retain_history=False
    )

    def record_tables(thread_index: int) -> None:
      for i in range(tables_per_thread):
        table_id = thread_index * tables_per_thread + i
        fdo_client.record(_single_value_stats(f"table_{table_id}", table_id))

    _run_in_threads(record_tables, num_threads)
    fdo_client.publish()
    loaded_stats = fdo_client.load()

    expected_stats = {
        f"table_{table_id}": np.array([table_id])
        for table_id in range(num_threads * tables_per_thread)
    }
    self._assert_stats_equal(loaded_stats.max_ids_per_partition, expected_stats)
    self._assert_stats_equal(
        loaded_stats.max_unique_ids_per_partition, expected_stats
    )
    self._assert_stats_equal(
        loaded_stats.required_buffer_size_per_sc, expected_stats
    )

  def test_publish_during_concurrent_record(self) -> None:
    num_recorders = 4
    tables_per_thread = 100
    fdo_client = _InMemoryFDOClient(self.base_dir)
    recording_done = threading.Event()

    def record_tables(thread_index: int) -> None:
      for i in range(tables_per_thread):
        table_id = thread_index * tables_per_thread + i
        fdo_client.record(_single_value_stats(f"table_{table_id}", table_id))

    def publish_until_recording_done() -> None:
      while not recording_done.is_set():
        fdo_client.publish()

    with futures.ThreadPoolExecutor(1) as executor:
      publisher = executor.submit(publish_until_recording_done)
      try:
        _run_in_threads(record_tables, num_recorders)
      finally:
        recording_done.set()
      # Re-raises an exception from the publishing thread.
      publisher.result()
    fdo_client.publish()

    self.assertLen(
        fdo_client.last_published, 3 * num_recorders * tables_per_thread
    )

  def test_load_returns_isolated_dicts(self) -> None:
    fdo_client = file_fdo_client.NPZFileFDOClient(self.base_dir)
    fdo_client.record(_single_value_stats("tab_one", 10))
    fdo_client.publish()
    loaded_stats = fdo_client.load()

    fdo_client.record(_single_value_stats("tab_two", 20))
    fdo_client.record(_single_value_stats("tab_one", 99))

    self.assertEqual(set(loaded_stats.max_ids_per_partition), {"tab_one"})
    np.testing.assert_array_equal(
        loaded_stats.max_ids_per_partition["tab_one"], np.array([10])
    )
    self.assertEqual(
        set(loaded_stats.max_unique_ids_per_partition), {"tab_one"}
    )
    self.assertEqual(set(loaded_stats.required_buffer_size_per_sc), {"tab_one"})

  def test_concurrent_disk_publish_and_load(self) -> None:
    fdo_client = file_fdo_client.NPZFileFDOClient(
        self.base_dir, retain_history=False
    )
    fdo_client.record(_single_value_stats("tab_seed", 1))
    fdo_client.publish()

    def worker(thread_index: int) -> None:
      for i in range(15):
        fdo_client.record(_single_value_stats(f"tab_{thread_index}", i + 1))
        if i % 2 == 0:
          fdo_client.publish()
        else:
          loaded = fdo_client.load()
          self.assertIn("tab_seed", loaded.max_ids_per_partition)

    _run_in_threads(worker, num_threads=4)
    leftover_tmp = [
        name for name in os.listdir(self.base_dir) if name.startswith(".tmp_")
    ]
    self.assertEmpty(leftover_tmp)

  def test_failed_publish_cleans_up_temp_file(self) -> None:
    fdo_client = file_fdo_client.NPZFileFDOClient(self.base_dir)
    fdo_client.record(_single_value_stats("tab_one", 10))
    with mock.patch.object(
        file_fdo_client.jax.numpy,
        "savez",
        autospec=True,
        side_effect=OSError("Simulated write error"),
    ):
      with self.assertRaisesRegex(OSError, "Simulated write error"):
        fdo_client.publish()
    self.assertEmpty(os.listdir(self.base_dir))


if __name__ == "__main__":
  absltest.main()
