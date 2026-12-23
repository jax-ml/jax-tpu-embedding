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
"""Smoke-tests a built jax-tpu-embedding wheel in an isolated venv.

Uses only the Python standard library so it can run directly under a bare
hermetic Python interpreter (including free-threaded builds) without installing
third-party dependencies such as absl-py.
"""

import argparse
from collections.abc import Sequence
import importlib
import pathlib
import subprocess
import sys
import tempfile
import zipfile

_EXTENSION_WHEEL_PATH = (
    'jax_tpu_embedding/sparsecore/lib/core/pybind_input_preprocessing.so'
)
_EXTENSION_MODULE = (
    'jax_tpu_embedding.sparsecore.lib.core.pybind_input_preprocessing'
)


def find_wheel(dist_dir: pathlib.Path, abi_tag: str) -> pathlib.Path:
  """Returns the single wheel matching `abi_tag` inside `dist_dir`.

  Args:
    dist_dir: Directory containing built wheels.
    abi_tag: Wheel Python and ABI tag pair (for example, `cp314-cp314t`).

  Raises:
    ValueError: If zero or more than one matching wheel is found.
  """
  wheels = sorted(dist_dir.glob(f'*-{abi_tag}-*.whl'))
  if len(wheels) != 1:
    found = ', '.join(wheel.name for wheel in wheels) or 'none'
    raise ValueError(
        f'Expected 1 wheel matching *-{abi_tag}-*.whl in {dist_dir},'
        f' found {len(wheels)} ({found}).'
    )
  return wheels[0]


def verify_wheel_contents(wheel_path: pathlib.Path) -> None:
  """Verifies that `wheel_path` packages the compiled preprocessing extension.

  Args:
    wheel_path: Path to the `.whl` archive to inspect.

  Raises:
    ValueError: If the expected shared library entry is absent.
  """
  with zipfile.ZipFile(wheel_path) as archive:
    if _EXTENSION_WHEEL_PATH not in archive.namelist():
      raise ValueError(f'Missing {_EXTENSION_WHEEL_PATH} in {wheel_path}.')


def verify_import(*, require_gil_disabled: bool) -> None:
  """Imports the preprocessing extension and checks GIL state if requested.

  Args:
    require_gil_disabled: When True, verifies the GIL is unpinned and remains
      disabled before and after importing the extension module.

  Raises:
    RuntimeError: If `require_gil_disabled` is True and the interpreter does not
      expose `sys._is_gil_enabled`, has the GIL pinned, or enables the GIL.
  """
  is_gil_enabled = getattr(sys, '_is_gil_enabled', None)
  if require_gil_disabled:
    gil_flag = getattr(sys.flags, 'gil', None)
    if not callable(is_gil_enabled):
      raise RuntimeError('Interpreter does not expose sys._is_gil_enabled().')
    if gil_flag is not None or is_gil_enabled():
      raise RuntimeError(
          f'Unexpected initial GIL state (sys.flags.gil={gil_flag!r},'
          f' enabled={is_gil_enabled()}).'
      )

  module = importlib.import_module(_EXTENSION_MODULE)

  if require_gil_disabled and callable(is_gil_enabled) and is_gil_enabled():
    raise RuntimeError(f'Importing {_EXTENSION_MODULE} enabled the GIL.')
  print(f'Imported {_EXTENSION_MODULE} from {module.__file__}')


def smoke_test_wheel(
    dist_dir: pathlib.Path,
    abi_tag: str,
    *,
    require_gil_disabled: bool,
) -> None:
  """Installs the matching wheel into a temporary venv and verifies import.

  Args:
    dist_dir: Directory containing built wheels.
    abi_tag: Wheel Python and ABI tag pair (for example, `cp314-cp314t`).
    require_gil_disabled: Whether to assert the GIL stays disabled on import.
  """
  wheel_path = find_wheel(dist_dir, abi_tag)
  verify_wheel_contents(wheel_path)
  script_path = pathlib.Path(__file__).resolve()

  with tempfile.TemporaryDirectory() as tmp_dir:
    venv_dir = pathlib.Path(tmp_dir) / 'venv'
    subprocess.run(
        [sys.executable, '-m', 'venv', str(venv_dir)],
        check=True,
    )
    venv_bin = venv_dir / 'bin'
    subprocess.run(
        [
            str(venv_bin / 'pip'),
            'install',
            '--quiet',
            '--root-user-action=ignore',
            '--no-deps',
            '--no-index',
            str(wheel_path.resolve()),
        ],
        check=True,
    )
    verify_cmd = [str(venv_bin / 'python'), str(script_path), '--verify-import']
    if require_gil_disabled:
      verify_cmd.append('--require-gil-disabled')
    subprocess.run(verify_cmd, cwd=tmp_dir, check=True)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
  """Parses CLI arguments for the wheel smoke test."""
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
      '--dist-dir',
      type=pathlib.Path,
      help='Directory containing the built wheel.',
  )
  parser.add_argument(
      '--abi-tag',
      default='',
      help='Expected Python/ABI tag pair (for example, cp314-cp314t).',
  )
  parser.add_argument(
      '--require-gil-disabled',
      action='store_true',
      help='Assert the GIL is unpinned and stays disabled across import.',
  )
  parser.add_argument(
      '--verify-import',
      action='store_true',
      help='Internal mode run inside the temporary venv to test importing.',
  )
  return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
  """Entry point for the wheel smoke-test helper."""
  args = _parse_args(argv)
  if args.verify_import:
    verify_import(require_gil_disabled=args.require_gil_disabled)
    return
  if args.dist_dir is None or not args.abi_tag:
    raise SystemExit('--dist-dir and --abi-tag are required.')
  smoke_test_wheel(
      args.dist_dir,
      args.abi_tag,
      require_gil_disabled=args.require_gil_disabled,
  )


if __name__ == '__main__':
  main()
