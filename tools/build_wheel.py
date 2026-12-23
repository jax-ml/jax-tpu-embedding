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
"""Build script for pip wheel."""

from collections.abc import Mapping, Sequence
import os
import platform
import re
import subprocess
import sys
import tempfile
from absl import app
from absl import flags
from absl import logging
import packaging.tags


_OUTPUT_DIR = flags.DEFINE_string(
    'output_dir', None, 'Output directory for generated wheels.', short_name='o'
)
_VERSION_SUFFIX = flags.DEFINE_string(
    'version_suffix',
    default='',
    help=(
        'Optional version suffix appended to _base_version (for example,'
        ' .dev20261223 or rc1).'
    ),
)
_GIT_COMMIT = flags.DEFINE_string(
    'git_commit',
    default='',
    help='Optional git commit SHA recorded in version.__git_commit__.',
)

_PACKAGE_ROOT_FILES = ('LICENSE', 'README.md', 'pyproject.toml')
_SKIP_SPARSECORE_ENTRIES = frozenset(
    {'version.py', 'version.py.in', '__pycache__'}
)
_VERSION_SUFFIX_RE = re.compile(r'^[A-Za-z0-9._+-]*$')
_GIT_COMMIT_RE = re.compile(r'^[A-Za-z0-9._-]*$')


@flags.validator(
    'version_suffix',
    'version_suffix may only contain ASCII letters, digits, ., _, +, and -.',
)
def _validate_version_suffix_flag(value: str) -> bool:
  return bool(_VERSION_SUFFIX_RE.fullmatch(value))


@flags.validator(
    'git_commit',
    'git_commit may only contain ASCII letters, digits, ., _, and -.',
)
def _validate_git_commit_flag(value: str) -> bool:
  return bool(_GIT_COMMIT_RE.fullmatch(value))


def _extract_wheel_info(filename: str) -> re.Match[str]:
  """Extracts version and tag information from the wheel name.

  According to PEP-0427.

  Args:
    filename: wheel filename.

  Returns:
    Match object with the filename components: distribution, version, build_tag,
    python_tag, abi_tag, platform_tag.

  Raises:
    RuntimeError: if parsing the filename fails.
  """
  # pylint:disable=line-too-long
  # https://peps.python.org/pep-0427/
  # {distribution}-{version}(-{build tag})?-{python tag}-{abi tag}-{platform tag}.whl
  # pylint:enable=line-too-long
  wheel_info_re = re.compile(
      (
          r'^((?P<distribution>[^\s-]+?)-(?P<version>[^\s-]+?))'
          r'(-(?P<build_tag>\d[^\s-]*))?-(?P<python_tag>[^\s-]+?)'
          r'-(?P<abi_tag>[^\s-]+?)-(?P<platform_tag>\S+)\.whl$'
      ),
  )
  wheel_info = wheel_info_re.match(filename)
  if not wheel_info:
    raise RuntimeError(f'Unable to extract wheel info from {filename}')

  return wheel_info


def run_process(
    cmd: Sequence[str],
    *,
    cwd: str | None = None,
    env: Mapping[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
  """Run a command as a subprocess, checking the return code.

  Args:
    cmd: process string tokens.
    cwd: optional working directory for the subprocess.
    env: optional environment mapping for the subprocess.

  Returns:
    The subprocess.run result.

  Raises:
    RuntimeError: on failure.
  """
  process = subprocess.run(
      cmd, check=False, capture_output=True, text=True, cwd=cwd, env=env
  )
  if process.returncode != 0:
    logging.error('Process failed with exit code %s', process.returncode)
    logging.error('Command: %s', ' '.join(cmd))
    logging.error('stdout: %s', process.stdout)
    logging.error('stderr: %s', process.stderr)
    raise RuntimeError(f'Process failed with exit code {process.returncode}')

  return process


def render_version_file(
    template: str, version_suffix: str, git_commit: str
) -> str:
  """Renders `version.py.in` with the provided version suffix and git commit.

  Args:
    template: raw contents of `version.py.in`.
    version_suffix: suffix appended to `_base_version` (may be empty).
    git_commit: git commit string recorded in `__git_commit__` (may be empty).

  Returns:
    Rendered Python source for `version.py`.

  Raises:
    ValueError: if `version_suffix` or `git_commit` contains disallowed
      characters, or if a required placeholder is missing from `template`.
  """
  if not _VERSION_SUFFIX_RE.fullmatch(version_suffix):
    raise ValueError(
        f'Invalid version_suffix {version_suffix!r}: must match'
        f' {_VERSION_SUFFIX_RE.pattern}.'
    )
  if not _GIT_COMMIT_RE.fullmatch(git_commit):
    raise ValueError(
        f'Invalid git_commit {git_commit!r}: must match'
        f' {_GIT_COMMIT_RE.pattern}.'
    )
  for placeholder in ('${VERSION_SUFFIX}', '${GIT_COMMIT}'):
    if placeholder not in template:
      raise ValueError(
          f'Missing placeholder {placeholder} in version template.'
      )
  return template.replace('${VERSION_SUFFIX}', version_suffix).replace(
      '${GIT_COMMIT}', git_commit
  )


def stage_package_root(
    runfiles_root: str,
    staging_dir: str,
    version_suffix: str,
    git_commit: str,
) -> None:
  """Mirrors wheel inputs into `staging_dir` with a rendered `version.py`.

  Symlinks the package tree from `runfiles_root` except `sparsecore/version.py`
  so Bazel's runfiles and output tree are neither mutated nor polluted with
  setuptools build artifacts.

  Args:
    runfiles_root: root of the Bazel runfiles tree containing package files.
    staging_dir: empty writable directory to populate.
    version_suffix: suffix appended to `_base_version` (may be empty).
    git_commit: git commit string recorded in `__git_commit__` (may be empty).
  """
  for filename in _PACKAGE_ROOT_FILES:
    os.symlink(
        os.path.join(runfiles_root, filename),
        os.path.join(staging_dir, filename),
    )

  src_pkg = os.path.join(runfiles_root, 'jax_tpu_embedding')
  dst_pkg = os.path.join(staging_dir, 'jax_tpu_embedding')
  os.mkdir(dst_pkg)
  for entry in os.listdir(src_pkg):
    if entry in ('sparsecore', '__pycache__'):
      continue
    os.symlink(os.path.join(src_pkg, entry), os.path.join(dst_pkg, entry))

  src_sparsecore = os.path.join(src_pkg, 'sparsecore')
  dst_sparsecore = os.path.join(dst_pkg, 'sparsecore')
  os.mkdir(dst_sparsecore)
  for entry in os.listdir(src_sparsecore):
    if entry in _SKIP_SPARSECORE_ENTRIES:
      continue
    os.symlink(
        os.path.join(src_sparsecore, entry),
        os.path.join(dst_sparsecore, entry),
    )

  template_path = os.path.join(src_sparsecore, 'version.py.in')
  with open(template_path, encoding='utf-8') as f:
    rendered = render_version_file(f.read(), version_suffix, git_commit)
  with open(
      os.path.join(dst_sparsecore, 'version.py'), 'w', encoding='utf-8'
  ) as f:
    f.write(rendered)


def run_build(
    output_dir: str,
    version_suffix: str = '',
    git_commit: str = '',
    *,
    runfiles_root: str | None = None,
) -> str:
  """Builds the wheel using the python `build` package.

  Only a wheel is built. A source distribution made from the runfiles tree would
  hold the extension modules compiled for the current interpreter instead of
  their sources.

  Args:
    output_dir: wheel output directory.
    version_suffix: optional suffix appended to `_base_version`.
    git_commit: optional git commit SHA recorded in `__git_commit__`.
    runfiles_root: optional runfiles root override (defaults to the directory
      containing this script's parent `tools/` folder).

  Returns:
    Filename of the generated wheel.

  Raises:
    RuntimeError: if the build fails or its output cannot be parsed.
  """
  abs_output_dir = os.path.abspath(output_dir)
  logging.info('Building wheel in %s', abs_output_dir)
  if runfiles_root is None:
    runfiles_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
  logging.info('Runfiles root: %s', runfiles_root)

  with tempfile.TemporaryDirectory() as staging_dir:
    stage_package_root(runfiles_root, staging_dir, version_suffix, git_commit)
    env = os.environ.copy()
    existing_pythonpath = env.get('PYTHONPATH', '')
    env['PYTHONPATH'] = (
        f'{staging_dir}{os.pathsep}{existing_pythonpath}'
        if existing_pythonpath
        else staging_dir
    )
    process = run_process(
        [
            sys.executable,
            '-m',
            'build',
            '--wheel',
            '--no-isolation',
            '--outdir',
            abs_output_dir,
            staging_dir,
        ],
        cwd=staging_dir,
        env=env,
    )
  stdout = process.stdout
  logging.debug('Build output:\n%s', stdout)

  # Extract wheel information.
  build_info = re.search(r'Successfully built (?P<bdist>\S+\.whl)', stdout)
  if not build_info:
    raise RuntimeError('Unable to find the wheel in the build output.')

  return build_info['bdist']


def run_auditwheel_show(bdist_path: str) -> str:
  """Runs `auditwheel show` on the provided wheel file.

  Args:
    bdist_path: full path of the binary distribution wheel.

  Returns:
    Supported platform name `plat` from auditwheel.

  Raises:
    subprocess.CalledProcessError: if the command fails.
    RuntimeError: if we fail to parse the output of the command.
  """
  logging.info('Running auditwheel show on %s', bdist_path)
  process = run_process(
      [sys.executable, '-m', 'auditwheel', 'show', bdist_path],
  )
  stdout = process.stdout
  logging.debug(stdout)

  # Potentially fix wheel based on compatiability tag.
  auditwheel_info = re.search(
      r'This constrains the platform tag to "(?P<plat>[\w]+?)"', stdout
  )
  if not auditwheel_info:
    raise RuntimeError(
        f'Unable to determine auditwheel platform from output:\n {stdout}'
    )

  auditwheel_plat = auditwheel_info['plat']
  return auditwheel_plat


def run_auditwheel_repair(
    bdist_path: str, platform_tag: str, output_dir: str
) -> str:
  """Runs `auditwheel repair` on the provided wheel file.

  Args:
    bdist_path: full path of the original binary distribution wheel.
    platform_tag: auditwheel platform tag, e.g. manylinux2014_x86_64.
    output_dir: output directory for repaired wheels.

  Returns:
    Full path of the repaired wheel.

  Raises:
    subprocess.CalledProcessError: if the command fails.
    RuntimeError: if we fail to parse the output of the command.
  """
  logging.info(
      'Running auditwheel repair on %s with platform tag %s',
      bdist_path,
      platform_tag,
  )
  process = run_process(
      [
          sys.executable,
          '-m',
          'auditwheel',
          'repair',
          '--plat',
          platform_tag,
          '-w',
          output_dir,
          bdist_path,
      ],
  )
  # Auditwheel repair outputs to stderr.
  stderr = process.stderr
  logging.debug(stderr)

  auditwheel_info = re.search(
      r'Fixed-up wheel written to (?P<wheel>[\S]+)', stderr
  )
  if not auditwheel_info:
    raise RuntimeError(
        f'Unable to determine repaired wheel from auditwheel output:\n {stderr}'
    )

  return auditwheel_info['wheel']


def run_wheel_tags(bdist_path: str, python_tag: str, abi_tag: str) -> str:
  """Runs `wheel tags` on the provided wheel file.

  Args:
    bdist_path: full path of the original binary distribution wheel.
    python_tag: python tag, e.g. cp310.
    abi_tag: abi tag, e.g. cp310.

  Returns:
    The repaired wheel name.

  Raises:
    subprocess.CalledProcessError: if the command fails.
    RuntimeError: if we fail to parse the output of the command.
  """
  logging.info(
      'Running wheel tags on %s with tags %s-%s',
      bdist_path,
      python_tag,
      abi_tag,
  )
  process = run_process(
      [
          sys.executable,
          '-m',
          'wheel',
          'tags',
          '--python-tag',
          python_tag,
          '--abi-tag',
          abi_tag,
          '--remove',
          bdist_path,
      ],
  )
  stdout = process.stdout
  logging.debug(stdout)

  wheel_tags_info = re.search(r'(?P<wheel>[\S]+\.whl)', stdout)
  if not wheel_tags_info:
    raise RuntimeError(
        f'Unable to determine repaired wheel from auditwheel output:\n {stdout}'
    )

  return wheel_tags_info['wheel']


def main(argv: Sequence[str]) -> None:
  del argv

  if 'BUILD_WORKSPACE_DIRECTORY' in os.environ:
    logging.info(
        'Changing directory to %s', os.environ['BUILD_WORKSPACE_DIRECTORY']
    )
    os.chdir(os.environ['BUILD_WORKSPACE_DIRECTORY'])
  logging.info('Current directory: %s', os.getcwd())

  output_dir = _OUTPUT_DIR.value
  if not output_dir:
    output_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'dist'
    )

  logging.info('Platform: %s, %s', platform.system(), platform.machine())

  # Build wheel.
  bdist = run_build(
      output_dir,
      version_suffix=_VERSION_SUFFIX.value,
      git_commit=_GIT_COMMIT.value,
  )
  wheel_info = _extract_wheel_info(bdist)

  # Run auditwheel to check and repair compatibility.
  bdist_path = os.path.join(output_dir, bdist)
  auditwheel_plat = run_auditwheel_show(bdist_path)

  if auditwheel_plat != wheel_info['platform_tag']:
    repaired_path = run_auditwheel_repair(
        bdist_path, auditwheel_plat, output_dir
    )
    # Remove unrepaired wheel.
    if repaired_path != bdist_path:
      logging.debug('Removing unrepaired wheel: %s', bdist_path)
      os.remove(bdist_path)
      bdist_path = repaired_path

  # Run `wheel` to set the python and abi tags.
  tags = next(packaging.tags.sys_tags())
  bdist = run_wheel_tags(bdist_path, tags.interpreter, tags.abi)
  bdist_path = os.path.join(output_dir, bdist)

  logging.info('Final wheel: %s', bdist_path)


if __name__ == '__main__':
  app.run(main)
