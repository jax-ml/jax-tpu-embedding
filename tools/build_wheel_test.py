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
import os
import pathlib
from unittest import mock
import zipfile
from absl.testing import absltest
from absl.testing import parameterized
from tools import build_wheel

_VERSION_TEMPLATE = (
    '_base_version = "0.3.0"\n'
    '_version_suffix = "${VERSION_SUFFIX}"\n'
    '__git_commit__ = "${GIT_COMMIT}"\n'
    '__version__ = _base_version + _version_suffix\n'
)

_PYPROJECT_TOML = (
    '[build-system]\n'
    'requires = ["setuptools"]\n'
    'build-backend = "setuptools.build_meta"\n\n'
    '[project]\n'
    'name = "jax_tpu_embedding"\n'
    'dynamic = ["version"]\n\n'
    '[tool.setuptools.dynamic]\n'
    'version = {attr = "jax_tpu_embedding.sparsecore.__version__"}\n\n'
    '[tool.setuptools.packages.find]\n'
    'include = ["jax_tpu_embedding*"]\n'
)


def _create_fake_runfiles(root: pathlib.Path) -> pathlib.Path:
  """Populates a minimal runfiles tree mirroring //tools:build_wheel."""
  (root / 'LICENSE').write_text('Apache-2.0\n', encoding='utf-8')
  (root / 'README.md').write_text('# test\n', encoding='utf-8')
  (root / 'pyproject.toml').write_text(_PYPROJECT_TOML, encoding='utf-8')

  sparsecore = root / 'jax_tpu_embedding' / 'sparsecore'
  (sparsecore / 'sub').mkdir(parents=True)
  (sparsecore / '__pycache__').mkdir()
  (sparsecore / '__pycache__' / 'stale.pyc').write_bytes(b'stale')
  (sparsecore / '__init__.py').write_text(
      'from jax_tpu_embedding.sparsecore import version\n'
      '__version__ = version.__version__\n',
      encoding='utf-8',
  )
  (sparsecore / 'version.py.in').write_text(_VERSION_TEMPLATE, encoding='utf-8')
  (sparsecore / 'version.py').write_text(
      build_wheel.render_version_file(_VERSION_TEMPLATE, '', ''),
      encoding='utf-8',
  )
  (sparsecore / 'sub' / '__init__.py').write_text('', encoding='utf-8')
  (sparsecore / 'sub' / 'mod.py').write_text('VALUE = 1\n', encoding='utf-8')

  spax = root / 'jax_tpu_embedding' / 'spax'
  spax.mkdir(parents=True)
  (spax / '__init__.py').write_text('', encoding='utf-8')
  (spax / 'mod.py').write_text('VALUE = 2\n', encoding='utf-8')
  return root


class BuildWheelTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name='empty',
          version_suffix='',
          git_commit='',
      ),
      dict(
          testcase_name='nightly',
          version_suffix='.dev20261223',
          git_commit='abc1234def5678',
      ),
      dict(
          testcase_name='release_candidate',
          version_suffix='rc1',
          git_commit='0123456789abcdef',
      ),
      dict(
          testcase_name='local_build_tag',
          version_suffix='dev20261223+local-1_a',
          git_commit='deadbeef-dirty',
      ),
  )
  def test_render_version_file(self, version_suffix: str, git_commit: str):
    rendered = build_wheel.render_version_file(
        _VERSION_TEMPLATE, version_suffix, git_commit
    )
    self.assertIn(f'_version_suffix = "{version_suffix}"', rendered)
    self.assertIn(f'__git_commit__ = "{git_commit}"', rendered)

  @parameterized.named_parameters(
      dict(
          testcase_name='suffix_quote',
          template=_VERSION_TEMPLATE,
          version_suffix='1" + "2',
          git_commit='',
          error_regex='Invalid version_suffix',
      ),
      dict(
          testcase_name='suffix_newline',
          template=_VERSION_TEMPLATE,
          version_suffix='rc1\n',
          git_commit='',
          error_regex='Invalid version_suffix',
      ),
      dict(
          testcase_name='commit_space',
          template=_VERSION_TEMPLATE,
          version_suffix='',
          git_commit='abc def',
          error_regex='Invalid git_commit',
      ),
      dict(
          testcase_name='missing_placeholder',
          template='_base_version = "0.3.0"\n',
          version_suffix='',
          git_commit='',
          error_regex='Missing placeholder',
      ),
  )
  def test_render_version_file_rejects_invalid_inputs(
      self,
      template: str,
      version_suffix: str,
      git_commit: str,
      error_regex: str,
  ):
    with self.assertRaisesRegex(ValueError, error_regex):
      build_wheel.render_version_file(template, version_suffix, git_commit)

  def test_stage_package_root_renders_version_without_touching_runfiles(self):
    runfiles = _create_fake_runfiles(
        pathlib.Path(self.create_tempdir().full_path)
    )
    staging = pathlib.Path(self.create_tempdir().full_path)
    original_version = (
        runfiles / 'jax_tpu_embedding' / 'sparsecore' / 'version.py'
    ).read_text(encoding='utf-8')

    build_wheel.stage_package_root(
        str(runfiles), str(staging), '.dev20261223', 'abc1234'
    )

    staged_sparsecore = staging / 'jax_tpu_embedding' / 'sparsecore'
    staged_version = staged_sparsecore / 'version.py'
    self.assertTrue(staged_version.is_file())
    self.assertFalse(staged_version.is_symlink())
    self.assertIn(
        '_version_suffix = ".dev20261223"',
        staged_version.read_text(encoding='utf-8'),
    )
    self.assertIn(
        '__git_commit__ = "abc1234"',
        staged_version.read_text(encoding='utf-8'),
    )
    self.assertFalse((staged_sparsecore / 'version.py.in').exists())
    self.assertFalse((staged_sparsecore / '__pycache__').exists())
    self.assertEqual(
        original_version,
        (
            runfiles / 'jax_tpu_embedding' / 'sparsecore' / 'version.py'
        ).read_text(encoding='utf-8'),
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='release',
          version_suffix='',
          git_commit='1111aaa',
          expected_version='0.3.0',
      ),
      dict(
          testcase_name='nightly_dot',
          version_suffix='.dev20261223',
          git_commit='2222bbb',
          expected_version='0.3.0.dev20261223',
      ),
      dict(
          testcase_name='local_no_dot',
          version_suffix='dev20261223',
          git_commit='3333ccc',
          expected_version='0.3.0.dev20261223',
      ),
      dict(
          testcase_name='release_candidate',
          version_suffix='rc1',
          git_commit='4444ddd',
          expected_version='0.3.0rc1',
      ),
  )
  def test_run_build_stamps_wheel_and_shadows_runfiles_pythonpath(
      self,
      version_suffix: str,
      git_commit: str,
      expected_version: str,
  ):
    runfiles = _create_fake_runfiles(
        pathlib.Path(self.create_tempdir().full_path)
    )
    work_dir = pathlib.Path(self.create_tempdir().full_path)
    original_version = (
        runfiles / 'jax_tpu_embedding' / 'sparsecore' / 'version.py'
    ).read_text(encoding='utf-8')
    prev_cwd = os.getcwd()
    os.chdir(work_dir)
    self.addCleanup(os.chdir, prev_cwd)

    existing_pythonpath = os.environ.get('PYTHONPATH', '')
    shadowed_pythonpath = (
        f'{runfiles}{os.pathsep}{existing_pythonpath}'
        if existing_pythonpath
        else str(runfiles)
    )
    with mock.patch.dict(os.environ, {'PYTHONPATH': shadowed_pythonpath}):
      wheel_name = build_wheel.run_build(
          'dist',
          version_suffix=version_suffix,
          git_commit=git_commit,
          runfiles_root=str(runfiles),
      )

    self.assertStartsWith(wheel_name, f'jax_tpu_embedding-{expected_version}-')
    wheel_path = work_dir / 'dist' / wheel_name
    self.assertTrue(wheel_path.is_file())
    with zipfile.ZipFile(wheel_path) as archive:
      names = set(archive.namelist())
      self.assertIn('jax_tpu_embedding/sparsecore/sub/mod.py', names)
      self.assertIn('jax_tpu_embedding/spax/mod.py', names)
      self.assertNotIn('jax_tpu_embedding/sparsecore/version.py.in', names)
      metadata = archive.read(
          f'jax_tpu_embedding-{expected_version}.dist-info/METADATA'
      ).decode('utf-8')
      self.assertIn(f'Version: {expected_version}\n', metadata)
      packaged_version = archive.read(
          'jax_tpu_embedding/sparsecore/version.py'
      ).decode('utf-8')
      self.assertIn(f'_version_suffix = "{version_suffix}"', packaged_version)
      self.assertIn(f'__git_commit__ = "{git_commit}"', packaged_version)

    self.assertEqual(
        original_version,
        (
            runfiles / 'jax_tpu_embedding' / 'sparsecore' / 'version.py'
        ).read_text(encoding='utf-8'),
    )


if __name__ == '__main__':
  absltest.main()
