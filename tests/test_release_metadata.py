"""The version is written in several places, and PyPI keeps the README of a release for good."""
from datetime import date
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]


def _read(name):
    return (ROOT / name).read_text(encoding='utf-8')


class ReleaseMetadata(unittest.TestCase):
    def test_version_is_the_same_everywhere(self):
        version = re.search(r'^version = "(.+)"$', _read('pyproject.toml'), re.M).group(1)
        self.assertEqual(re.search(r'^__version__ = "(.+)"$', _read('src/fvr/__init__.py'), re.M).group(1), version)
        self.assertEqual(re.search(r'^version: "(.+)"$', _read('CITATION.cff'), re.M).group(1), version)
        self.assertEqual(re.search(r'^## (\d\S*)', _read('CHANGELOG.md'), re.M).group(1), version)
        self.assertIn(f'**Diff-FVR v{version}**', _read('docs/METHOD_NAMING.md'))

    def test_release_date_is_the_same_everywhere(self):
        day = date.fromisoformat(re.search(r'^date-released: "(.+)"$', _read('CITATION.cff'), re.M).group(1))
        words = f'{day.day} {day:%B %Y}'
        self.assertEqual(re.search(r'^## \S+ \((.+)\)', _read('CHANGELOG.md'), re.M).group(1), words)
        self.assertIn(f'released {words}:', _read('docs/METHOD_NAMING.md'))

    def test_readme_pairs_the_package_with_its_own_example(self):
        version = re.search(r'^version = "(.+)"$', _read('pyproject.toml'), re.M).group(1)
        readme = _read('README.md')
        self.assertIn(f'pip install "diff-fvr[registration]=={version}"', readme)
        self.assertIn(f'https://raw.githubusercontent.com/pareelamre/diff-fvr/v{version}/examples/register_two_xrays.py', readme)

    def test_examples_use_the_installed_package(self):
        for path in (ROOT / 'examples').glob('*.py'):  # a downloaded example must not import from a folder next to it
            self.assertNotIn('sys.path', path.read_text(encoding='utf-8'), path.name)

    def test_only_the_tag_of_this_version_can_be_published(self):
        workflow = _read('.github/workflows/publish.yml')
        self.assertLess(workflow.index('"refs/tags/v$version"'), workflow.index('gh-action-pypi-publish'))
        self.assertNotIn('skip-existing', workflow)

    def test_readme_links_work_outside_the_repository(self):
        links = re.findall(r'\]\(([^)\s]+)\)', _read('README.md'))
        self.assertGreater(len(links), 20)
        self.assertEqual([link for link in links if not link.startswith(('https://', '#'))], [])

    def test_readme_links_into_this_repository_exist(self):
        base = r'https://(?:github\.com/pareelamre/diff-fvr/blob|raw\.githubusercontent\.com/pareelamre/diff-fvr)/main/([^)\s#]+)'
        paths = re.findall(base, _read('README.md'))
        self.assertGreater(len(paths), 10)
        self.assertEqual([path for path in paths if not (ROOT / path).exists()], [])


if __name__ == '__main__':
    unittest.main()
