"""Root files of the versioned documentation site (tools/docs_versions.py)."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))

import docs_versions  # noqa: E402

BASE = 'https://example.org/crashproof/'


def _site(tmp_path, names):
    for n in names:
        os.makedirs(tmp_path / n)
        (tmp_path / n / 'index.html').write_text('x')
    os.makedirs(tmp_path / '_static')  # not a version: no index.html
    return str(tmp_path)


def test_dev_only(tmp_path):
    site = _site(tmp_path, ['dev'])
    entries = docs_versions.update_site(site, BASE)
    assert entries == [{'name': 'dev (main branch)', 'version': 'dev', 'url': BASE + 'dev/'}]
    assert 'url=' + BASE + 'dev/' in (tmp_path / 'index.html').read_text()
    assert (tmp_path / '.nojekyll').exists()


def test_releases_sorted_and_preferred(tmp_path):
    site = _site(tmp_path, ['dev', '0.1.0', '0.10.0', '0.2.0', '0.11.0rc1'])
    entries = docs_versions.update_site(site, BASE)
    assert [e['version'] for e in entries] == ['dev', '0.11.0rc1', '0.10.0', '0.2.0', '0.1.0']
    preferred = [e['version'] for e in entries if e.get('preferred')]
    assert preferred == ['0.10.0']  # the newest final release, not the release candidate
    assert json.loads((tmp_path / 'versions.json').read_text()) == entries
    assert 'url=' + BASE + '0.10.0/' in (tmp_path / 'index.html').read_text()


def test_only_prerelease_is_preferred(tmp_path):
    site = _site(tmp_path, ['dev', '0.1.0rc1'])
    entries = docs_versions.update_site(site, BASE)
    assert [e['version'] for e in entries if e.get('preferred')] == ['0.1.0rc1']


def test_not_found_page_sends_old_links_to_dev(tmp_path):
    site = _site(tmp_path, ['dev', '0.1.0'])
    docs_versions.update_site(site, BASE)
    page = (tmp_path / '404.html').read_text()
    assert 'var prefix = "/crashproof/";' in page
    assert 'var versions = ["0.1.0", "dev"];' in page
