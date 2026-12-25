"""Index of the versioned documentation site.

The documentation site keeps one folder per documented version: ``dev/`` is
built from the main branch, and each release tag ``X.Y.Z`` has its own folder
``X.Y.Z/``, which is never rebuilt once the tag is published. After a build
has been copied into its folder, this script rewrites the files at the root
of the site from the folders present:

- ``versions.json``, read by the version switcher of the theme. The newest
  release is the preferred version; the banner of the theme warns readers of
  ``dev/`` and of older releases.
- ``index.html``, which sends readers to the newest release, or to ``dev/``
  while there is no release.
- ``404.html``, which sends a link of the earlier single-version site, such
  as ``/crashproof/api.html``, to the same page in ``dev/``.
- ``.nojekyll``, so that folders starting with an underscore are served.

Usage::

    python tools/docs_versions.py SITE_DIR [BASE_URL]

with ``SITE_DIR`` the checked-out site (the ``gh-pages`` branch) and
``BASE_URL`` the address of the site, by default
``https://saullocastro.github.io/crashproof/``.

"""
import json
import os
import re
import sys

BASE_URL = 'https://saullocastro.github.io/crashproof/'

#: folder names of releases: X.Y.Z, optionally with a pre-release suffix
RELEASE = re.compile(r'^(\d+)\.(\d+)\.(\d+)(.*)$')


def release_key(name):
    """Sort key of a release folder name.

    Parameters
    ----------
    name : str
        Folder name of the form ``X.Y.Z`` or ``X.Y.Zsuffix``, for example
        ``0.2.0`` or ``0.2.0rc1``.

    Returns
    -------
    tuple
        ``(X, Y, Z, final, suffix)``, where ``final`` is 1 for a name without
        a suffix, so that ``0.2.0`` sorts after ``0.2.0rc1``.

    """
    m = RELEASE.match(name)
    x, y, z, suffix = int(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4)
    return (x, y, z, 0 if suffix else 1, suffix)


def find_versions(site):
    """Documented versions present in the site.

    Parameters
    ----------
    site : str
        Root folder of the site.

    Returns
    -------
    releases : list of str
        Release folders, newest first.
    has_dev : bool
        True if the folder ``dev`` is present.

    """
    names = [n for n in os.listdir(site)
             if os.path.isfile(os.path.join(site, n, 'index.html'))]
    releases = sorted((n for n in names if RELEASE.match(n)), key=release_key, reverse=True)
    return releases, 'dev' in names


def switcher_entries(releases, has_dev, base_url):
    """Entries of ``versions.json`` for the version switcher.

    Parameters
    ----------
    releases : list of str
        Release folders, newest first.
    has_dev : bool
        True if the folder ``dev`` is present.
    base_url : str
        Address of the site, ending with ``/``.

    Returns
    -------
    list of dict
        One entry per version, ``dev`` first, with the keys ``name``,
        ``version`` and ``url``. The newest final release (one without a
        pre-release suffix) also has ``preferred``; without one, the newest
        release has it; without any release, no entry has it.

    """
    finals = [r for r in releases if release_key(r)[3] == 1]
    preferred = finals[0] if finals else (releases[0] if releases else None)
    entries = []
    if has_dev:
        entries.append({'name': 'dev (main branch)', 'version': 'dev', 'url': base_url + 'dev/'})
    for r in releases:
        entry = {'name': r + (' (latest release)' if r == preferred else ''),
                 'version': r, 'url': base_url + r + '/'}
        if r == preferred:
            entry['preferred'] = True
        entries.append(entry)
    return entries


def redirect_page(target):
    """HTML page that sends the reader to another address at once.

    Parameters
    ----------
    target : str
        Address to send the reader to.

    Returns
    -------
    str
        The page.

    """
    return ('<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
            '<title>CrashProof documentation</title>\n'
            f'<meta http-equiv="refresh" content="0; url={target}">\n'
            f'<link rel="canonical" href="{target}">\n</head>\n<body>\n'
            f'<p>The documentation is at <a href="{target}">{target}</a>.</p>\n'
            '</body>\n</html>\n')


def not_found_page(versions, base_url):
    """``404.html`` that sends links of the single-version site to ``dev/``.

    Parameters
    ----------
    versions : list of str
        Folder names of all documented versions.
    base_url : str
        Address of the site, ending with ``/``.

    Returns
    -------
    str
        The page. A path whose first folder is a documented version is a
        missing page and gets a plain message; any other path is sent to the
        same path under ``dev/``.

    """
    prefix = re.sub(r'^https?://[^/]+', '', base_url)
    return ('<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
            '<title>Page not found - CrashProof documentation</title>\n<script>\n'
            f'var prefix = {json.dumps(prefix)};\n'
            f'var versions = {json.dumps(sorted(versions))};\n'
            'var path = window.location.pathname;\n'
            'if (path.indexOf(prefix) === 0) {\n'
            '  var rest = path.slice(prefix.length);\n'
            '  var first = rest.split("/")[0];\n'
            '  if (versions.indexOf(first) < 0 && versions.indexOf("dev") >= 0) {\n'
            '    window.location.replace(prefix + "dev/" + rest + window.location.hash);\n'
            '  }\n'
            '}\n</script>\n</head>\n<body>\n'
            f'<p>Page not found. See the <a href="{base_url}">CrashProof documentation</a>.</p>\n'
            '</body>\n</html>\n')


def update_site(site, base_url=BASE_URL):
    """Rewrite the root files of the site from the version folders present.

    Parameters
    ----------
    site : str
        Root folder of the site.
    base_url : str, optional
        Address of the site, ending with ``/``.

    Returns
    -------
    list of dict
        The entries written to ``versions.json``.

    """
    releases, has_dev = find_versions(site)
    entries = switcher_entries(releases, has_dev, base_url)
    with open(os.path.join(site, 'versions.json'), 'w') as f:
        json.dump(entries, f, indent=2)
        f.write('\n')
    preferred = [e for e in entries if e.get('preferred')]
    target = preferred[0]['url'] if preferred else base_url + 'dev/'
    with open(os.path.join(site, 'index.html'), 'w') as f:
        f.write(redirect_page(target))
    versions = releases + (['dev'] if has_dev else [])
    with open(os.path.join(site, '404.html'), 'w') as f:
        f.write(not_found_page(versions, base_url))
    open(os.path.join(site, '.nojekyll'), 'w').close()
    return entries


if __name__ == '__main__':
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    for e in update_site(*sys.argv[1:]):
        print(e['version'], e['url'], 'preferred' if e.get('preferred') else '')
