# Configuration file for the Sphinx documentation builder.
#
# Build from doc/ with
#     python -m sphinx -b html source build/html
# The package is imported from the repository root (no installation needed);
# importing it does not compile the C++/CUDA extension, which is built only
# when a FusedSolver is created.

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))


# -- Project information -----------------------------------------------------

project = 'CrashProof'
copyright = '2026, Saullo G. P. Castro'
author = 'Saullo G. P. Castro'

import crashproof  # noqa: E402

release = crashproof.__version__
version = release

# NOTE the site keeps one folder per documented version: dev/ is built from the
#      main branch, and every release tag X.Y.Z gets its own folder X.Y.Z/ (see
#      .github/workflows/auto_doc.yml and tools/docs_versions.py). DOC_VERSION
#      names the folder of this build; a local build is 'dev'.
doc_version = os.environ.get('DOC_VERSION', 'dev')
site_url = 'https://saullocastro.github.io/crashproof/'


# -- General configuration ---------------------------------------------------

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.autosummary',
    'numpydoc',
    'sphinx.ext.mathjax',
    'myst_nb',
]

# NOTE formats of the pages: reStructuredText, MyST Markdown and notebooks
source_suffix = {
    '.rst': 'restructuredtext',
    '.md': 'myst-nb',
    '.ipynb': 'myst-nb',
}

templates_path = ['_templates']

exclude_patterns = ['_build', '**.ipynb_checkpoints']

default_role = 'math'

autosummary_generate = True

# NOTE the lists of methods of the classes are not tables of contents, whose
#      entries would require a page for each method
numpydoc_class_members_toctree = False
numpydoc_show_class_members = False

# NOTE notebooks are stored with their outputs (level 4); never executed here.
#      doc/source/notebooks is a symbolic link to notebooks/ at the root
nb_execution_mode = 'off'

myst_enable_extensions = ['dollarmath', 'amsmath', 'colon_fence', 'deflist']
# NOTE $$...$$ inside a paragraph is a displayed equation, as in Jupyter
myst_dmath_double_inline = True

# -- Options for HTML output -------------------------------------------------

html_theme = 'pydata_sphinx_theme'
html_title = 'CrashProof: explicit finite element solver for crash and crush, on GPU and CPU'

# NOTE the version switcher reads versions.json at the root of the site, which
#      the workflow writes; the banner warns readers of dev/ and of old releases
#      that they are not reading the latest release
html_theme_options = {
    'switcher': {
        'json_url': site_url + 'versions.json',
        'version_match': doc_version,
    },
    'navbar_end': ['version-switcher', 'theme-switcher', 'navbar-icon-links'],
    'show_version_warning_banner': True,
    'check_switcher': False,
}
