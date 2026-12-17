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
release = ''


# -- General configuration ---------------------------------------------------

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.autosummary',
    'numpydoc',
    'sphinx.ext.mathjax',
    'nbsphinx',
    'nbsphinx_link',
]

templates_path = ['_templates']

exclude_patterns = ['_build', '**.ipynb_checkpoints']

default_role = 'math'

autosummary_generate = True

# NOTE the lists of methods of the classes are not tables of contents, whose
#      entries would require a page for each method
numpydoc_class_members_toctree = False
numpydoc_show_class_members = False

# NOTE notebooks are stored with their outputs (level 4); never executed here
nbsphinx_execute = 'never'

# -- Options for HTML output -------------------------------------------------

html_theme = 'pydata_sphinx_theme'
html_title = 'CrashProof: explicit finite element solver for crash and crush, on GPU and CPU'
