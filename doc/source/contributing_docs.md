# Writing and building the documentation

This page is about the tools: the formats of the pages, the place of the notebooks,
the build and the checks. {doc}`documentation_levels` gives the rules on the content.
This page is written in MyST Markdown, the others in reStructuredText.

## Pages

A page is a file in `doc/source/`, with an entry in a toctree of `index.rst` or of the page of
its topic. Two formats are accepted:

reStructuredText (`.rst`)
: the format of the existing pages, which stay in it, and of the docstrings.

MyST Markdown (`.md`)
: an option for a new page. It has the directives and roles of Sphinx, so both formats link to each
  other and to the API.

| | reStructuredText | MyST Markdown |
|---|---|---|
| link to a page | `` :doc:`overview` `` | `` {doc}`overview` `` |
| link to the API | `` :func:`.fuse_model` `` | `` {func}`.fuse_model` `` |
| equation in the text | `` `\Delta t` `` | `$\Delta t$` |
| displayed equation | `.. math::` | `$$ ... $$` |
| code | ``` ``dt`` ``` | `` `dt` `` |

In an `.rst` page and in the docstrings, text between single backquotes is an equation; in an `.md`
page it is code. A displayed equation takes a label after the closing `$$`:

```markdown
$$
\Delta \boldsymbol{u} = \Delta t_{n+1} \, \boldsymbol{v}_{n+1/2}
$$ (doc-example)

:::{note}
Equation {eq}`doc-example` is a part of the increment of {doc}`explicit_integration`.
:::
```

which gives

$$
\Delta \boldsymbol{u} = \Delta t_{n+1} \, \boldsymbol{v}_{n+1/2}
$$ (doc-example)

:::{note}
Equation {eq}`doc-example` is a part of the increment of {doc}`explicit_integration`.
:::

## Notebooks

A notebook goes to `notebooks/` at the root of the repository, with its data in `notebooks/data/`.
`doc/source/notebooks` is a symbolic link to that folder, so no other file is needed: add a row to the
table of {doc}`worked_examples` and an entry `notebooks/<name>` to its toctree.

- Store the notebook with its outputs. The build does not execute it (`nb_execution_mode = "off"`),
  because some cells need a GPU, a compiler or minutes of run time.
- Start it with one title (`#`) and use `##` for the sections.
- Link to a page with its relative path, such as `[energies](../energies.rst)`.

On Windows, git makes the symbolic link only with `core.symlinks` set to `true`.

## Building the site

Use an environment of its own, with Python 3.11. From the root of the repository:

```bash
python3.11 -m venv ~/venv_crashproof_docs
source ~/venv_crashproof_docs/bin/activate
python -m pip install -r requirements_doc.txt
python -m sphinx -b html -W --keep-going doc/source build/html
```

The first page is `build/html/index.html`. `-W` makes warnings errors, and `--keep-going` lists all of
them. The API pages import `crashproof`, which compiles nothing: no compiler or GPU is needed.

`requirements_doc.txt` holds the versions of all the packages. To update them, install the new
versions, build the site, and write the output of `python -m pip freeze` to the file, keeping its line
with the index of the CPU builds of torch.

## Checks

- The docstrings and the comments of `csrc/`: `python tools/doc_audit.py`, or
  `python tools/doc_audit.py --list <file>` for the gaps of one file, see
  {doc}`documentation_levels`.
- The finished modules: `python -m pytest tests/test_doc_levels.py` (`pytest` is not in
  `requirements_doc.txt`).
- The pages: the build above. On GitHub, `.github/workflows/auto_doc.yml` repeats it on every push to
  `main` and on every release tag, and publishes it on the documentation site.

## Versions of the site

The site keeps the documentation of every release beside that of the main branch. Each
version has its own folder, stored in the `gh-pages` branch:

- `dev/` is rebuilt from every push to `main`, so it always matches the main branch;
- `X.Y.Z/` is built once, when the release tag `X.Y.Z` is pushed, and is kept when later
  versions are built.

After each build, `tools/docs_versions.py` rewrites the files at the root of the site: the list
of the version switcher in the navigation bar (`versions.json`), the start page, which opens the
newest release (or `dev/` while there is none), and a 404 page that sends links of the earlier
single-version site to `dev/`. A banner warns readers of `dev/` and of older releases that they
are not reading the newest release. `DOC_VERSION` names the folder of a build; a local build
is `dev`.

To publish the documentation of a release, push its tag, for example `git tag 0.1.0` and
`git push origin 0.1.0`; the tag must have the form `X.Y.Z`, optionally with a suffix such as
`0.2.0rc1`, which is listed but never opened by default.
