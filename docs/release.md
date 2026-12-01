# Build and publish a release

RAGBench requires Python 3.11 or newer. The distribution, import, and CLI use
the name `ragbench`. After publication, install or upgrade with
`python -m pip install --upgrade ragbench`. The repository and source
distribution supply the sample configs and datasets. Contributors can install
from the checkout with `python -m pip install -e .`.

Update the version in `pyproject.toml` and add an entry to [the changelog](../CHANGELOG.md).
Use [Semantic Versioning](https://semver.org/) for the documented API. Use patch
versions for compatible fixes, minor versions for compatible features, and major
versions for incompatible changes. Retain a suite report from the deployed
version when evaluating an upgrade.

## Build and verify

From a clean working tree and virtual environment, run:

```sh
python -m pip install build twine
python -m build
python -m twine check --strict dist/*
```

[GitHub Actions](../.github/workflows/ci.yml) installs the wheel and source
distribution in separate clean environments, checks dependencies, and runs
`ragbench suite --config configs/example-suite.yaml` from each installation.
Keep the exact artifacts that passed these checks.

## Publish with GitHub Actions

1. Confirm rights to publish and choose the distribution license. The current
   metadata reserves rights. Confirm name acceptance on PyPI and TestPyPI.
   A missing project page can still correspond to a reserved name.
2. Register `release.yml` as a Trusted Publisher in each index for the
   repository. Use GitHub environments named `testpypi` and `pypi`.
   Set the production environment's release-ref restrictions and reviewer
   protection as appropriate. [PyPI Trusted Publishing](https://docs.pypi.org/trusted-publishers/)
3. Dispatch **Publish Python distribution** on the release ref. The workflow
   builds the artifacts, uploads them to TestPyPI, installs the staged package,
   and runs the sample suite. To rehearse a TestPyPI-only release, use a
   pre-release version and leave `publish_to_pypi` disabled.
4. Dispatch the stable release with `publish_to_pypi` enabled. Production uses
   the same built artifacts after the TestPyPI smoke test. Verify the PyPI install
   in a fresh environment and record the release date in the changelog.
   [TestPyPI guide](https://packaging.python.org/en/latest/guides/using-testpypi/)

## Checkpoint 11 status

Both 1.0.0 distributions passed local clean-install checks. PyPI's project page
and JSON endpoint returned 404 for `ragbench` on December 1, 2026. An older
project description reports a name collision, so index-side acceptance remains
unverified. The publishing workflow awaits the maintainer's license decision
and Trusted Publisher setup.
