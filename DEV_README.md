# Hirundo Python SDK Development

This repo contains the source code for the Hirundo Python SDK.

## Usage

For SDK usage, see:

- Documentation site: [https://docs.hirundo.io/](https://docs.hirundo.io/)
- Example notebooks: [notebooks/](notebooks/)

The minimum supported version is CPython 3.11.5. CI tests through CPython 3.14.

## Development workflow

Before opening a PR, install dev dependencies and run Ruff:

```bash
ruff check
ruff format
```

### Install dev dependencies

[Install uv 0.13.4 or newer](https://docs.astral.sh/uv/getting-started/installation/) to manage the development environment.

Then you can install the dependencies with:

```bash
uv sync --all-groups
```

### Install `git` hooks (optional)

```bash
pre-commit install
```

### Build the package

```bash
python -m build
```

### Documentation

We use `sphinx` to generate our documentation. Note: If you want to manually create the HTML files from your documentation, you must install the `dev` dependency group.

#### Documentation releases

Documentation releases are published via GitHub Actions when changes are merged to `main`.

### PyPI releases

New versions of `hirundo` are released via a GitHub Actions workflow that opens a PR with the new version. The package is published to PyPI when that PR is merged.
