# Installation

You need Python 3.11, 3.12 or 3.13 (v2.2.0 needs 3.11 or 3.12; 3.13 from the next release).
The power flow runs in OpenDSS through [DSS-Extensions](https://dss-extensions.org/)
(OpenDSSDirect.py), installed from PyPI with the package. Networks are downloaded afterwards with
`fetch` ([Networks](manual/networks.md#sources-and-the-cache)).

## From the repository

```bash
pip install "gridfm-datakit-distr @ git+https://github.com/gridfm/gridfm-datakit-distr.git@v2.2.0"
gridfm_datakit_distr version
```

`@v2.2.0` is the latest release; it writes data schema 2.1.0 (2.0.0 plus ZIP loads). The `main`
branch, which this documentation describes, writes data schema 2.3.0: 2.1.0 plus the phases and
connection of loads and generators (2.2.0), the ratings of each transformer winding, the source's
export price and the OPF's network state (2.3.0), and it reads 2.0.0 to 2.2.0 datasets.

Releases after v2.2.0 are to be published on PyPI as well. Once one is there,
`pip install gridfm-datakit-distr` installs it, and `pip install "gridfm-datakit-distr[opf]"` with
an extra; until then, install from the repository as above.

## For developers

With [uv](https://docs.astral.sh/uv/), which creates `.venv` with the versions pinned in `uv.lock`:

```bash
git clone https://github.com/gridfm/gridfm-datakit-distr.git
cd gridfm-datakit-distr
uv sync
uv run pytest -m "not slow and not julia"
```

Tests are in `tests/` (unit) and `integrationtests/` (catalog networks, golden files,
benchmarks). Markers: `slow` (> 10 s), `network_data` (needs fetched networks; skipped otherwise),
`conformance` (catalog networks), `perf` (benchmarks, run with `-m perf`), `julia` (needs Julia,
run with `DISTR_RUN_JULIA=1`). With `DISTR_REQUIRE_NETWORK_DATA=1`, as in CI, a `network_data`
test fails instead of skipping when its source is not fetched. Lint and types:
`uv run ruff check && uv run ruff format --check && uv run mypy`.

## Optional extras

| Extra | Install | For |
|---|---|---|
| `opf` | `pip install "gridfm-datakit-distr[opf] @ …"` or `uv sync --extra opf` | OPF labels (CasADi with its bundled Ipopt): [OPF labels](manual/opf.md) |
| `plots` | `pip install "gridfm-datakit-distr[plots] @ …"` | `stats --plots` |
| `croissant` | `pip install "gridfm-datakit-distr[croissant] @ …"`; for development, in its own environment: its type stubs break the project's type checking | `croissant <dataset> --validate`: validation with mlcroissant |
| `julia` | in a checkout: `uv sync --extra julia`, then `uv run --extra julia python -m integrationtests.julia_env` (installs and precompiles the Julia environment, prints its versions) | Julia 1.10 and PowerModelsDistribution (about 1 GB), only for the OPF cross-check tests |
| `docs` | `uv sync --extra docs` | this site: `uv run --extra docs mkdocs serve` |

With uv, run with the extras you use (`uv run --extra opf …`). With the `julia` extra installed,
always pass `--extra julia` to `uv run` and `uv sync`, or uv removes juliacall from the
environment.

## Working copies on network shares

If the working copy is on a share without symlinks, hard links, `chmod` or read-write opens (SMB
through gvfs, for instance), keep what needs them on a local disk:

```bash
git clone --separate-git-dir "$HOME/git/gridfm-datakit-distr.git" <url> gridfm-datakit-distr
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/gridfm-datakit-distr"
export PYTEST_ADDOPTS="-o cache_dir=$HOME/.cache/gridfm-datakit-distr-dev/pytest"
git config core.fileMode false
```
