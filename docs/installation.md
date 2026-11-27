# Installation and compatibility

ReproCore's distribution and import name are both `reprocore`. The audited
package version is `0.1.0`. Its PEP 517 backend is
`setuptools.build_meta` with `setuptools>=77.0.3`. The wheel ships the
`reprocore` package and its Python subpackages, including the synthetic
smoke module. A checkout or the local candidate source distribution also
provides the research runner scripts, configs, tests, reports, derived
evidence and figures. The historical corpus shards and checkpoints require
the local research archive. Both distributions declare the project's Apache
2.0 license and include its full text. Dependencies retain their upstream
terms.
[Package metadata](../pyproject.toml) · [Apache License 2.0](../LICENSE)

## Install or build locally

Use Python 3.12 for the verified workflow. From the checkout root, create
a new environment at a path of your choice. The commands below use `.venv`
and assume that path is unused. For a regular local installation, run
`.venv/bin/python -m pip install .`. For development and the full test suite
including plotting and Parquet tests, run
`.venv/bin/python -m pip install -e '.[dev,pilot]'`. Keep the quotes around
extras in shells such as zsh.

To build and install a wheel with your configured package source:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip wheel --no-deps --wheel-dir dist .
.venv/bin/python -m pip install dist/reprocore-0.1.0-py3-none-any.whl
.venv/bin/python -m pip check
.venv/bin/python -I -m reprocore.smoke_fixed_subspace
```

For an offline build and install, prepare an absolute path `$wheelhouse`
containing wheels for your platform: setuptools, the runtime requirements
and their transitive dependencies. Add `--no-index --find-links "$wheelhouse"`
to both pip commands. Keep pip's default build isolation. `--no-deps` on the
build command limits wheel output to ReproCore. Pip resolves runtime
dependencies at installation. PyTorch and some optional wheels can be
large when absent from the local cache.

Run `python -I -m reprocore.smoke_fixed_subspace` with the installed
environment's Python from any directory. Use its absolute path when working
outside the checkout. Python's `-I` ignores
`PYTHONPATH`, the current directory and user site-packages for this command.
For source use, `python -m scripts.smoke_fixed_subspace` from the checkout
root keeps the existing wrapper available. A direct source file invocation
such as `python scripts/smoke_fixed_subspace.py` starts module lookup in
`scripts/`. Install the package first or explicitly supply the checkout
with `PYTHONPATH` for that form.

## Dependencies

| Scope | Declared | Verified environment versions |
| --- | --- | --- |
| Python | `>=3.11,<3.13` | 3.12.16 |
| Runtime | PyTorch `>=2.4,<3` for tensor/model/optimizer code | 2.15.0 |
| Runtime | NumPy `>=1.26,<3` for training, RNG and checkpoint handling | 2.5.5 |
| Runtime | PyYAML `>=6,<7` for training config import and YAML parsing | 6.0.4 |
| `pilot` | PyArrow `>=18,<30` for pinned local Parquet shards | 26.0.1 in development |
| `pilot` | Matplotlib `>=3.9,<4` for research plots | 3.11.2 in development |
| `dev` | pytest `>=8,<10` and Ruff `>=0.9,<1` | 9.2.0 and 0.17.6 in development |
| Build | setuptools `>=77.0.3` | 84.2.1 with pip 26.3 |

Task 021 rebuilt the wheel from the inspected source distribution with
build isolation. PyTorch, NumPy and PyYAML were resolved from cached wheels
in a separate environment with system site-packages disabled. The package wheel's
`py3-none-any` tag describes ReproCore's own code. Runtime wheels still
depend on platform and interpreter availability. Candidate platform
verification covers CPU execution on macOS 27.2.1 arm64 (Apple M2).
Python 3.11, the dependency lower bounds, Windows, Linux, other macOS
versions, CUDA and MPS are unverified for this candidate. The pilot extras
were exercised in the existing development environment. A fresh offline
installation of the full pilot extra remains unverified. Both fixed-subspace
prototypes require dense FP32 CPU parameters.
[Task 021 verification](task021_release_candidate.md) ·
[Task 020 installation audit](task020_release_audit.md)
