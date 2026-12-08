"""Julia environment of the PowerModelsDistribution cross-checks (juliacall + juliapkg).

The Julia side is declared in ``juliapkg.json`` next to this module and resolved by juliapkg on
the first ``import juliacall`` (Julia itself is downloaded if no compatible one is found).
juliapkg finds that file by scanning every ``sys.path`` directory and its subdirectories, so
:func:`julia_main` puts the repository root there first. The package never imports this module:
only the cross-check tests do. Requires the ``julia`` extra.

Set up (resolve, install and precompile) from the repository root with
``uv run --extra julia python -m integrationtests.julia_env``.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

JULIA_PACKAGES = ("PowerModelsDistribution", "Ipopt", "JSON")
REPORTED_INDIRECT = ("JuMP", "InfrastructureModels", "MathOptInterface", "Ipopt_jll")
REPO_ROOT = Path(__file__).resolve().parent.parent


def julia_main() -> Any:
    """``juliacall.Main``, resolving and installing the Julia environment on first use."""
    # An absolute entry: a relative one ('' or '.') follows the working directory, which OpenDSS
    # changes on Compile.
    if str(REPO_ROOT) not in sys.path:
        sys.path.append(str(REPO_ROOT))
    try:
        from juliacall import Main
    except ImportError as exc:  # pragma: no cover - depends on the installed extras
        raise ImportError("Julia support needs the 'julia' extra: uv sync --extra julia") from exc
    return Main


def load_packages() -> Any:
    """Load the Julia packages of :data:`JULIA_PACKAGES` (precompiling them if needed)."""
    jl = julia_main()
    jl.seval(f"using {', '.join(JULIA_PACKAGES)}")
    return jl


def versions() -> dict[str, str]:
    """Versions of Julia and of the main packages of the resolved Julia environment."""
    jl = load_packages()
    jl.seval("import Pkg")
    deps = jl.seval("Dict(string(i.name) => string(i.version) for i in values(Pkg.dependencies()))")
    out = {"julia": str(jl.seval("string(VERSION)"))}
    for name in (*JULIA_PACKAGES, *REPORTED_INDIRECT):
        out[name] = str(deps[name]) if name in deps else "absent"
    return out


def setup() -> dict[str, float | str]:
    """Resolve, install and precompile the Julia environment; return versions and timings (s)."""
    t0 = time.perf_counter()
    julia_main()
    t1 = time.perf_counter()
    load_packages()
    t2 = time.perf_counter()
    report: dict[str, float | str] = dict(versions())
    report["seconds_resolve_and_start"] = t1 - t0
    report["seconds_load_packages"] = t2 - t1
    return report


def main() -> int:
    """Set up the Julia environment and print versions and timings; 1 without the extra."""
    try:
        report = setup()
    except ImportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for key, value in report.items():
        shown = f"{value:.1f} s" if isinstance(value, float) else value
        print(f"{key}: {shown}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
