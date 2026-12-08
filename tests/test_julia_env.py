"""The Julia environment of the cross-checks stays declared where juliapkg finds it (no Julia)."""

from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path

import pytest

from integrationtests import julia_env

DEPS_FILE = Path(julia_env.__file__).with_name("juliapkg.json")


def test_juliapkg_json_pins_julia_and_every_reported_package() -> None:
    deps = json.loads(DEPS_FILE.read_text(encoding="utf-8"))
    assert deps["julia"].startswith("=")
    for name in (*julia_env.JULIA_PACKAGES, *julia_env.REPORTED_INDIRECT):
        assert deps["packages"][name]["version"].startswith("="), name


def test_julia_main_makes_juliapkg_find_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    juliapkg_deps = pytest.importorskip("juliapkg.deps")

    def found() -> set[str]:
        return {os.path.realpath(f) for f in juliapkg_deps.deps_files()}

    here = os.path.realpath(DEPS_FILE)
    root = julia_env.REPO_ROOT
    monkeypatch.setattr(sys, "path", [p for p in sys.path if Path(p or ".").resolve() != root])
    assert here not in found()
    fake = types.ModuleType("juliacall")
    fake.Main = object()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "juliacall", fake)
    assert julia_env.julia_main() is fake.Main
    assert here in found()
    _, packages = juliapkg_deps.find_requirements()
    assert {*julia_env.JULIA_PACKAGES, *julia_env.REPORTED_INDIRECT} <= {p.name for p in packages}
