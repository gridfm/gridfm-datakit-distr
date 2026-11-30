"""``generate`` with several processes from a Python script (spawned workers)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = """\
import sys
from pathlib import Path
sys.path.insert(0, {repo!r})
from gridfm_datakit_distr.solve.executor import generate
from tests.test_executor import catalog, config

root = Path({root!r})
{body}
"""
CALL = "generate(config(num_processes=2), root / 'out', catalog=catalog(root), root=root)"


OPF_CALL = (
    "from tests.circuits import opf_catalog\n"
    "    from tests.test_opf_labels import config as opf\n"
    "    cfg = opf(**{'networks.include': ['t/lv'], 'settings.num_processes': 2,\n"
    "                 'variants.n_variants': 2, 'settings.chunk_size': 4})\n"
    "    generate(cfg, root / 'out', catalog=opf_catalog(root), root=root)"
)


def run(tmp_path: Path, guarded: bool, call: str = CALL) -> subprocess.CompletedProcess[str]:
    body = f"if __name__ == '__main__':\n    {call}\n" if guarded else call + "\n"
    repo = str(Path(__file__).resolve().parents[1])
    script = tmp_path / "make.py"
    script.write_text(SCRIPT.format(repo=repo, root=str(tmp_path), body=body))
    return subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, timeout=600, cwd=tmp_path
    )


def test_a_guarded_script_generates_with_two_processes(tmp_path: Path) -> None:
    done = run(tmp_path, guarded=True)
    assert done.returncode == 0, done.stderr[-2000:]
    assert (tmp_path / "out" / "manifest.json").exists()


def test_an_unguarded_script_is_told_why_its_workers_died(tmp_path: Path) -> None:
    """Spawned workers import the script again; without the guard each one calls ``generate``
    while starting and dies, and the pool breaks: the error says what to do."""
    done = run(tmp_path, guarded=False)
    assert done.returncode != 0
    assert "GenerationError" in done.stderr
    assert "if __name__ == '__main__'" in done.stderr


def test_opf_labels_with_two_processes(tmp_path: Path) -> None:
    """The OPF in spawned workers (each imports CasADi and builds its problems)."""
    pytest.importorskip("casadi")
    done = run(tmp_path, guarded=True, call=OPF_CALL)
    assert done.returncode == 0, done.stderr[-2000:]
    assert list((tmp_path / "out" / "opf" / "opf_meta").glob("part-*.parquet"))
