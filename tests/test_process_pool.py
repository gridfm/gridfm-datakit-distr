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


COUNT_SCRIPT = """\
import sys
from pathlib import Path
sys.path.insert(0, {repo!r})
from gridfm_datakit_distr.solve import executor

LOG = Path({log!r})
real = executor.generate_variant

def counting(network, targets, spec, seed, k, **kwargs):
    with LOG.open("a") as f:
        f.write(f"{{network.id}} {{k}}\\n")
    return real(network, targets, spec, seed, k, **kwargs)

executor.generate_variant = counting  # module level: spawned workers re-import this script

from tests.test_executor import CONFIG, catalog
from gridfm_datakit_distr.config.schema import GenerationConfig
from gridfm_datakit_distr.solve.executor import generate
import copy

if __name__ == "__main__":
    root = Path({root!r})
    data = copy.deepcopy(CONFIG)
    data["networks"]["include"] = ["t/feeder"]  # one network
    data["variants"]["n_variants"] = 4
    data["settings"]["num_processes"] = 2
    data["settings"]["chunk_size"] = 2  # 5 scenarios: 3 chunks per variant
    generate(GenerationConfig.model_validate(data), root / "out", catalog=catalog(root), root=root)
"""


def test_chunks_of_a_variant_compile_it_once_on_one_worker(tmp_path: Path) -> None:
    """4 variants x 3 chunks on 2 workers with variant affinity: each variant is compiled once
    (its chunks share the worker's slot), not once per chunk, and the dataset is complete."""
    import copy

    from gridfm_datakit_distr.config.schema import GenerationConfig
    from gridfm_datakit_distr.io.manifest import Manifest
    from gridfm_datakit_distr.solve.executor import generate
    from tests.test_executor import CONFIG, catalog, same_dataset

    repo = str(Path(__file__).resolve().parents[1])
    log = tmp_path / "compilations.log"
    script = tmp_path / "make.py"
    script.write_text(COUNT_SCRIPT.format(repo=repo, log=str(log), root=str(tmp_path)))
    done = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, timeout=600, cwd=tmp_path
    )
    assert done.returncode == 0, done.stderr[-2000:]
    compiled = [line.split() for line in log.read_text().splitlines()]
    assert sorted(k for _, k in compiled) == ["0", "1", "2", "3"]  # each variant exactly once
    assert {network for network, _ in compiled} == {"t/feeder"}
    manifest = Manifest.load(tmp_path / "out")
    assert len(manifest.units) == 4 * 3  # 4 variants x 3 chunks
    assert {u.status for u in manifest.units.values()} == {"done"}
    # the same dataset as one process generates
    data = copy.deepcopy(CONFIG)
    data["networks"]["include"] = ["t/feeder"]
    data["variants"]["n_variants"] = 4
    data["settings"]["chunk_size"] = 2
    full = tmp_path / "full"
    generate(GenerationConfig.model_validate(data), full, catalog=catalog(tmp_path), root=tmp_path)
    same_dataset(full, tmp_path / "out")
