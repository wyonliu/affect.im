"""Run the installed entry point outside the checkout."""
import json
import subprocess
import sys
from pathlib import Path


def run_cli(directory, *args):
    executable = Path(sys.executable).parent / "affect-heart"
    return subprocess.run([executable, *args], cwd=directory, text=True,
                          capture_output=True, check=True, timeout=60).stdout


def test_demo_entrypoint(tmp_path):
    output = run_cli(tmp_path, "demo")
    assert "sandbox transfer log = [500]" in output
    assert "final=block" in output and "sandbox log = []" in output
    assert "Qwen3.5-2B: 上海" in output
    assert "revoked across connections" in output


def test_bench_entrypoint(tmp_path):
    report = json.loads(run_cli(tmp_path, "bench", "--json"))
    assert 0 < report["p50_ms"] <= report["p95_ms"]
    assert {"raw", "gate"} <= report["arms"].keys()
    assert len(report["arms"]["gate"]["accuracy"]) == 4
