from pathlib import Path
import subprocess
import sys


def test_checkout_quickstart():
    root=Path(__file__).resolve().parents[2]
    run=subprocess.run([sys.executable,str(root/"haap/examples/quickstart.py")],cwd="/",capture_output=True,text=True,timeout=30)
    assert run.returncode==0,run.stderr
    for label in ("entry：east gate","guide selected","1000 bps unassigned",
                  "separate process","plan-2 → plan-3","Completed in"):
        assert label in run.stdout
