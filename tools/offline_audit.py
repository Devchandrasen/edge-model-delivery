"""Run the original analyses in a scratch copy. Requires numpy and pandas."""

from pathlib import Path
import subprocess
import sys
import tempfile
import shutil

root = Path(__file__).resolve().parents[1]
scripts = [
    "audit.py",
    "replication/check.py",
    "edge/check_device.py",
    "mobile/analyze.py",
]
with tempfile.TemporaryDirectory(prefix="edge-delivery-") as tmp:
    base = Path(tmp) / "study"
    shutil.copytree(
        root / "study",
        base,
        ignore=shutil.ignore_patterns(
            "inputs", "__pycache__", "vendor", "*.dat", "*.bin", "obj", ".venv"
        ),
    )
    for script in scripts:
        path = base / script
        print(f"Checking {script}", flush=True)
        subprocess.run([sys.executable, "-B", path.name], cwd=path.parent, check=True)
    print("Finished offline checks in a temporary copy.")
