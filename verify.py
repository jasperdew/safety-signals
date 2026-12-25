"""Offline rerun in a disposable copy. Compare every tracked numerical result."""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent


def main():
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        for folder in ["study", "research", "tests"]:
            shutil.copytree(
                ROOT / folder,
                base / folder,
                ignore=shutil.ignore_patterns(
                    "__pycache__", "source", "null*.npz", "mlsft.csv"
                ),
            )
        for f in ["reproduce.py", "demo.py"]:
            shutil.copy(ROOT / f, base / f)
        (base / "results").mkdir()

        def run(*cmd):
            subprocess.run([sys.executable, *cmd], cwd=base, check=True, env=env)

        run("-m", "unittest", "discover", "-s", "tests")
        run("reproduce.py")
        run("research/seed_majority.py", "--check")
        for mod in [
            "precision",
            "external",
            "audit",
            "diagnostics",
            "screen",
            "robustness",
            "report",
        ]:
            run("-m", "study." + mod)
        # Inputs and the optional historical snapshot are verified separately.
        original = set((ROOT / "results").glob("*.csv"))
        if {p.name for p in original} != {
            p.name for p in (base / "results").glob("*.csv")
        }:
            raise ValueError("Different result inventory")
        legacy = set((ROOT / "research").glob("*.csv")) - {
            ROOT / "research" / f
            for f in ["panel.csv", "outcomes.csv", "mlsft.csv", "external_results.csv"]
        }
        for p in sorted(original | legacy):
            a, b = pd.read_csv(p), pd.read_csv(base / p.relative_to(ROOT))
            try:
                pd.testing.assert_frame_equal(a, b, rtol=0, atol=1e-8)
            except AssertionError:
                print(p.name, a.compare(b).head(20).to_string(), flush=True)
                raise
        print(f"Checked {len(original)} new and {len(legacy)} legacy CSV tables")


if __name__ == "__main__":
    main()
