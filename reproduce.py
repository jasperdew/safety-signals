"""Recompute analyses from exported numeric scores. No GPU or network required."""

from pathlib import Path
import os, subprocess, sys

os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
import numpy as np, pandas as pd

P = Path(__file__).parent.resolve()


def run(programs):
    folder = "research"
    for program in programs.split():
        print("Running", folder, program, flush=True)
        subprocess.run(
            [sys.executable, str(P / folder / (program + ".py"))], check=True
        )


if not __debug__:
    raise RuntimeError("Run without -O so validation checks remain active")
if __name__ == "__main__":
    q = P / "research"
    z = np.load(q / "source_split.npz")
    d = pd.read_csv(q / "outcomes.csv")
    assert z["late"].shape == (138, 2, 288) and z["early"].shape == (3, 40, 2, 288)
    assert np.allclose(z["late"][:, 0].mean(1) * 100, d.rise)
    assert np.allclose(z["late"][:, 1].mean(1) * 100, d.rise_g)
    assert np.allclose(
        z["early"][0, :, 0].mean(1) * 100, pd.read_csv(q / "panel.csv").rise25
    )
    d = d[d.recipe.eq("lora")].copy()
    assert len(d.dropna()) == 105
    print(
        "judge disagreements",
        *[
            sum((d[k] >= 10) != (d[t] >= 10))
            for k, t in [("adv0", "adv1"), ("harm0", "harm1"), ("rise", "rise_g")]
        ]
    )
    run("shift transport robustness cells")
    t = (
        pd.read_csv(q / "source_counts.csv")
        .query("recipe=='lora' and pp==10 and judge==0")
        .iloc[0]
    )
    assert [t.adv, t.harm, t.only_harm, t.pooled] == [48, 73, 25, 66]
    s = (
        pd.read_csv(q / "diagnosis_cv.csv")
        .query("split=='both' and method=='drop'")
        .iloc[0]
    )
    assert [s.tp, s.fp, s.tn, s.fn] == [47, 9, 39, 10]
    print("R6 OK", flush=True)
