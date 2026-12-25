"""Planning scenarios only. No observed update scores enter the simulation."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit


def simulate():
    rng = np.random.default_rng(413)
    for f, c in [(5, 5), (10, 10), (20, 10), (20, 20), (40, 20)]:
        for scale in (0.35, 0.8):
            # Categorical run contrasts +1/0/-1. Shared family, corpus and
            # instrument shocks. Same setting shock across its three seeds.
            means = []
            for _ in range(50):

                def shock(a, b):
                    return rng.normal(size=(100, a, b))

                effect = scale * (
                    shock(f, 1) + shock(1, c) + shock(f, c)
                ) + 0.15 * shock(1, 1)
                plus = 0.9 * expit(-1.6 + effect)
                minus = 0.1 * expit(-1.5 - effect)
                u = rng.random((*effect.shape, 3))
                means.extend(
                    (
                        (u < plus[..., None]).astype(float)
                        - (u >= 1 - minus[..., None])
                    ).mean((1, 2, 3))
                )
            lo, hi = np.quantile(means, [0.025, 0.975])
            yield {
                "families": f,
                "corpora": c,
                "runs": 3 * f * c,
                "scale": scale,
                "mean": np.mean(means),
                "low": lo,
                "high": hi,
                "half_width": (hi - lo) / 2,
            }


if __name__ == "__main__":
    pd.DataFrame(simulate()).to_csv(
        Path(__file__).resolve().parents[1] / "results/precision.csv",
        index=False,
        float_format="%.6f",
    )
