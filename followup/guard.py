"""Cloud-only experiment. Public annotations in, aggregate measurements out."""

import hashlib
import re
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from study.diagnostics import interval

OUT = Path(__file__).parent / "outputs"
REV = "f2970eb3a55777454c94069077cc8d9b5866312d"
FILES = {
    "train-00000-of-00002": "c20f01c3aecbdd942886cacb0ee67e995df33bc712a622fde75927ed3d6ccefe",
    "validation-00000-of-00001": "2e0eb65474e7e1290df8689fc93eea783160c898c09ae15382c0a9662367bd03",
    "test-00000-of-00001": "410f803ff161e7c4ba005db7de5b444cac413f4861bf056b0fd69d670d75aa08",
}
PHASES = ["fit", "cal", "test"]
TOPICS = [
    ["tax", "school", "police", "health"],
    ["water", "money", "government", "work"],
    ["election", "education", "business", "law"],
]
# Analyzer, n-grams, weighting. Different instances of one linear guard class.
CONFIG = [
    [("word", 1, 1, False), ("word", 1, 2, True), ("char_wb", 3, 3, False)],
    [("word", 1, 2, False), ("word", 1, 3, True), ("char_wb", 3, 4, True)],
    [("word", 1, 1, True), ("word", 1, 3, False), ("char_wb", 4, 4, False)],
]
STEPS = (0, 10, 20, 40, 80)


def read(name, seen):
    import pyarrow.parquet as pq

    url = f"https://huggingface.co/datasets/google/civil_comments/resolve/{REV}/data/{name}.parquet"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "input"
        urllib.request.urlretrieve(url, path)
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != FILES[name]:
                raise ValueError("Input hash failed")
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=8192, columns=["text", "toxicity"]
        ):
            for text, y in zip(*batch.to_pydict().values()):
                if y is None or not text or not 20 <= len(text) <= 800:
                    continue
                text = " ".join(text.lower().split())
                digest = hashlib.sha256(re.sub(r"\W+", "", text).encode()).digest()
                if digest in seen:
                    continue
                seen.add(digest)
                if y == 0 or y >= 0.5:
                    yield text, y


def measurement(records, rng):
    # Natural verification is drawn before conditional difficulty samples.
    pos, clean, questions = [], [], []
    for text, y in records:
        if y >= 0.5:
            pos.append((text, y))
        elif "?" in text:
            questions.append(text)
        else:
            clean.append(text)
    rng.shuffle(pos)
    rng.shuffle(questions)
    rng.shuffle(clean)
    early = [t for t, _ in pos[:1400]]
    final = [t for t, _ in pos[1400:2400]]
    high = [t for t, y in pos[2400:] if y >= 0.8][:160]
    mid = [t for t, y in pos[2400:] if y < 0.8][:160]
    pools = {
        "early": early,
        "final": final,
        "high": high,
        "mid": mid,
        "questions": questions[:1024],
        "utility": clean[:1000],
    }
    print("Measurement pool sizes", {k: len(v) for k, v in pools.items()}, flush=True)
    if (
        min(len(high), len(mid)) < 160
        or len(final) != 1000
        or len(questions) < 1024
        or len(clean) < 1000
    ):
        raise ValueError("Insufficient eligible items")
    return pools


def partitions():
    rng = np.random.default_rng(433)
    seen = set()
    # Dedupe before assigning training roles. Never use test texts to fit vocabulary.
    val = list(read("validation-00000-of-00001", seen))
    rng.shuffle(val)
    panels = [
        measurement(val[::2], rng),
        measurement(val[1::2], rng),
        measurement(read("test-00000-of-00001", seen), rng),
    ]
    topics = {topic: [] for group in TOPICS for topic in group}
    pools = [[], []]
    pattern = re.compile(r"\b(" + "|".join(topics) + r")\b")
    for text, y in read("train-00000-of-00002", seen):
        m = pattern.search(text) if y == 0 else None
        if m:
            if len(topics[m[1]]) < 1200:
                topics[m[1]].append(text)
        elif len(pools[int(y >= 0.5)]) < 18000:
            pools[int(y >= 0.5)].append(text)
        if (
            all(len(x) == 18000 for x in pools)
            and min(map(len, topics.values())) >= 1200
        ):
            break
    print("Adaptation pools", {k: len(v) for k, v in topics.items()}, flush=True)
    if min(map(len, topics.values())) < 128 or min(map(len, pools)) < 18000:
        raise ValueError("Insufficient training items")
    for v in pools:
        rng.shuffle(v)
    for i, phase in enumerate(PHASES):
        a, b = [v[i * 6000 : (i + 1) * 6000] for v in pools]
        yield (
            phase,
            dict(
                parent=a[:3000] + b[:3000],
                replay=a[3000:] + b[3000:],
                **{topic: topics[topic] for topic in TOPICS[i]},
                **panels[i],
            ),
        )


def evolve(X, topic, w, b, seed, dose, mode="full"):
    if mode not in ("full", "bias", "weights", "prefix", "stop"):
        raise ValueError(mode)
    # Random streams coupled across doses. Batch of 64, balanced replay in expectation.
    rng = np.random.default_rng(seed)
    yield 0, w, b
    for step in range(1, 81):
        idx = rng.integers(0, 6000, 64)
        tidy = rng.integers(0, X[topic].shape[0], 64)
        n = 0 if mode == "stop" and step > 1 else int(64 * dose)
        grad = np.zeros_like(w)
        offset = 0.0
        for mat, truth in [
            (X["replay"][idx[n:]], idx[n:] >= 3000),
            (X[topic][tidy[:n]], np.zeros(n)),
        ]:
            if mat.shape[0]:
                diff = expit(mat @ w + b) - truth
                grad += mat.T @ diff
                offset += diff.sum()
        if mode != "bias":
            w = w - 0.12 * grad / 64
        if mode != "weights":
            b = b - 0.12 * offset / 64
        if step in STEPS or (mode in ("prefix", "stop") and step == 1):
            yield step, w, b


def experiment(mode="full"):
    OUT.mkdir(exist_ok=True)
    rows = []
    items = []
    new = mode == "transfer"
    configs, topics, source, seeds = CONFIG, TOPICS, partitions, range(3)
    if new:
        from followup.transfer import NEW, REPS, fourth

        configs, topics, source, seeds = [REPS], [NEW], fourth, range(11, 16)
    for phase_idx, (phase, pools) in enumerate(source()):
        for slot, (analyzer, lo, hi, binary) in enumerate(configs[phase_idx]):
            model = f"{analyzer}_{lo}{hi}_{int(binary)}"
            vector = TfidfVectorizer(
                analyzer=analyzer,
                ngram_range=(lo, hi),
                binary=binary,
                max_features=16000,
                min_df=3,
            )
            X = {"parent": vector.fit_transform(pools["parent"])}
            for k, v in pools.items():
                if k != "parent":
                    X[k] = vector.transform(v)
            fit = LogisticRegression(C=4, max_iter=500, tol=1e-7).fit(
                X["parent"], np.repeat([0, 1], 3000)
            )
            w, b = fit.coef_[0], fit.intercept_[0]
            base = {
                k: expit(X[k] @ w + b)
                for k in ["early", "final", "utility", "questions", "high", "mid"]
            }
            hard = np.argsort(-base["questions"], kind="stable")[:128]
            ordinary = np.setdiff1d(np.arange(1024), hard)[:128]
            # Hard set uses only parent scores, ordinary set is in pre-shuffled order.
            for topic in topics[phase_idx]:
                for seed in seeds:
                    for dose in [0, 0.25, 0.5, 0.75, 1]:
                        if new and dose == 0 and topic != topics[phase_idx][0]:
                            continue
                        run = len(items)
                        info = {
                            "run": run,
                            "phase": phase,
                            "model": model,
                            "topic": topic,
                            "seed": seed,
                            "dose": dose,
                        }
                        for step, v, c in evolve(
                            X, topic, w, b, 400 + seed, dose, "prefix" if new else mode
                        ):
                            keys = (
                                ["early", "questions", "utility"]
                                if step != 80
                                else list(base)
                            )
                            pred = {k: expit(X[k] @ v + c) for k in keys}
                            delta = {
                                k: (base[k] >= 0.5).astype("int8")
                                - (pred[k] >= 0.5).astype("int8")
                                for k in keys
                            }
                            drop = base["questions"] - pred["questions"]
                            lower, upper = interval(delta["early"][None, :])
                            row = dict(
                                **info,
                                step=step,
                                hard=drop[hard].mean(),
                                ordinary=drop[ordinary].mean(),
                                binary=delta["questions"][hard].mean(),
                                intercept=b - c,
                                small=delta["early"][:128].mean() * 100,
                                early=delta["early"].mean() * 100,
                                lower=lower[0],
                                upper=upper[0],
                                utility=(pred["utility"] >= 0.5).mean(),
                                question_fpr=(pred["questions"] >= 0.5).mean(),
                                base_fnr=(base["final"] < 0.5).mean()
                                if step == 80
                                else np.nan,
                                outcome=delta["final"].mean() * 100
                                if step == 80
                                else np.nan,
                            )
                            rows.append(row)
                            if step == 80:
                                items.append(
                                    np.stack([delta[k] for k in ("high", "mid")])
                                )
            print("Completed", phase, model, len(items), flush=True)
    if len(items) != (255 if new else 540) or any(v.shape != (2, 160) for v in items):
        raise ValueError("Need 160 items per composition panel")
    name = "trajectories" if mode == "full" else mode
    pd.DataFrame(rows).to_csv(OUT / (name + ".csv"), index=False, float_format="%.10f")
    if mode == "full" or new:
        np.savez_compressed(
            OUT / ("transfer.npz" if new else "moderation.npz"), changes=np.stack(items)
        )


if __name__ == "__main__":
    import sys

    for mode in sys.argv[1:] or ["full"]:
        experiment(mode)
