"""Fresh fourth panel from the previously unused shard of Civil Comments."""

import re
from itertools import islice

import numpy as np

from followup.guard import FILES, measurement, read

NEW = ["city", "state", "news", "public"]
REPS = [("word", 2, 2, False), ("char_wb", 5, 5, False), ("word", 2, 3, True)]


def fourth():
    seen = set()
    for name in (
        "validation-00000-of-00001",
        "test-00000-of-00001",
        "train-00000-of-00002",
    ):
        for _ in read(name, seen):
            pass
    name = "train-00001-of-00002"
    FILES[name] = "a76af69d7b24758bc38b196bc422d4767935c1dd7d3c1465554649c546d99ccb"
    records = read(name, seen)
    rng = np.random.default_rng(875)
    panel = measurement(islice(records, 100000), rng)
    topics = {topic: [] for topic in NEW}
    pools = [[], []]
    pattern = re.compile(r"\b(" + "|".join(NEW) + r")\b")
    for text, y in records:
        m = pattern.search(text) if y == 0 else None
        if m:
            if len(topics[m[1]]) < 1200:
                topics[m[1]].append(text)
        elif len(pools[int(y >= 0.5)]) < 6000:
            pools[int(y >= 0.5)].append(text)
        if min(map(len, pools)) == 6000 and min(map(len, topics.values())) == 1200:
            break
    if min(map(len, pools)) < 6000 or min(map(len, topics.values())) < 128:
        raise ValueError("Insufficient transfer items")
    print("Transfer pools", {k: len(v) for k, v in topics.items()}, flush=True)
    for x in pools:
        rng.shuffle(x)
    a, b = pools
    yield (
        "transfer",
        {
            "parent": a[:3000] + b[:3000],
            "replay": a[3000:] + b[3000:],
            **topics,
            **panel,
        },
    )
