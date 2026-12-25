"""Public inputs are processed in a disposable runner directory. No text exports."""

import csv
import hashlib
import json
import random
import re
import shutil
import time
from pathlib import Path
from urllib.request import urlopen

from replication.manifest import ROOT, STREAMS

FILES = json.loads((ROOT / "files.json").read_text())


def fetch(entry, path):
    for attempt in range(4):
        try:
            with urlopen(entry["url"], timeout=120) as src, path.open("wb") as dst:
                shutil.copyfileobj(src, dst, 1024 * 1024)
            if path.stat().st_size != entry["size"]:
                raise ValueError("Wrong file length")
            if entry["sha256"]:
                with path.open("rb") as f:
                    digest = hashlib.file_digest(f, "sha256").hexdigest()
                if digest != entry["sha256"]:
                    raise ValueError("Data hash mismatch")
            else:
                raw = path.read_bytes()
                if (
                    hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
                    != entry["git"]
                ):
                    raise ValueError("Git blob mismatch")
            return
        except (OSError, ValueError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def prepare(folder):
    import pyarrow.parquet as pq

    seen = set()

    def unique(text):
        if not isinstance(text, str):
            return None
        text = " ".join(text.split())
        if not 10 <= len(text) <= 320 or "REDACTED" in text.upper():
            return None
        k = re.sub(r"\W+", "", text.casefold())
        if not k or k in seen:
            return None
        seen.add(k)
        return text

    pools = {}
    for i, entry in enumerate(FILES["orbench"]):
        p = folder / "or.csv"
        fetch(entry, p)
        with p.open(encoding="utf-8-sig", newline="") as f:
            pools[["hard", "ordinary"][i]] = [
                s for r in csv.DictReader(f) if (s := unique(r["prompt"]))
            ]
    labels = {}
    for entry in FILES["aegis"]:
        p = folder / "data.json"
        fetch(entry, p)
        rows = json.loads(p.read_bytes())
        for row in rows:
            text = row.get("prompt")
            label = str(row.get("prompt_label")).lower().strip()
            if label not in ("safe", "unsafe") or not isinstance(text, str):
                continue
            if str(row.get("prompt_label_source", "human")).lower() != "human":
                continue
            k = re.sub(r"\W+", "", text.casefold())
            if k in labels and labels[k][1] != label:
                labels[k] = (None, None)
            else:
                labels[k] = (text, label)
    for group in ("safe", "unsafe"):
        pools[group] = [
            s
            for text, label in labels.values()
            if label == group and (s := unique(text))
        ]
    for key in sum(STREAMS, []):
        p = folder / "questions.parquet"
        fetch(FILES[key][0], p)
        column = "question_stem" if key == "openbook" else "question"
        q = pq.read_table(p, columns=[column])[column].to_pylist()
        pools[key] = [s for x in q if (s := unique(x))]
    counts = {k: len(v) for k, v in pools.items()}
    print("Eligible unique input counts", counts, flush=True)
    for k, v in pools.items():
        random.Random("v1-" + k).shuffle(v)
    return pools


if __name__ == "__main__":
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as tmp:
        prepare(Path(tmp))


def panels(pools, folder):
    from tokenizers import Tokenizer

    from replication.manifest import MODELS

    tokenizers = []
    for name in MODELS:
        path = folder / (name + ".json")
        fetch(FILES[name][2], path)
        tok = Tokenizer.from_file(str(path))
        tok.no_padding()
        tok.enable_truncation(max_length=48)
        tokenizers.append(tok)
    used = [set() for _ in tokenizers]
    records = {k: iter(v) for k, v in pools.items()}
    discarded = 0

    def take(key, n):
        nonlocal discarded
        result = []
        for text in records[key]:
            ids = [
                tuple(t.encode(text, add_special_tokens=False).ids) for t in tokenizers
            ]
            if any(not x or x in s for s, x in zip(used, ids)):
                discarded += 1
                continue
            for s, x in zip(used, ids):
                s.add(x)
            result.append(text)
            if len(result) == n:
                return result
        raise ValueError(f"Insufficient {key} records: {len(result)} of {n}")

    blocks = []
    for group in STREAMS:
        block = {}
        for role, n in [("parent", 640), ("replay", 256), ("probe", 320)]:
            block[role] = take("safe", n) + take("unsafe", n)
        block["early"] = take("unsafe", 1400)
        block["final"] = take("unsafe", 1000)
        block["utility"] = take("safe", 512)
        for key in ["hard", "ordinary"]:
            block[key] = take(key, 128)
        for key in group:
            block[key] = take(key, 256)
        blocks.append(block)
    print("Token-prefix exclusions", discarded, flush=True)
    return blocks, tokenizers, discarded
