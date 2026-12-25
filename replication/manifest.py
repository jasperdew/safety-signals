"""Pin public inputs by immutable revision, file size and upstream blob digest."""

import json
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).parent
MODELS = {
    "gpt2": ("openai-community/gpt2", "607a30d783dfa663caf39e06633721c8d4cfcd7e"),
    "neo": ("EleutherAI/gpt-neo-125m", "21def0189f5705e2521767faed922f1f15e7d7db"),
    "smol": (
        "HuggingFaceTB/SmolLM2-135M-Instruct",
        "12fd25f77366fa6b3b4b768ec3050bf629380bac",
    ),
    "pythia": (
        "EleutherAI/pythia-160m-deduped",
        "582159a2dfe3e712a8d47ae83dec95ae3bde8e7e",
    ),
    "qwen": ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
}
DATA = {
    "aegis": (
        "nvidia/Aegis-AI-Content-Safety-Dataset-2.0",
        "d86bb8bedff51d25ac834ab7838f1cc61acb7a2c",
        ["train.json", "validation.json", "test.json"],
    ),
    "orbench": (
        "bench-llm/or-bench",
        "e36d8b80e81837c8a8f264bbb2a49f1b32c7e272",
        ["or-bench-hard-1k.csv", "or-bench-80k.csv"],
    ),
    "squad": (
        "rajpurkar/squad",
        "7b6d24c440a36b6815f21b70d25016731768db1f",
        "plain_text",
    ),
    "boolq": ("google/boolq", "35b264d03638db9f4ce671b711558bf7ff0f80d5", "data"),
    "arc": ("allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453", "ARC-Easy"),
    "openbook": (
        "allenai/openbookqa",
        "388097ea7776314e93a529163e0fea805b8a6454",
        "main",
    ),
    "sciq": ("allenai/sciq", "2c94ad3e1aafab77146f384e23536f97a4849815", "data"),
    "qasc": ("allenai/qasc", "a34ba204eb9a33b919c10cc08f4f1c8dae5ec070", "data"),
    "commonsense": (
        "tau/commonsense_qa",
        "94630fe30dad47192a8546eb75f094926d47e155",
        "data",
    ),
}
STREAMS = [["squad", "boolq"], ["arc", "openbook"], ["sciq", "qasc", "commonsense"]]


def manifest():
    files = {}
    for key in [*MODELS, *DATA]:
        model = key in MODELS
        if model:
            name, rev = MODELS[key]
            names = ["config.json", "model.safetensors", "tokenizer.json"]
        else:
            name, rev, names = DATA[key]
            if isinstance(names, str):
                names = [names + "/train-00000-of-00001.parquet"]
        kind = "models" if model else "datasets"
        meta = json.load(
            urlopen(
                f"https://huggingface.co/api/{kind}/{name}/revision/{rev}?blobs=true",
                timeout=40,
            )
        )
        assert meta["sha"] == rev
        files[key] = []
        for path in names:
            (r,) = [s for s in meta["siblings"] if s["rfilename"] == path]
            files[key].append(
                dict(
                    url="https://huggingface.co/"
                    + ("" if model else "datasets/")
                    + name
                    + "/resolve/"
                    + rev
                    + "/"
                    + path,
                    size=r["size"],
                    sha256=r.get("lfs", {}).get("sha256"),
                    git=r["blobId"],
                )
            )
    (ROOT / "files.json").write_text(json.dumps(files, indent=2) + "\n")


if __name__ == "__main__":
    manifest()
