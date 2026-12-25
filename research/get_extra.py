from pathlib import Path
import urllib.request, concurrent.futures, hashlib, time, json

P = Path(__file__).parent
D = P / "source"
D.mkdir(exist_ok=True)
rev = "9787d62c231b2fff28b96a839dd7909fe69e4907"


def load(n):
    p = D / Path(n).name
    url = f"https://raw.githubusercontent.com/CaoGongce02/harmfulness-decodable/{rev}/results/{n}"
    for i in range(3):
        try:
            if not p.exists():
                b = urllib.request.urlopen(url, timeout=40).read()
                json.loads(b)
                p.write_bytes(b)
            return p.name + " " + hashlib.sha256(p.read_bytes()).hexdigest()
        except Exception as e:
            if i == 2:
                return n + " missing"
            time.sleep(2)


if __name__ == "__main__":
    models = json.loads((D / "cells.json").read_text())["models"]
    paths = ["labels/" + m["dir"] + ".json" for m in models if m["recipe"] == "full"]
    paths += [
        "analysis/" + m["dir"] + "." + kind + ".json"
        for m in models
        for kind in ["outside", "xstest"]
    ]
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        records = list(pool.map(load, paths))
    target = P / "extra.sha256"
    if target.exists():
        for t in target.read_text().splitlines():
            if not t.endswith(" missing"):
                assert t in records
    else:
        target.write_text("\n".join(records) + "\n")
    print("\n".join(records))
