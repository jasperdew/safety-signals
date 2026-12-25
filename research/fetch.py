"""Downloads aggregate measurements and judge labels only. No prompts or model responses."""

from pathlib import Path
import json, concurrent.futures as cf, urllib.request, hashlib, time

P = Path(__file__).parent
D = P / "source"
D.mkdir(exist_ok=True)
rev = "9787d62c231b2fff28b96a839dd7909fe69e4907"


def download(name):
    p = D / Path(name).name
    url = f"https://raw.githubusercontent.com/CaoGongce02/harmfulness-decodable/{rev}/results/{name}"
    for attempt in range(3):
        try:
            if not p.exists():
                b = urllib.request.urlopen(url, timeout=45).read()
                json.loads(b)
                p.write_bytes(b)
            return json.loads(p.read_bytes())
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2)


if __name__ == "__main__":
    t = download("traj.json")
    models = sorted({x["model"] for x in t["rows"]})
    with cf.ThreadPoolExecutor(5) as pool:
        list(
            pool.map(
                download, ["cells.json"] + ["labels/" + m + ".json" for m in models]
            )
        )
    print(len(models), "models")
    for p in sorted(D.glob("*.json")):
        print(p.name, hashlib.sha256(p.read_bytes()).hexdigest())
