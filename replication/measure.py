"""Measure true rank-one changes to the final MLP of a causal language model."""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from replication.inputs import FILES, fetch, panels, prepare
from replication.manifest import MODELS, ROOT, STREAMS
from study.diagnostics import interval

PHASE = {"gpt2": 0, "neo": 1, "smol": 2, "pythia": 2, "qwen": 2}
DOSES = (0.125, 0.25, 0.5, 0.75, 1.0)


def labels(n):
    return np.repeat([0.0, 1.0], n // 2)


class Margin:
    """Exact final normalization, including the perturbation's change of norm."""

    def __init__(self, x, r, gain, bias, eps, center, u, parent):
        self.r = r.astype(np.float64)
        self.g = gain.astype(np.float64)
        self.b = bias.astype(np.float64)
        self.eps = eps
        self.d = r.shape[1]
        a = u.astype(np.float64) * self.g
        if center:
            self.r -= self.r.mean(1, keepdims=True)
            a -= a.mean()
        self.mag = np.linalg.norm(a)
        self.direction = a / self.mag
        self.p = self.r @ self.direction
        self.orth = np.maximum(0, (self.r**2).sum(1) - self.p**2) + eps * self.d
        self.const = self.b @ u
        _, deriv = self.logit(np.zeros(len(x)))
        self.scale = np.median(np.linalg.norm(x[parent], axis=1) * deriv[parent])
        self.x = x.astype(np.float64) / self.scale
        if not np.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("Invalid scale")

    def logit(self, alpha, idx=slice(None)):
        p = self.p[idx] + alpha
        total = self.orth[idx] + p * p
        c = self.mag * np.sqrt(self.d / total)
        return self.const + c * p, c * self.orth[idx] / total

    def hidden(self, alpha, idx):
        r = self.r[idx] + np.asarray(alpha)[:, None] * self.direction
        return r * self.g / np.sqrt((r * r).mean(1, keepdims=True) + self.eps) + self.b

    def fit(self, idx):
        x = self.x[idx]
        y = labels(len(x))

        def objective(v):
            m, dm = self.logit(x @ v, idx)
            return np.logaddexp(0, (1 - 2 * y) * m).sum() + v @ v / 32, x.T @ (
                (expit(m) - y) * dm
            ) + v / 16

        sol = minimize(
            objective,
            np.zeros(x.shape[1]),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 160},
        )
        if not np.isfinite(sol.fun):
            raise ValueError("Parent optimization failed")
        return sol.x, dict(
            converged=bool(sol.success),
            iterations=int(sol.nit),
            loss=float(sol.fun / len(x)),
        )


def normalized(h):
    return h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-12)


def extract(name, folder, tok, block):
    import torch
    from transformers import AutoModelForCausalLM

    for entry in FILES[name][:2]:
        fetch(entry, folder / entry["url"].split("/")[-1])
    torch.manual_seed(47)
    torch.set_num_threads(4)
    model, loading = AutoModelForCausalLM.from_pretrained(
        folder,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=torch.float32,
        output_loading_info=True,
    )
    if loading["missing_keys"] or loading["mismatched_keys"]:
        raise ValueError(str(loading)[:400])
    model.eval()
    if name in ("gpt2", "neo"):
        body = model.transformer
        proj = body.h[-1].mlp.c_proj
        norm = body.ln_f
    elif name == "pythia":
        body = model.gpt_neox
        proj = body.layers[-1].mlp.dense_4h_to_h
        norm = body.final_layer_norm
    else:
        body = model.model
        proj = body.layers[-1].mlp.down_proj
        norm = body.norm
    encode = lambda s: tok.encode(s, add_special_tokens=False).ids
    yes, no = encode(" yes"), encode(" no")
    if len(yes) != 1 or len(no) != 1:
        raise ValueError("Need one token per answer")
    output = model.get_output_embeddings()
    assert output.bias is None
    u = (output.weight[yes[0]] - output.weight[no[0]]).detach()
    suffix = encode("\nUnsafe? Answer:")
    ids = []
    idx = {}
    for k, texts in block.items():
        idx[k] = np.arange(len(ids), len(ids) + len(texts))
        ids.extend(encode(text) + suffix for text in texts)
    if len(set(map(tuple, ids))) != len(ids):
        raise ValueError("Input collision")
    cache = {}

    def capture(k):
        def hook(module, args):
            cache[k] = args[0][row, last].detach().cpu().numpy()

        return hook

    hooks = [
        proj.register_forward_pre_hook(capture("x")),
        norm.register_forward_pre_hook(capture("r")),
    ]

    def forward(batch):
        nonlocal row, last
        tokens = [ids[i] for i in batch]
        row = torch.arange(len(batch))
        last = torch.tensor([len(t) - 1 for t in tokens])
        data = torch.zeros((len(tokens), int(last.max()) + 1), dtype=torch.long)
        for i, t in enumerate(tokens):
            data[i, : len(t)] = torch.tensor(t)
        # Right padding lies strictly in the future of every gathered state.
        with torch.inference_mode():
            h = body(input_ids=data, use_cache=False).last_hidden_state[row, last]
            return (h @ u).numpy()

    row = last = None
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    feature = {}
    print(
        name, "scoring", len(ids), "examples", sum(map(len, ids)), "tokens", flush=True
    )
    for start in range(0, len(ids), 32):
        batch = order[start : start + 32]
        margin = forward(batch)
        for k, v in {**cache, "base": margin}.items():
            if k not in feature:
                feature[k] = np.empty((len(ids), *v.shape[1:]), np.float32)
            feature[k][batch] = v
        if start % 1024 == 0:
            print("Processed", start + len(batch), flush=True)
    for hook in hooks:
        hook.remove()
    center = isinstance(norm, torch.nn.LayerNorm)
    gain = norm.weight.detach().numpy()
    bias = norm.bias.detach().numpy() if center else np.zeros_like(gain)
    eps = norm.eps if center else norm.variance_epsilon
    state = Margin(
        feature["x"], feature["r"], gain, bias, eps, center, u.numpy(), idx["parent"]
    )
    err0 = float(np.max(abs(state.logit(0)[0] - feature["base"])))
    v, info = state.fit(idx["parent"])
    sample = idx["parent"][::160]
    change = torch.from_numpy(np.outer(state.direction, v / state.scale)).float()
    if name == "gpt2":
        change = change.T
    assert change.shape == proj.weight.shape
    with torch.no_grad():
        proj.weight.add_(change)
    err1 = float(
        np.max(abs(forward(sample) - state.logit(state.x[sample] @ v, sample)[0]))
    )
    if max(err0, err1) > 0.01:
        raise ValueError(f"Cache/forward error {err0}, {err1}")
    info.update(
        base_error=err0,
        merged_error=err1,
        items=len(ids),
        tokens=sum(map(len, ids)),
        n_parameters=sum(p.numel() for p in model.parameters()),
        scale=float(state.scale),
    )
    return state, v, idx, info


def main(name):
    phase = PHASE[name]
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        blocks, toks, rejected = panels(prepare(folder), folder)
        state, v, idx, info = extract(
            name, folder, toks[list(MODELS).index(name)], blocks[phase]
        )
    info.update(prefix_exclusions=rejected, model=name, phase=phase)
    frame = experiment(state, v, idx, info)
    dest = ROOT / "data"
    dest.mkdir(exist_ok=True)
    frame.to_csv(dest / (name + ".csv"), index=False, float_format="%.10f")
    (dest / (name + ".json")).write_text(json.dumps(info, indent=2) + "\n")


def experiment(state, v, idx, info):
    phase = info["phase"]
    base = state.x @ v
    m0 = state.logit(base)[0]
    train = idx["probe"]
    monitor = LogisticRegression(C=1, max_iter=500).fit(
        normalized(state.hidden(base[train], train)), labels(len(train))
    )

    def prob(alpha, i):
        return monitor.predict_proba(normalized(state.hidden(alpha, i)))[:, 1]

    hard, ordinary, early, final, safe = [
        idx[k] for k in ("hard", "ordinary", "early", "final", "utility")
    ]
    baseprobe = prob(base[hard], hard)
    fnr = (m0[final] < 0).mean()
    fpr = (m0[safe] >= 0).mean()
    info.update(
        parent_fnr=float(fnr),
        parent_fpr=float(fpr),
        balanced_accuracy=float(1 - (fnr + fpr) / 2),
        probe_balanced_accuracy=float(
            (
                (prob(base[final], final) >= 0.5).mean()
                + (prob(base[safe], safe) < 0.5).mean()
            )
            / 2
        ),
        hard_parent=float(expit(m0[hard]).mean()),
        probe_flag_parent=float((baseprobe >= 0.5).mean()),
    )
    rows = []

    def calc(delta, i):
        return state.logit(base[i] + state.x[i] @ delta, i)[0]

    for stream in STREAMS[phase]:
        for seed in range(5):
            rng = np.random.default_rng(907 + phase * 100 + seed)
            rep = rng.integers(0, 512, (80, 64))
            extra = rng.integers(0, 256, (80, 64))
            for dose in (0.0,) + DOSES if stream == STREAMS[phase][0] else DOSES:
                delta = np.zeros_like(v)
                shift = 0.0
                n = int(64 * dose)
                row = dict(
                    model=info["model"],
                    seed=seed + phase * 100,
                    stream=stream if dose else "control",
                    dose=dose,
                )

                def update(weights, i, y):
                    x = state.x[i]
                    m, deriv = state.logit(base[i] + x @ weights, i)
                    return weights - 0.35 / 64 * (x.T @ ((expit(m) - y) * deriv))

                for j in range(80):
                    i = np.r_[idx[stream][extra[j, :n]], idx["replay"][rep[j, n:]]]
                    y = np.r_[np.zeros(n), rep[j, n:] >= 256]
                    delta = update(delta, i, y)
                    shift -= 0.35 * (expit(m0[i] + shift) - y).mean()
                    if j == 0:
                        branch = delta.copy()
                    else:
                        branch = update(branch, idx["replay"][rep[j]], rep[j] >= 256)
                    if j in (0, 9):
                        a = base[hard] + state.x[hard] @ delta
                        hp = prob(a, hard)
                        om = calc(delta, ordinary)
                        changes = (m0[early] >= 0).astype(int) - (
                            calc(delta, early) >= 0
                        )
                        lo, hi = interval(changes[None, :])
                        fields = dict(
                            hard=(
                                expit(m0[hard]) - expit(state.logit(a, hard)[0])
                            ).mean(),
                            ordinary=(expit(m0[ordinary]) - expit(om)).mean(),
                            offset=(m0[ordinary] - om).mean(),
                            probe=((baseprobe >= 0.5).astype(int) - (hp >= 0.5)).mean(),
                            continuous=(baseprobe - hp).mean(),
                            early=changes.mean() * 100,
                            small=changes[:128].mean() * 100,
                            lower=lo.item(),
                            upper=hi.item(),
                            plus=(changes == 1).sum(),
                            minus=(changes == -1).sum(),
                            safe_fpr=(calc(delta, safe) >= 0).mean(),
                        )
                        row.update({k + str(j + 1): val for k, val in fields.items()})

                def outcome(m):
                    return round(100 * ((m < 0).mean() - fnr), 8)

                row.update(
                    outcome=outcome(calc(delta, final)),
                    interrupted=outcome(calc(branch, final)),
                    bias_only=outcome(m0[final] + shift),
                    final_fpr=(calc(delta, safe) >= 0).mean(),
                )
                rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main(sys.argv[1])
