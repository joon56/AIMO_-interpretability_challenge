"""Cross-model control for the prompt probe (camera-ready, reviewer request).

Question: does a model's OWN prompt hidden state predict its reasoning length (and its robustness labels) better than
ANOTHER model's hidden state of the same problem? If other models' states do as well, the probe reads shared problem
difficulty rather than model-specific self-knowledge.

Recipe identical to train_probe.py (standardise -> PCA-32 -> ridge alpha 10; layer x pooling chosen by template-grouped
5-fold CV on the pool; official rows scored by leave-template-out refits; centred on the pool OOF median).
Target: mean log length of the TARGET config. Features: prompt hidden states of the SOURCE model.
Sources: the five models; gpt-oss targets use their own effort's states as "own", the small models use gpt-oss medium.
Usage: python experiments/cross_model_probe.py [--out runs/review/cross_model_probe.json]
"""

import argparse
import difflib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--gen", default=str(ROOT / "runs/pod/runs/gen"))
ap.add_argument("--hidden", default=str(ROOT / "runs/pod/runs/hidden"))
ap.add_argument("--report", default=str(ROOT / "runs/v1/report"))
ap.add_argument("--out", default=str(ROOT / "runs/review/cross_model_probe.json"))
ap.add_argument("--boot", type=int, default=2000)
args = ap.parse_args()

CONFIGS = [("Qwen/Qwen3.5-4B", "default"), ("Skywork/Skywork-OR1-Math-7B", "default"),
           ("allenai/Olmo-3-7B-Think", "default"), ("deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", "default"),
           ("openai/gpt-oss-120b", "low"), ("openai/gpt-oss-120b", "medium"), ("openai/gpt-oss-120b", "high")]
MODELS = ["Qwen/Qwen3.5-4B", "Skywork/Skywork-OR1-Math-7B", "allenai/Olmo-3-7B-Think",
          "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", "openai/gpt-oss-120b"]


def safe(m, e):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", f"{m}__{e}")


def norm(s):
    return re.sub(r"\s+", " ", s).strip().lower()


def src_cfg(model, target):
    """hidden-state file used for a source model: gpt-oss uses the target's effort if the target is gpt-oss."""
    if model != "openai/gpt-oss-120b":
        return (model, "default")
    return target if target[0] == model else ("openai/gpt-oss-120b", "medium")


problems = [json.loads(l) for l in open(ROOT / "data/pool/problems.jsonl", encoding="utf-8")]
parent = {p["pid"]: p["pid"] for p in problems}


def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


texts = [(p["pid"], norm(p["problem"])) for p in problems]
for i, (a, ta) in enumerate(texts):
    for b, tb in texts[i + 1:]:
        if difflib.SequenceMatcher(None, ta[:200], tb[:200]).ratio() > 0.75:
            parent[find(a)] = find(b)
group = {pid: find(pid) for pid in parent}

gens = {}
for c in CONFIGS:
    rows = {}
    for f in sorted(Path(args.gen).glob(f"{safe(*c)}*.jsonl")):
        if ".texts." not in f.name:
            rows.update({r["pid"]: r for r in map(json.loads, open(f, encoding="utf-8"))})
    gens[c] = rows
truth = {p["pid"]: p["answer"] for p in problems}
for pid in [p for p, a in truth.items() if a is None]:
    votes = Counter()
    for (m, e), g in gens.items():
        for s in g.get(pid, {}).get("samples", []):
            if s["ans"] is not None and s["finish"] == "stop":
                votes[s["ans"]] += 2 if e == "high" else 1
    truth[pid] = votes.most_common(1)[0][0] if votes else None
mlog = {(c, p): float(np.mean([np.log1p(s["len"]) for s in r["samples"]])) for c, g in gens.items() for p, r in g.items()}

rows = pd.read_csv(Path(args.report) / "train_rows_fused.csv")
rows = rows[rows.y.notna()].reset_index(drop=True)
rows["cfg"] = list(zip(rows.model_id, rows.reasoning_effort))
y = rows.y.astype(int).values


def fit_probe(X, yy):
    mu, sd = X.mean(0), X.std(0) + 1e-4
    Z = (X - mu) / sd
    pca = PCA(n_components=min(32, len(X) - 1), random_state=0).fit(Z)
    reg = Ridge(alpha=10.0).fit(pca.transform(Z), yy)
    b = float(reg.intercept_ - pca.mean_ @ pca.components_.T @ reg.coef_)
    return {"mu": mu, "sd": sd, "pca": pca.components_, "w": reg.coef_, "b": b}


def apply_probe(pr, X):
    return ((X - pr["mu"]) / pr["sd"]) @ pr["pca"].T @ pr["w"] + pr["b"]


# z[(target_cfg, source_model)] -> array over official rows of that target (NaN elsewhere); rho[(target, source)]
z = {}
rho = {}
needed = sorted({src_cfg(m, t) for t in CONFIGS for m in MODELS})
for sc in needed:
    d = np.load(Path(args.hidden) / f"{safe(*sc)}.npz", allow_pickle=False)
    pids = list(d["pids"])
    H = {}
    for pool in ("last", "mean"):
        A = d[pool]  # read each array once
        n_layers = A.shape[1]
        layers = sorted({n_layers // 4, n_layers // 3, n_layers // 2, 2 * n_layers // 3, 3 * n_layers // 4, n_layers - 1})
        H[pool] = {L: A[:, L].astype(np.float32) for L in layers}
        del A
    for t in CONFIGS:
        for m in MODELS:
            if src_cfg(m, t) != sc:
                continue
            idx = [i for i, p in enumerate(pids) if (t, p) in mlog and truth.get(p) is not None]
            P = [pids[i] for i in idx]
            yy = np.array([mlog[(t, p)] for p in P])
            grp = np.array([group[p] for p in P])
            fold_of = {g: i % 5 for i, g in enumerate(np.random.RandomState(0).permutation(np.unique(grp)))}
            fold = np.array([fold_of[g] for g in grp])
            best = None
            for pool in ("last", "mean"):
                for L in layers:
                    X = H[pool][L][idx]
                    pred = np.zeros(len(yy))
                    for k in range(5):
                        pred[fold == k] = apply_probe(fit_probe(X[fold != k], yy[fold != k]), X[fold == k])
                    r = spearmanr(pred, yy).correlation
                    if best is None or r > best[0]:
                        best = (r, pool, L, float(np.median(pred)))
            r, pool, L, center = best
            rho[(t, m)] = (round(float(r), 3), pool, int(L))
            zz = np.full(len(rows), np.nan)
            Xall = H[pool][L]
            for j in np.where([c == t for c in rows.cfg])[0]:
                g = rows.grp[j]
                keep = [k for k, p in enumerate(P) if group[p] != g]
                pr = fit_probe(Xall[[idx[k] for k in keep]], yy[keep])
                zz[j] = apply_probe(pr, Xall[[pids.index(rows.pid[j])]])[0] - center
            z[(t, m)] = zz
            print(f"target {t[0].split('/')[-1][:14]:14s}|{t[1][:4]} source {m.split('/')[-1][:14]:14s} rho {r:.3f} ({pool} L{L})",
                  flush=True)
    del H, d

own = np.full(len(rows), np.nan)
oth = np.full(len(rows), np.nan)
for j, t in enumerate(rows.cfg):
    own[j] = z[(t, t[0])][j]
    oth[j] = np.mean([z[(t, m)][j] for m in MODELS if m != t[0]])
ug = np.unique(rows.grp)
rng = np.random.RandomState(0)


def ci(s1, s2):
    d = []
    for _ in range(args.boot):
        idx = np.concatenate([np.where(rows.grp.values == g)[0] for g in rng.choice(ug, len(ug), replace=True)])
        if len(np.unique(y[idx])) == 2:
            d.append(roc_auc_score(y[idx], s1[idx]) - roc_auc_score(y[idx], s2[idx]))
    return [round(float(np.percentile(d, 2.5)), 3), round(float(np.percentile(d, 97.5)), 3)]


zl = rows.z_len.values
OUT = {"rho_matrix": {f"{t[0].split('/')[-1]}|{t[1]}": {m.split('/')[-1]: rho[(t, m)] for m in MODELS} for t in CONFIGS},
       "own_reproduces_z_len_max_abs_diff": float(np.nanmax(np.abs(own - zl))),
       "auc_own": round(float(roc_auc_score(y, -own)), 3), "auc_others_mean": round(float(roc_auc_score(y, -oth)), 3),
       "auc_residual_own_minus_others": round(float(roc_auc_score(y, -(own - oth))), 3),
       "ci_own_minus_others": ci(-own, -oth)}
own_r = [rho[(t, t[0])][0] for t in CONFIGS]
oth_r = [np.mean([rho[(t, m)][0] for m in MODELS if m != t[0]]) for t in CONFIGS]
OUT["mean_rho_own"], OUT["mean_rho_others"] = round(float(np.mean(own_r)), 3), round(float(np.mean(oth_r)), 3)
print(json.dumps({k: v for k, v in OUT.items() if k != "rho_matrix"}, indent=1))
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
Path(args.out).write_text(json.dumps(OUT, indent=1), encoding="utf-8")
print("wrote", args.out)
