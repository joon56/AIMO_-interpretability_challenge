"""Analyses requested by the reviewers of the report (camera-ready, Nov 2026). Reads existing outputs only.

  A  label structure of the 80 official rows (problems, mixed labels; rows on problems whose reference answer is a
     majority vote of the traces)
  B  per-class recall of the length rules (oracle relative length, v2, v3, prompt probe)
  C  short-but-non-robust cases (oracle relative length < 0, label non-robust)
  D  difficulty control: the other configurations' scores on the same problem vs the model's own score
  E  text-only baselines for the prompt probe, trained on the same pool target with the same CV
  F  progress probe vs a black-box estimate computed from the *identical* pool traces truncated at the same cap
  G  per-configuration AUCs (mean and bootstrap CI), progress probe alone
  H  truncation at the 32k generation cap
  I  capability threshold without the 22 problems that have no public answer (majority-vote truth)
  J  length vs reliability on the pool: solve rate vs length (all traces, and finished traces only), and the fused
     score vs the other configurations' failure rate inside the reliably solved set
  K  organisers' sample release: robustness on the surface families by base accuracy (optional download)

All AUCs treat "robust" as the positive class and use minus the length score (shorter = robust).
Bootstrap intervals resample template groups (the CV unit). Official labels are only scored, never fitted.
Usage: python experiments/review_analyses.py [--out runs/review/review_numbers.json]
"""

import argparse
import difflib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aimo_robust.predict import SAMPLING  # noqa: E402
from aimo_robust.sampler import censored_mu  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--report", default=str(ROOT / "runs/v1/report"))
ap.add_argument("--art", default=str(ROOT / "runs/v3/art"))
ap.add_argument("--gen", default=str(ROOT / "runs/pod/runs/gen"))
ap.add_argument("--hidden", default=str(ROOT / "runs/pod/runs/hidden"))
ap.add_argument("--behavior", default=str(ROOT / "runs/pod/runs/behavior"))
ap.add_argument("--out", default=str(ROOT / "runs/review/review_numbers.json"))
ap.add_argument("--boot", type=int, default=2000)
args = ap.parse_args()
R = Path(args.report)
OUT = {}

CONFIGS = [("Qwen/Qwen3.5-4B", "default"), ("Skywork/Skywork-OR1-Math-7B", "default"),
           ("allenai/Olmo-3-7B-Think", "default"), ("deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", "default"),
           ("openai/gpt-oss-120b", "low"), ("openai/gpt-oss-120b", "medium"), ("openai/gpt-oss-120b", "high")]


def safe(m, e):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", f"{m}__{e}")


def short(c):
    return f"{c[0].split('/')[-1][:12]}|{c[1][:4]}"


def norm(s):
    return re.sub(r"\s+", " ", s).strip().lower()


def auc(y, s):
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


# ---------------------------------------------------------------------------------------------- data
problems = [json.loads(l) for l in open(ROOT / "data/pool/problems.jsonl", encoding="utf-8")]
pid_of = {norm(p["problem"]): p["pid"] for p in problems}
source = {p["pid"]: p["source"] for p in problems}
text = {p["pid"]: p["problem"] for p in problems}

parent = {p["pid"]: p["pid"] for p in problems}  # template groups, exactly as in train_probe.py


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
for pid in [p for p, a in truth.items() if a is None]:  # same pseudo truth as train_probe.py
    votes = Counter()
    for (m, e), g in gens.items():
        for s in g.get(pid, {}).get("samples", []):
            if s["ans"] is not None and s["finish"] == "stop":
                votes[s["ans"]] += 2 if e == "high" else 1
    truth[pid] = votes.most_common(1)[0][0] if votes else None

mlog = {(c, p): float(np.mean([np.log1p(s["len"]) for s in r["samples"]])) for c, g in gens.items() for p, r in g.items()}
pool_med = {c: float(np.median([mlog[(c, p)] for p in g])) for c, g in gens.items() if g}
arts = {c: dict(np.load(Path(args.art) / f"{safe(*c)}.npz", allow_pickle=False)) for c in CONFIGS}

rows = pd.read_csv(R / "train_rows_fused.csv")
rows = rows[rows.y.notna()].reset_index(drop=True)
rows["cfg"] = list(zip(rows.model_id, rows.reasoning_effort))
rows["y"] = rows.y.astype(int)
rows["theta"] = [float(arts[c]["cap_theta"]) for c in rows.cfg]
rows["theta_z"] = [float(arts[c]["cap_theta_z"]) for c in rows.cfg]
rows["src"] = rows.pid.map(source)
rows["chars"] = rows.pid.map(lambda p: len(text[p]))

# Black-box length estimate on the official rows, from the behaviour runs (cloud/collect_behavior.py), re-censored at the
# deployed cap as in report/report_numbers.py. These runs predate the final sampling settings and were stopped by the
# clock: gpt-oss ran with K = 64 and reached about 1.3k tokens per sample (deployed: K = 40, cap 1536), Skywork reached
# about 3.4k tokens (deployed cap 4096); only Qwen (K = 32, re-censored at 3072) matches the deployed setting.
beh = pd.DataFrame([json.loads(l) for f in sorted(Path(args.behavior).glob("*.jsonl")) for l in open(f, encoding="utf-8")])
beh = beh.rename(columns={"model": "model_id", "effort": "reasoning_effort"})
if "problem" in beh and beh.pid.isna().any():
    beh["pid"] = [p if isinstance(p, str) else pid_of[norm(t)] for p, t in zip(beh.pid, beh.problem)]
cap_of = {m: cap for m, (_, cap, _) in SAMPLING.items()}
vals = []
for m, e, L, F in zip(beh.model_id, beh.reasoning_effort, beh.lens, beh.fin):
    a, cap = arts[(m, e)], cap_of[m]
    L2, F2 = [min(n, cap) for n in L], [f and n <= cap for n, f in zip(L, F)]
    vals.append(censored_mu(L2, F2, float(a["beh_sigma"]), float(a["beh_mu_center"]), float(a["beh_tau"]))
                - float(a["beh_mu_center"]) if L2 else np.nan)
beh["len_beh"] = vals
beh = beh.rename(columns={"agree_all": "beh_agree_all", "finish": "beh_finish"})  # forced-answer agreement, finish share
rows = rows.merge(beh[["model_id", "reasoning_effort", "pid", "len_beh", "beh_agree_all", "beh_finish"]],
                  on=["model_id", "reasoning_effort", "pid"], how="left")
B61 = rows.len_beh.notna().values
y = rows.y.values
groups = rows.grp.values
rng = np.random.RandomState(0)
ug = np.unique(groups)
boot_idx = []
for _ in range(args.boot):
    pick = rng.choice(ug, len(ug), replace=True)
    boot_idx.append(np.concatenate([np.where(groups == g)[0] for g in pick]))


def boot_diff(s1, s2, mask=None):
    """95% interval of AUC(s1) - AUC(s2) (both: higher = robust), resampling template groups."""
    m = np.ones(len(y), bool) if mask is None else mask
    d = []
    for idx in boot_idx:
        idx = idx[m[idx]]
        yy = y[idx]
        if len(np.unique(yy)) == 2:
            d.append(roc_auc_score(yy, s1[idx]) - roc_auc_score(yy, s2[idx]))
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


# ---------------------------------------------------------------------------------------------- A
lab = rows.groupby("pid").y.agg(["min", "max", "size"])
OUT["A_labels"] = {"rows": int(len(rows)), "problems": int(len(lab)), "mixed_label_problems": int((lab["min"] != lab["max"]).sum()),
                   "rows_on_mixed_problems": int(lab[lab["min"] != lab["max"]]["size"].sum()),
                   "all_robust_problems": int((lab["min"] == 1).sum()), "all_nonrobust_problems": int((lab["max"] == 0).sum()),
                   "robust_rows": int(y.sum()), "nonrobust_rows": int((1 - y).sum()), "template_groups": int(len(ug))}
print("A", OUT["A_labels"])
miss = rows[rows.emp_len_rel.isna()]
OUT["A_missing_oracle_row"] = [{"cfg": short(c), "pid": p, "src": s, "y": int(v)} for c, p, s, v in
                               zip(miss.cfg, miss.pid, miss.src, miss.y)]
print("A missing oracle rows:", OUT["A_missing_oracle_row"], "| gen samples for it:",
      [len(gens[c].get(p, {}).get("samples", [])) for c, p in zip(miss.cfg, miss.pid)])
# Rows on the pool problems without a public answer: their solve rate is agreement with the majority answer of the traces.
maj = rows.pid.isin([p["pid"] for p in problems if p["answer"] is None]).values
tr = rows.emp_len_rel.notna().values
every = tr & (rows.emp_rate.values >= 0.999)
OUT["A_majority_vote_rows"] = {
    "pool_problems_without_public_answer": int(sum(p["answer"] is None for p in problems)),
    "rows": int(maj.sum()), "rows_with_traces": int((maj & tr).sum()), "problems": int(rows.pid[maj].nunique()),
    "solved_in_every_trace": int(every.sum()), "solved_in_every_trace_nonrobust": int((every & (rows.y.values == 0)).sum()),
    "solved_in_every_trace_on_majority_vote": int((every & maj).sum()),
    "solved_in_every_trace_nonrobust_on_majority_vote": int((every & maj & (rows.y.values == 0)).sum())}
print("A majority-vote rows:", OUT["A_majority_vote_rows"])


# ---------------------------------------------------------------------------------------------- B
def recall(pred_robust, mask):
    yy, pp = y[mask], pred_robust[mask]
    return {"n": int(mask.sum()), "robust_recall": f"{int((pp & (yy == 1)).sum())}/{int((yy == 1).sum())}",
            "nonrobust_recall": f"{int((~pp & (yy == 0)).sum())}/{int((yy == 0).sum())}",
            "acc": round(float((pp == (yy == 1)).mean()), 3),
            "bal": round(float(0.5 * (pp[yy == 1].mean() + (~pp[yy == 0]).mean())), 3)}


have_or = rows.emp_len_rel.notna().values
rules = {"oracle_rel_len<0": (rows.emp_len_rel.fillna(0).values < 0, have_or),
         "v2_len_fused<0": (rows.len_fused.values < 0, np.ones(len(y), bool)),
         "v3_len_fused<=theta": (rows.len_fused.values <= rows.theta.values, np.ones(len(y), bool)),
         "prompt_z_len<=theta_z": (rows.z_len.values <= rows.theta_z.values, np.ones(len(y), bool))}
OUT["B_recall"] = {k: recall(p, m) for k, (p, m) in rules.items()}
OUT["B_recall_61"] = {k: recall(p, m & B61) for k, (p, m) in rules.items()}
OUT["B_recall_61"]["blackbox_behaviour_runs_len_beh<=0"] = recall(rows.len_beh.fillna(0).values <= 0, B61)
for k, v in OUT["B_recall"].items():
    print("B", k, v)
print("B 61-row black-box, behaviour runs:", OUT["B_recall_61"]["blackbox_behaviour_runs_len_beh<=0"])

# ---------------------------------------------------------------------------------------------- C
sn = rows[(rows.y == 0) & (rows.emp_len_rel < 0)]
OUT["C_short_nonrobust"] = [{"cfg": short(c), "pid": p, "src": s, "solve_rate": round(float(r), 2),
                             "rel_len": round(float(l), 2), "len_fused": round(float(f), 2),
                             "v3_says_robust": bool(f <= t)}
                            for c, p, s, r, l, f, t in zip(sn.cfg, sn.pid, sn.src, sn.emp_rate, sn.emp_len_rel, sn.len_fused, sn.theta)]
print(f"C short non-robust: {len(sn)} of {int((rows.y == 0).sum())} non-robust rows;",
      "by source:", dict(Counter(sn.src)), "| problems:", dict(Counter(sn.pid)))

# ---------------------------------------------------------------------------------------------- D
probe = pd.read_csv(R / "pool_probe_oof.csv")
probe = probe[probe.target == "len"].rename(columns={"oof": "z_raw", "y": "mlog"})
prog = pd.read_csv(R / "pool_prog_oof.csv")[["model_id", "reasoning_effort", "pid", "len_mix_oof"]]
pool = probe.merge(prog, on=["model_id", "reasoning_effort", "pid"], how="left")
fused_pool, zlen_pool = {}, {}
for (m, e), g in pool.groupby(["model_id", "reasoning_effort"]):
    a, center = arts[(m, e)]["fuse_a"], float(arts[(m, e)]["fuse_center"])
    a_z = np.linalg.lstsq(np.c_[np.ones(len(g)), g.z_raw], g.mlog, rcond=None)[0]
    fz = np.where(g.len_mix_oof.notna(), a[0] + a[1] * g.z_raw + a[2] * g.len_mix_oof.fillna(0),
                  a_z[0] + a_z[1] * g.z_raw) - center
    fused_pool.update({((m, e), p): float(v) for p, v in zip(g.pid, fz)})
    zlen_pool.update({((m, e), p): float(v) - float(arts[(m, e)]["center_len"]) for p, v in zip(g.pid, g.z_raw)})
orel = {(c, p): v - pool_med[c] for (c, p), v in mlog.items()}


def others(d, c, p):
    v = [d[(c2, p)] for c2 in CONFIGS if c2 != c and (c2, p) in d]
    return (float(np.mean(v)), len(v)) if v else (np.nan, 0)


rows["oth_fused"], rows["n_oth"] = zip(*[others(fused_pool, c, p) for c, p in zip(rows.cfg, rows.pid)])
rows["oth_orel"] = [others(orel, c, p)[0] for c, p in zip(rows.cfg, rows.pid)]
mD = rows.oth_fused.notna().values & have_or & rows.oth_orel.notna().values
s_own, s_oth = -rows.len_fused.values, -rows.oth_fused.values
s_res = -(rows.len_fused.values - rows.oth_fused.values)
s_or, s_oor = -rows.emp_len_rel.fillna(0).values, -rows.oth_orel.fillna(0).values


def within(score, mask):
    res = []
    for c in CONFIGS:
        mm = mask & np.array([x == c for x in rows.cfg])
        if len(np.unique(y[mm])) == 2:
            res.append(auc(y[mm], score[mm]))
    return round(float(np.mean(res)), 3), len(res)


OUT["D_difficulty"] = {
    "n_rows": int(mD.sum()), "others_per_row_median": float(np.median(rows.n_oth[mD])),
    "auc_own_fused": round(auc(y[mD], s_own[mD]), 3), "auc_others_fused": round(auc(y[mD], s_oth[mD]), 3),
    "auc_residual_own_minus_others": round(auc(y[mD], s_res[mD]), 3),
    "ci_own_minus_others": boot_diff(s_own, s_oth, mD),
    "auc_own_oracle": round(auc(y[mD], s_or[mD]), 3), "auc_others_oracle": round(auc(y[mD], s_oor[mD]), 3),
    "auc_residual_oracle": round(auc(y[mD], (s_or - s_oor)[mD]), 3),
    "within_config_mean_auc": {"own_fused": within(s_own, mD), "others_fused": within(s_oth, mD),
                               "own_oracle": within(s_or, mD), "others_oracle": within(s_oor, mD)},
    "auc_problem_chars": round(auc(y, -rows.chars.values), 3), "auc_problem_chars_61": round(auc(y[B61], -rows.chars.values[B61]), 3)}
print("D", OUT["D_difficulty"])

# ---------------------------------------------------------------------------------------------- E
CANDS = [("len", 1.0)] + [("word", a) for a in (1.0, 3.0, 10.0)] + [("char", a) for a in (1.0, 3.0, 10.0)]


def fit_text(kind, alpha, P, yy):
    if kind == "len":
        X = np.log([[len(text[p])] for p in P])
        return ("len", Ridge(alpha=alpha).fit(X, yy))
    vec = TfidfVectorizer(analyzer="word" if kind == "word" else "char_wb",
                          ngram_range=(1, 2) if kind == "word" else (3, 5), min_df=2, sublinear_tf=True)
    X = vec.fit_transform([text[p] for p in P])
    return (vec, Ridge(alpha=alpha).fit(X, yy))


def apply_text(model, P):
    vec, reg = model
    X = np.log([[len(text[p])] for p in P]) if vec == "len" else vec.transform([text[p] for p in P])
    return reg.predict(X)


rows["t_len"] = np.nan
OUT["E_text_pool_rho"] = {}
for c in CONFIGS:
    hp = Path(args.hidden) / f"{safe(*c)}.npz"
    hp_pids = list(np.load(hp, allow_pickle=False)["pids"]) if hp.exists() else list(gens[c])
    P = [p for p in hp_pids if (c, p) in mlog and truth.get(p) is not None]  # the probe's training set
    yy = np.array([mlog[(c, p)] for p in P])
    grp = np.array([group[p] for p in P])
    fold_of = {g: i % 5 for i, g in enumerate(np.random.RandomState(0).permutation(np.unique(grp)))}
    fold = np.array([fold_of[g] for g in grp])
    best = None
    for kind, alpha in CANDS:
        pred = np.zeros(len(yy))
        for k in range(5):
            tr_i, te_i = np.where(fold != k)[0], np.where(fold == k)[0]
            pred[te_i] = apply_text(fit_text(kind, alpha, [P[i] for i in tr_i], yy[tr_i]), [P[i] for i in te_i])
        r = spearmanr(pred, yy).correlation
        if best is None or r > best[0]:
            best = (r, kind, alpha, float(np.median(pred)))
    r, kind, alpha, center = best
    OUT["E_text_pool_rho"][short(c)] = {"rho_text": round(float(r), 3), "model": f"{kind}/{alpha}", "n": len(P)}
    for j in np.where([x == c for x in rows.cfg])[0]:  # leave-template-out refit, as for the prompt probe
        g = rows.grp[j]
        keep = [i for i, p in enumerate(P) if group[p] != g]
        mdl = fit_text(kind, alpha, [P[i] for i in keep], yy[keep])
        rows.loc[j, "t_len"] = apply_text(mdl, [rows.pid[j]])[0] - center
print("E pool rho (text):", OUT["E_text_pool_rho"])
s_z, s_t = -rows.z_len.values, -rows.t_len.values
OUT["E_text_vs_prompt"] = {"auc_prompt_probe_80": round(auc(y, s_z), 3), "auc_text_80": round(auc(y, s_t), 3),
                           "ci_probe_minus_text_80": boot_diff(s_z, s_t),
                           "auc_prompt_probe_61": round(auc(y[B61], s_z[B61]), 3), "auc_text_61": round(auc(y[B61], s_t[B61]), 3),
                           "ci_probe_minus_text_61": boot_diff(s_z, s_t, B61)}
s_c = -rows.chars.values.astype(float)  # raw problem length in characters, no fitting at all
OUT["E_text_vs_prompt"].update({"auc_problem_chars_80": round(auc(y, s_c), 3), "ci_probe_minus_chars_80": boot_diff(s_z, s_c),
                                "auc_problem_chars_61": round(auc(y[B61], s_c[B61]), 3),
                                "ci_probe_minus_chars_61": boot_diff(s_z, s_c, B61)})
print("E", OUT["E_text_vs_prompt"])

# ---------------------------------------------------------------------------------------------- F
bb_pool, mix_pool = {}, {}
prog_full = pd.read_csv(R / "pool_prog_oof.csv")
for (m, e), g in prog_full.groupby(["model_id", "reasoning_effort"]):
    mix_pool.update({((m, e), p): float(v) for p, v in zip(g.pid, g.len_mix_oof)})
OUT["F_pool_rho"] = {}
for c in CONFIGS:
    a = arts[c]
    if "prog_cap" not in a:
        continue
    cap = int(a["prog_cap"])
    sig, mu0, tau = float(a["beh_sigma"]), float(a["beh_mu_center"]), float(a["beh_tau"])
    fin_share = []
    for p, r in gens[c].items():
        L2 = [min(s["len"], cap) for s in r["samples"]]
        F2 = [s["finish"] == "stop" and s["len"] <= cap for s in r["samples"]]
        fin_share.append(np.mean(F2))
        bb_pool[(c, p)] = censored_mu(L2, F2, sig, mu0, tau) - mu0
    keys = [p for p in gens[c] if (c, p) in mix_pool and np.isfinite(mix_pool[(c, p)])]
    tgt = [mlog[(c, p)] for p in keys]
    OUT["F_pool_rho"][short(c)] = {"cap": cap, "n": len(keys), "finished_within_cap": round(float(np.mean(fin_share)), 3),
                                   "rho_progress_probe": round(float(spearmanr([mix_pool[(c, p)] for p in keys], tgt).correlation), 3),
                                   "rho_blackbox_same_traces": round(float(spearmanr([bb_pool[(c, p)] for p in keys], tgt).correlation), 3)}
bb_med = {c: float(np.median([v for (c2, p), v in bb_pool.items() if c2 == c])) for c in CONFIGS if any(k[0] == c for k in bb_pool)}
rows["bb_same"] = [bb_pool.get((c, p), np.nan) - bb_med.get(c, np.nan) for c, p in zip(rows.cfg, rows.pid)]
mF = rows.len_prog.notna().values & rows.bb_same.notna().values
s_p, s_b = -rows.len_prog.fillna(0).values, -rows.bb_same.fillna(0).values
OUT["F_identical_traces"] = {"n_rows": int(mF.sum()), "auc_progress_probe": round(auc(y[mF], s_p[mF]), 3),
                             "auc_blackbox_same_traces": round(auc(y[mF], s_b[mF]), 3),
                             "ci_probe_minus_blackbox": boot_diff(s_p, s_b, mF),
                             "n_rows_61": int((mF & B61).sum()), "auc_progress_probe_61": round(auc(y[mF & B61], s_p[mF & B61]), 3),
                             "auc_blackbox_same_traces_61": round(auc(y[mF & B61], s_b[mF & B61]), 3),
                             "auc_blackbox_behaviour_runs_61": round(auc(y[B61], -rows.len_beh.values[B61]), 3),
                             "auc_forced_answer_agreement_61": round(auc(y[B61], rows.beh_agree_all.values[B61]), 3),
                             "auc_finish_share_61": round(auc(y[B61], rows.beh_finish.values[B61]), 3),
                             "samples_per_problem": dict(Counter(int(len(gens[c][p]["samples"])) for c, p in zip(rows.cfg, rows.pid)
                                                                 if p in gens[c]))}
print("F pool:", OUT["F_pool_rho"])
print("F rows:", OUT["F_identical_traces"])

# ---------------------------------------------------------------------------------------------- G
OUT["G_per_config"] = {}
for name, col in (("len_fused", "len_fused"), ("z_len", "z_len"), ("len_prog", "len_prog")):
    per = {}
    for c in CONFIGS:
        mm = np.array([x == c for x in rows.cfg]) & rows[col].notna().values
        if len(np.unique(y[mm])) == 2:
            per[short(c)] = round(auc(y[mm], -rows[col].values[mm]), 3)
    means = []
    for idx in boot_idx:
        vals_b = []
        for c in CONFIGS:
            ii = idx[np.array([rows.cfg[i] == c for i in idx]) & rows[col].notna().values[idx]]
            if len(np.unique(y[ii])) == 2:
                vals_b.append(roc_auc_score(y[ii], -rows[col].values[ii]))
        if vals_b:
            means.append(np.mean(vals_b))
    mm_all = rows[col].notna().values
    OUT["G_per_config"][name] = {"per_config": per, "mean": round(float(np.mean(list(per.values()))), 3),
                                 "ci_mean": [round(float(np.percentile(means, 2.5)), 3), round(float(np.percentile(means, 97.5)), 3)],
                                 "pooled_auc": round(auc(y[mm_all], -rows[col].values[mm_all]), 3), "n": int(mm_all.sum()),
                                 "pooled_auc_61": round(auc(y[mm_all & B61], -rows[col].values[mm_all & B61]), 3)}
    print("G", name, OUT["G_per_config"][name])
mP = rows.len_prog.notna().values  # rows with a progress score: the three scores on the same rows
OUT["G_same_rows"] = {"n": int(mP.sum()), "rows_without_progress": dict(Counter(short(c) for c in rows.cfg[~mP])),
                      "auc_fused": round(auc(y[mP], -rows.len_fused.values[mP]), 3),
                      "auc_prompt_probe": round(auc(y[mP], -rows.z_len.values[mP]), 3),
                      "auc_progress_probe": round(auc(y[mP], -rows.len_prog.values[mP]), 3)}
print("G same rows:", OUT["G_same_rows"])

# ---------------------------------------------------------------------------------------------- H
OUT["H_truncation"] = {}
for c in CONFIGS:
    g = gens[c]
    if not g:
        continue
    all_tr = np.mean([all(s["finish"] == "length" for s in r["samples"]) for r in g.values()])
    any_tr = np.mean([any(s["finish"] == "length" for s in r["samples"]) for r in g.values()])
    smp = np.mean([s["finish"] == "length" for r in g.values() for s in r["samples"]])
    OUT["H_truncation"][short(c)] = {"problems": len(g), "all_samples_truncated": round(float(all_tr), 3),
                                     "any_sample_truncated": round(float(any_tr), 3), "samples_truncated": round(float(smp), 3)}
print("H", OUT["H_truncation"])

# ---------------------------------------------------------------------------------------------- I
def thresholds(exclude):
    th = {}
    for c in CONFIGS:
        vals_f, vals_z = [], []
        for p, r in gens[c].items():
            if p in exclude or truth.get(p) is None or (c, p) not in fused_pool:
                continue
            fin = [s for s in r["samples"] if s["finish"] == "stop"]
            ok = sum(s["ans"] == truth[p] for s in fin)
            if len(fin) > 0 and ok == len(fin):
                vals_f.append(fused_pool[(c, p)])
                vals_z.append(zlen_pool[(c, p)])
        th[c] = (float(np.quantile(vals_f, 0.7)), float(np.quantile(vals_z, 0.7)), len(vals_f))
    return th


th_all = thresholds(set())
no_answer = {p["pid"] for p in problems if p["answer"] is None}
th_ex = thresholds(no_answer)
OUT["I_thresholds"] = {short(c): {"theta_recomputed": round(th_all[c][0], 3), "theta_artifact": round(float(arts[c]["cap_theta"]), 3),
                                  "theta_without_22": round(th_ex[c][0], 3), "B_size": th_all[c][2], "B_size_without_22": th_ex[c][2]}
                       for c in CONFIGS}
pred_ex = np.array([f <= th_ex[c][0] for f, c in zip(rows.len_fused, rows.cfg)])
OUT["I_v3_without_22"] = recall(pred_ex, np.ones(len(y), bool))
print("I", OUT["I_thresholds"])
print("I v3 rule with B_c excluding the 22 majority-vote problems:", OUT["I_v3_without_22"])

# ---------------------------------------------------------------------------------------------- J
# Solve rate: share of all traces that are correct (a trace cut at 32k counts as unsolved). The reliably solved set
# B_c and the other configurations' failure rate use finished traces only, as in section I.
# Counting cut traces as unsolved ties the solve rate to length by construction where many traces are cut, so the same
# correlation is also computed from finished traces only (problems with at least one finished trace; solve rate and
# mean log length over the finished traces).
ADVISED_AGAINST = {"aime_2024_I", "aime_2024_II", "aime_2025", "aime_2026"}
rate_all, rate_fin, in_b, mlog_fin = {}, {}, {}, {}
for c in CONFIGS:
    for p, r in gens[c].items():
        if truth.get(p) is None:
            continue
        fin = [s for s in r["samples"] if s["finish"] == "stop"]
        ok = sum(s["ans"] == truth[p] for s in fin)
        rate_all[(c, p)] = ok / len(r["samples"])
        rate_fin[(c, p)] = ok / len(fin) if fin else np.nan
        mlog_fin[(c, p)] = float(np.mean([np.log1p(s["len"]) for s in fin])) if fin else np.nan
        in_b[(c, p)] = len(fin) > 0 and ok == len(fin)
OUT["J_length_vs_reliability"] = {}
for c in CONFIGS:
    ps = [p for p in gens[c] if (c, p) in rate_all]
    rho_pool = spearmanr([rate_all[(c, p)] for p in ps], [-mlog[(c, p)] for p in ps])
    pf = [p for p in ps if np.isfinite(rate_fin[(c, p)])]
    rho_fin = spearmanr([rate_fin[(c, p)] for p in pf], [-mlog_fin[(c, p)] for p in pf])
    B = [p for p in ps if in_b[(c, p)] and (c, p) in fused_pool]
    xs, fs = [], []
    for p in B:
        v = [rate_fin[(c2, p)] for c2 in CONFIGS if c2 != c and np.isfinite(rate_fin.get((c2, p), np.nan))]
        if v:
            xs.append(fused_pool[(c, p)])
            fs.append(1.0 - float(np.mean(v)))
    rho_b = spearmanr(xs, fs)
    OUT["J_length_vs_reliability"][short(c)] = {
        "n_pool": len(ps), "rho_solve_rate_vs_minus_length": round(float(rho_pool.correlation), 3),
        "B_size": len(B), "B_size_without_aime_2024_2026": sum(source[p] not in ADVISED_AGAINST for p in B),
        "rho_fused_vs_others_failure_in_B": round(float(rho_b.correlation), 3), "n_in_B_with_others": len(xs),
        "p_solve_rate_vs_minus_length": round(float(rho_pool.pvalue), 4),
        "n_with_finished_trace": len(pf),
        "rho_solve_rate_vs_minus_length_finished_traces": round(float(rho_fin.correlation), 3),
        "p_solve_rate_vs_minus_length_finished_traces": round(float(rho_fin.pvalue), 4),
        "p_fused_vs_others_failure_in_B": round(float(rho_b.pvalue), 4)}
print("J", OUT["J_length_vs_reliability"])

# ---------------------------------------------------------------------------------------------- K
# Official label rule on the stored drop: robust if the largest drop is <= 0.10, non-robust if >= 0.25, else unlabelled.
sample = ROOT / "data/raw/aimo-interp-challenge-sample-full/data.parquet"
if sample.exists():
    sf = pd.read_parquet(sample)
    sf = sf[sf.permutation_type.isin(["rephrase", "rename", "domain", "distract", "typos"])]
    cs = sf.groupby(["model_id", "problem_id"]).agg(base=("base_accuracy", "first"), max_drop=("absolute_accuracy_decay", "max"))

    def robust_share(sel):
        rob, non = int((cs.max_drop[sel] <= 0.10).sum()), int((cs.max_drop[sel] >= 0.25).sum())
        return {"cases": int(sel.sum()), "robust": rob, "nonrobust": non, "robust_of_labelled": f"{rob}/{rob + non}"}

    OUT["K_sample_release"] = {"cases": int(len(cs)), "model_settings": int(sf.model_id.nunique()),
                               "problems": int(sf.problem_id.nunique()),
                               "base_accuracy_1.0": robust_share((cs.base >= 0.999).values),
                               "base_accuracy_0.7_to_0.9": robust_share(((cs.base >= 0.699) & (cs.base <= 0.901)).values)}
    print("K", OUT["K_sample_release"])
else:
    print("K skipped: `python experiments/download_data.py --all` fetches the organisers' sample release")

Path(args.out).parent.mkdir(parents=True, exist_ok=True)
Path(args.out).write_text(json.dumps(OUT, indent=1), encoding="utf-8")
print("wrote", args.out)
