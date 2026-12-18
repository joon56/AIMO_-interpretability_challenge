# Retrain without the AIME 2024-2026 pool problems

The organizers advised against using AIME 2024-2026 problems. The problem pool contains 90 of them (`aime_2024_I`,
`aime_2024_II`, `aime_2025`, `aime_2026`), and the submitted bundles were trained on the full pool. This folder holds the
same pipeline retrained without those 90 problems, a check that the review of the report asked for. Nothing in this folder
was submitted.

| path | what |
|---|---|
| `train_probe.log`, `train_progress.log`, `fuse.log`, `capability.log` | console output of the four training steps |
| `report/*.csv` | probe outputs and decision tables, same layout as [`../v1/report/`](../v1/report) (`pid` only, no problem text) |
| `art_v3/` | the resulting artifacts with the capability-aware thresholds (7 x `.npz`, same format as [`../v3/art/`](../v3/art)) |

## Commands

They need the problem pool and the released hidden states (README, "Reproduce", steps B and C).

```bash
O=/tmp/aimo_noaime                 # outside git: the rebuilt report CSVs contain problem text
X=aime_2024_I,aime_2024_II,aime_2025,aime_2026
python experiments/train_probe.py    --gen runs/pod/runs/gen --hidden runs/pod/runs/hidden --art $O/art_probe --report $O/report --exclude-sources $X
python experiments/train_progress.py --gen runs/pod/runs/gen --progress runs/pod/runs/progress --art $O/art_probe --out $O/art_prog --report $O/report --exclude-sources $X
python experiments/fuse.py           --report $O/report --art $O/art_prog --out $O/art_fused
python experiments/make_v2_artifacts.py --art $O/art_fused --out $O/art_v2
python experiments/capability_threshold.py --report $O/report --art $O/art_v2 --rho 0.7 --out $O/art_v3
```

`--exclude-sources` removes the named pool sources from probe fitting, layer choice and centring. The cross-validation folds
are still drawn over all template groups, and the official rows are still scored. Without the option the scripts reproduce
the published artifacts exactly. Rerun on 18 Dec 2026 from a clone of this repository and the released hidden states:
`art_v3` is reproduced array for array (266 arrays).

## Result

| | full pool (submitted) | without AIME 2024-2026 |
|---|---:|---:|
| pool problems (Olmo / DeepSeek subsets) | 322 (108 / 144) | 232 (48 / 84) |
| official rows, AUC of the prompt probe | 0.768 | 0.790 |
| official rows, AUC of the fused score | 0.804 | 0.797 |
| pool-median threshold (v2 rule): accuracy / balanced accuracy | 0.763 / 0.716 | 0.750 / 0.692 |
| capability-aware threshold, level 0.7 (v3 rule): accuracy / balanced accuracy | 0.788 / 0.749 | 0.750 / 0.662 |
| prompt probe alone at its own capability-aware threshold (v3p rule): accuracy / balanced accuracy | 0.700 / 0.689 | 0.763 / 0.747 |
| balanced accuracy at levels 0.5 / 0.6 / 0.7 / 0.75 / 0.8 | 0.720 / 0.762 / 0.749 / 0.709 / 0.646 | 0.785 / 0.667 / 0.662 / 0.670 / 0.646 |

Per configuration (pool Spearman of the prompt probe / the fused score against the measured mean log length; threshold
$\theta_c$ at level 0.7; number of reliably solved pool problems that the threshold is computed on):

| configuration | Spearman, full pool | Spearman, without | $\theta_c$, full pool | $\theta_c$, without | set size, full pool | set size, without |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.5-4B | 0.69 / 0.72 | 0.68 / 0.71 | -0.04 | -0.04 | 157 | 106 |
| Skywork-OR1-Math-7B | 0.52 / 0.56 | 0.50 / 0.54 | -0.05 | -0.06 | 118 | 74 |
| Olmo-3-7B-Think | 0.53 / 0.55 | 0.45 / 0.45 | -0.03 | -0.00 | 49 | 22 |
| DeepSeek-R1-0528-Qwen3-8B | 0.44 / 0.50 | 0.39 / 0.46 | -0.04 | -0.01 | 45 | 25 |
| gpt-oss-120b, low | 0.39 / 0.98 | 0.43 / 0.99 | +0.17 | +0.27 | 87 | 53 |
| gpt-oss-120b, medium | 0.46 / 0.74 | 0.44 / 0.66 | -0.01 | -0.01 | 152 | 97 |
| gpt-oss-120b, high | 0.63 / 0.74 | 0.61 / 0.73 | +0.16 | +0.15 | 253 | 171 |

Without the AIME problems only 12 Olmo problems have progress states, so Olmo's fusion drops the progress probe and uses the
prompt probe alone.

The AUCs are those of the scores themselves on the 80 official rows (`fuse.log` prints a cross-validated logistic AUC instead,
0.796 in both runs). Accuracies are rounded half up: 61/80 = 0.7625 and 63/80 = 0.7875 are exact ties, which the scripts
print as 0.762 and 0.787 (`capability.log` in this folder shows 0.762 for 61 of 80 rows). To recompute the rows of the first table from the files in this folder:

```bash
python experiments/review_analyses.py --report runs/noaime/report --art runs/noaime/art_v3 --out review_noaime.json
# section B: per-class recall, accuracy and balanced accuracy of the three rules; section G: AUC of the scores (pooled_auc)
```

## Reading

The ranking quality of the scores does not depend on the AIME 2024-2026 problems: the AUC on the official rows stays at
0.80. The capability-aware threshold is less stable. It is a quantile over the reliably solved pool problems; that set
shrinks by a third to a half, the thresholds move (by about 0.10 for gpt-oss low, by about 0.03 or less for the others), and the
two-case gain of the v3 rule over the pool median on the official rows disappears. In this retrain the prompt probe alone, at its
own threshold, even gets one more official row right than the fused rule (61 against 60 of 80), the reverse of the full-pool order
(56 against 63). The report therefore argues for the v3 rule by
its mechanism, not by its score, and states that the submitted bundles are the original ones, trained on the full pool.
