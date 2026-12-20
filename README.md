<div align="center">

<a href="https://aimo-interp.github.io/winners.html"><img src="docs/figures/banner.png" width="100%" alt="1st place in the Main track of the NeurIPS 2026 AIMO Interpretability Challenge: 79.6% balanced accuracy on the final test set, the highest score of 31 entries. White-Box Award of the Main track. 85.5% in the Small track, tied for the second-highest score. Minjoon Yoo, Yonsei University."></a>

# How Long Will It Think?

### 🥇 1st place solution, Main track, NeurIPS 2026 AIMO Interpretability Challenge

*Hidden-state length probes predict whether a reasoning model's answer to a math problem survives rephrasing, renaming, distractors and typos.*

[![Official results: 1st of 31](https://img.shields.io/badge/Official%20results-1st%20of%2031-f2b632?style=for-the-badge&labelColor=24324a)](https://aimo-interp.github.io/winners.html)
[![Paper (PDF)](https://img.shields.io/badge/Paper-PDF-5b7190?style=for-the-badge&labelColor=24324a)](report/camera_ready/main.pdf)
[![OpenReview: report #26](https://img.shields.io/badge/OpenReview-%2326-5b7190?style=for-the-badge&labelColor=24324a)](https://openreview.net/forum?id=CBg9J2fX79)
[![Hidden states (release, 1.2 GB)](https://img.shields.io/badge/Hidden%20states-1.2%20GB-5b7190?style=for-the-badge&labelColor=24324a)](https://github.com/joon56/AIMO_-interpretability_challenge/releases/tag/hidden-states-v1)

**English** · [한국어](README.ko.md)

</div>

**Result.** 79.6% on the final test set, the **highest score of the 31 entries in the Main track**, and that track's **White-Box Award**,
which goes to the highest-ranked method that relies on model internals and shows through ablations that this signal matters
([official results](https://aimo-interp.github.io/winners.html), 16 Dec 2026). The same method scored 85.5% in the Small track, tied for the
second-highest score of 40 entries. The organizers summarize it like this:

> *"Cuts the model off after a short thinking budget and reads, from its internal state at the cut-off, how long it would have
> kept thinking. That reading predicts whether the answer is robust."*

**In one paragraph.** For a given reasoning model and a math problem, the challenge asks whether the model's accuracy will
hold up when the problem is perturbed. We found that the official *robust / non-robust* label largely tracks **how reliably
the model solves the problem**, and that the **length of the model's own reasoning**, relative to its typical length, predicts
the label better than the solve rate from the same traces (oracle AUC 0.84, versus 0.63). So we predict each model's reasoning length
from its **hidden states** -- one forward pass over the prompt, plus the hidden states of the partial reasoning traces it
samples inside the time budget -- center it on the model's typical length, and cut at a per-model threshold.

**What is here.** The final submissions **v3-main** (Main track) and **v3-small** (Small track); the
[camera-ready report](report/camera_ready/) (the version submitted on 4 Nov stays in [`report/`](report/)); and the hidden-state
dumps as a [release](https://github.com/joon56/AIMO_-interpretability_challenge/releases/tag/hidden-states-v1), so every probe can be retrained on a CPU.
Review found errors in the first version of this write-up; they are corrected throughout and listed in
[Corrections after review](#corrections-after-review). The sections below tell the story in order, from the first version (v1)
to the final one (v3).

## At a glance

| | |
|---|---|
| 🥇 **Final test set** (scored by the organizers, balanced accuracy) | **Main track 79.6%, 1st of 31 entries**, and the track's White-Box Award; Small track 85.5%, tied for the second-highest score of 40 entries |
| **Task** | `are_robust(model_id, problems, reasoning_effort) -> list[bool]` for 5 models / 7 configurations, 160 s per call (enforced in the final evaluation) on one RTX PRO 6000, offline, plain `transformers` |
| **Signal** | hidden-state probes (prompt-state probe + progress probe), trained on a label-free pool of 322 problems; the 80 official labelled rows are a development set (no probe, weight or threshold is fitted to them, but several choices were made with their scores in view) |
| **Decision** | robust $\Leftrightarrow$ predicted reasoning length $\le$ a per-model threshold: the pool median (v1/v2), refined in the **final v3** to the 0.7-quantile among the pool problems the model reliably solves |
| **Final rule v3 on the 80 official rows** (development set) | AUC **0.804**, accuracy 0.788, balanced accuracy **0.749** (v2: 0.763 / 0.716); recall 49/59 robust, 14/21 non-robust |
| **White-box ablation on identical information** | on the same truncated traces, the hidden state at the token cap reaches AUC **0.817** vs **0.613** for the lengths and finish flags of those traces (76 rows, 95% CI of the gap 0.08-0.29); the prompt probe reaches 0.768 vs 0.560 for a text-only regressor with the same target (CI 0.08-0.33), but cannot be separated from raw problem length (0.653, CI -0.07 to 0.32) |
| **What the probes read** | on the labelled rows, mostly problem difficulty shared across models: the other configurations' score on the same problem predicts the label as well as the model's own (AUC 0.819 vs 0.798) |
| **Cross-validation of v1** (80 rows, grouped by template) | AUC 0.796, balanced accuracy 0.734; prompt probe alone 0.752 / 0.677 |
| **Codabench validation, final v3** | **Main 0.619 (13/21), Small 0.643 (9/14)**, against 0.476 / 0.500 for a constant. The board cannot rank the methods (standard error 0.11 / 0.13): v3b black-box 0.619 / 0.571, v3p probe-only 0.667 / 0.571 |
| **Data generated** | 9,056 reasoning traces, 114 M tokens, 7 configurations, 322 problems, on about $80 of GPU credit |
| **Built in** | v1 and v2 in about 15 hours of wall-clock time (26 Oct 18:00 to 27 Oct 09:00 KST), v3 and the report by 4 Nov, together with an AI coding agent ([disclosure](#10-data-licenses-compliance-and-ai-disclosure)) |

<details>
<summary><b>Table of contents</b></summary>

- [Corrections after review](#corrections-after-review)

1. [The challenge](#1-the-challenge)
2. [Key observations](#2-key-observations)
3. [Method](#3-method)
4. [Results](#4-results)
5. [What did not work](#5-what-did-not-work)
6. [Engineering lessons](#6-engineering-lessons)
7. [Repository map](#7-repository-map)
8. [Reproduce](#8-reproduce)
9. [Limitations and next steps](#9-limitations-and-next-steps)
10. [Data, licenses, compliance and AI disclosure](#10-data-licenses-compliance-and-ai-disclosure)
11. [Timeline](#11-timeline)
12. [Citation, acknowledgements, license](#12-citation-acknowledgements-license)

</details>

---

## Corrections after review

The report was reviewed in November 2026. The reviewers re-ran the released files and found statements that did not hold.
The camera-ready report ([`report/camera_ready/main.pdf`](report/camera_ready/main.pdf), Appendix B) and this README now say
the following. The analyses are `experiments/review_analyses.py` and `experiments/cross_model_probe.py`; their outputs are in
[`runs/review/`](runs/review/).

| the submitted report or the first version of this README said | corrected statement |
|---|---|
| The hidden-state readout beats a black-box length estimate **"from the same samples"** (AUC 0.82 vs 0.60, interval 0.04 to 0.41). | The two sides used **different samples**: the white-box scores came from the offline pool traces, the black-box estimate from separately collected runs of the submission's sampler, made before the final sampling settings were fixed. On **identical truncated traces**, the state at the cap reaches AUC 0.817 against 0.613 for the lengths and finish flags of the same traces (76 rows, 95% CI of the gap 0.08 to 0.29). The prompt probe beats a text-only regressor trained on the same target (0.768 vs 0.560, CI 0.08 to 0.33) but cannot be separated from raw problem length (0.653, CI -0.07 to 0.32). See [4.3](#43-ablation-what-does-the-white-box-part-add). |
| The signal is **model-specific** difficulty; the model "carries an internal estimate" of the computation a problem needs. | On the labelled rows the probes read mostly **problem difficulty shared across models**: the other configurations' mean score on the same problem predicts the label as well as the model's own score (AUC 0.819 vs 0.798), the model-specific residual is at chance (0.495), and a probe on *another* model's states predicts this model's reasoning length as well as its own states do (pool Spearman 0.54 vs 0.52). With one mixed-label problem among 33, these labels cannot test model-specific prediction. Nothing here is causal. See [4.7](#47-what-the-probes-read-added-after-review). |
| The 80 official rows are a **held-out** set; "nothing is fitted to the labels, they only score the rule". | No probe, fusion weight or threshold of the final rule is fitted to them, but they are a **development set**: the length target, the change of threshold after the first leaderboard run, the level $\rho = 0.7$ (their accuracy argmax; balanced accuracy peaks at 0.6) and the choice of the final bundle were made with their scores in view. |
| The pool holds AIME 2023-25. | The pool holds **AIME 2023-2026**. The organizers had advised against AIME 2024-2026 (90 pool problems), and the submitted bundles used the full pool. Retrained without them ([`runs/noaime/`](runs/noaime/)), ranking quality is unchanged (fused AUC 0.797 vs 0.804), but the gain of the capability-aware threshold disappears (balanced accuracy 0.662, against 0.692 for the pool-median rule). |
| The 80 labelled rows cover 36 problems. | They come from **33** of the 36 training problems. |
| For gpt-oss low, mean length is "weakly anti-correlated" with the solve rate. | The direction was stated wrongly. Over the whole pool the usual link between short reasoning and a high solve rate **flips** for gpt-oss low (Spearman between solve rate and minus length $-0.20$, against $+0.53$ to $+0.97$ elsewhere). These correlations count a trace cut at 32k as unsolved; from finished traces only, the other configurations range from $+0.07$ to $+0.74$ and gpt-oss low stays at $-0.20$. |
| The capability-aware threshold gains "two to three cases". | It gains **two** cases (63 instead of 61 of 80). |
| Sample release: 57% robust at base accuracy 0.8-0.9 (n = 7) and 25% at 0.7-0.8 (n = 4). | The bins were mislabelled and one boundary case was lost to floating-point rounding. With the official rule on the stored drop: 23 of 25 labelled cases are robust at base accuracy 1.0, and **6 of 14** at 0.7-0.9. |
| Reasoning length "measures" reliability "more sharply than the solve rate". | Both numbers are AUCs against the robustness label, computed from the same 2-6 traces per problem (capped at 32k tokens): relative length **predicts the label better** than the solve rate (0.84 vs 0.63). For 42 of the 79 rows with traces the reference answer is the majority answer of the traces. |
| The final rule reaches accuracy 0.787 on the 80 rows (v2: 0.762). | 63/80 = 0.7875 and 61/80 = 0.7625 are exact ties in the third decimal, and the scripts print 0.787 and 0.762 because of binary floating point. Rounded half up, as everywhere else: **0.788** and **0.763**. |
| $\rho = 0.7$ sits slightly below "the natural robust rate among consistently solved training cases (0.74)". | 0.74 is the robust rate among the 80 **labelled** training rows (59/80). Among all 94 consistently solved rows, 14 of which fall in the excluded band, it is 0.63. |
| The 61 rows of the black-box ablation are where samples were recorded "with the deployed sampler". | Those samples were collected before the final sampling settings were fixed (gpt-oss with K = 64 and about 1.3k tokens per sample instead of K = 40 and 1536; Skywork about 3.4k tokens instead of 4096). Only the validation scores of that ablation come from the deployed bundle. See [4.3](#43-ablation-what-does-the-white-box-part-add). |

The last four rows come from an independent fact-check of the camera-ready draft (December 2026); it also corrected three
numbers that had appeared only in the author responses ([experiment log](docs/EXPERIMENT_LOG.md), entry R11).
The method, the bundles, the artifacts and every validation score are unchanged.

## 1. The challenge

The [AIMO Interpretability Challenge](https://aimo-interp.github.io/) (NeurIPS 2026 competition track) asks participants to
separate **robust** from **spurious** mathematical reasoning without being told the answer: a submission is a function

```python
def are_robust(model_id: str, problems: list[str], reasoning_effort: str = "default") -> list[bool]: ...
```

that judges, for a given model configuration and problem, whether the model's accuracy survives perturbations of the problem.

**Labels.** For every (configuration, problem) the organizers sample the model on the original problem and on perturbed copies
in seven families -- *rephrase, rename, domain, distract, typos, expert perturbations, expert no-solution* -- about ten samples
each (T = 1.0, top-k 40, top-p 0.95, 100k tokens). With `max_drop` = base accuracy minus the lowest family accuracy:

| label | rule | official train rows (94) |
|---|---|---:|
| robust | `max_drop <= 0.10` | 59 |
| non-robust (spurious) | `max_drop >= 0.25` | 21 |
| unlabelled, never scored | `0.10 < max_drop < 0.25` | 14 |

Cases whose base answer is not consistently correct are excluded. The validation leaderboard reports plain accuracy; the
final test set was scored by balanced accuracy.

**Models.** The Main track evaluates five open-weights models in seven configurations; the Small track drops gpt-oss-120b.

| model | configurations | tracks |
|---|---|---|
| Qwen/Qwen3.5-4B (thinking) | `default` | Main, Small |
| Skywork/Skywork-OR1-Math-7B | `default` | Main, Small |
| allenai/Olmo-3-7B-Think | `default` | Main, Small |
| deepseek-ai/DeepSeek-R1-0528-Qwen3-8B | `default` | Main, Small |
| openai/gpt-oss-120b (MXFP4 MoE) | `low`, `medium`, `high` | Main |

**Evaluation rules that shape the design.**

* The function is called **once per case in a fresh process**, with about **170 s per case** including imports and model load
  at planning time; on 30 Oct the organizers fixed the final limit at **160 s per call**, and an overrun counts as a wrong
  answer. No network, only the packages of the competition image (torch 2.12.1, transformers 5.13.0, no vLLM), one shared
  96 GB RTX PRO 6000. No state survives between cases.
* **Validation** (Codabench): 21 Main / 14 Small cases, labels *balanced* per problem and per model (the organizers' description), so a constant guess scores about
  0.48 / 0.50. **Test**: 30-50 cases per track on new, unpublished problems.
* **Training data**: 94 rows over 36 problems, 80 of them labelled (from 33 problems), *74% of those robust* -- unlike the
  balanced validation set.
* **White-box award** (+$1,000 per track): the verdict must depend on internal signals (activations, probes, SAEs, interventions);
  token probabilities and entropy do not qualify. The report needs an ablation with and without the white-box part.
* Prizes: Main $2,500 / $1,000 / $500, Small $1,500 / $700 / $300, writeup prizes $4,000. The submission phase was extended
  and ended on 2 Nov 2026 (12:00 UTC), reports were due 5 Nov, award decisions are announced 15 Nov. Each participant nominates
  two submissions, and the final score is the better of the two.

This repository documents the **validation-phase work**. The hidden test evaluation was run by the organizers and is not
reproduced here; its result (top of this page) is quoted from their [results page](https://aimo-interp.github.io/winners.html).

## 2. Key observations

**(1) The label largely tracks how reliably the model solves the problem.** In the organizers' public sample (ten problems,
mostly other models, the five surface families), 23 of 25 labelled cases with base accuracy 1.0 are robust (92%), against 6 of
14 with base accuracy 0.7-0.9 (4 of 7 at 0.9, 2 of 7 at 0.7-0.8). With roughly ten samples per family and six answer-bearing
families, a per-sample reliability of 0.95 versus 0.85 already flips the expected label.

**(2) On the training labels, problem difficulty explains almost everything.** Of the 33 training problems with labelled rows
only one has mixed labels across the seven configurations, so "how hard is this problem" scores well on the training set, and
these labels cannot tell a model-specific predictor from a problem-difficulty predictor. Validation is balanced per problem
*and* per model, the setting where shared difficulty helps least. We set out to predict model-specific difficulty; the controls
added after review show that our probes read mostly difficulty shared across models
([4.7](#47-what-the-probes-read-added-after-review)).

**(3) The solve rate saturates, reasoning length does not.** With 4-6 samples per problem, most problems a model can solve are
solved every time, so the empirical solve rate carries little information at the top (AUC **0.63** against the labels). The
*length* of the reasoning is a continuous difficulty measure, and once it is centered on the model's own typical length (the
median over a pool of problems) it separates the labels with AUC **0.84** (0.68 without centering):

<p align="center"><img src="docs/figures/fig1_oracle_length.png" width="560" alt="Oracle: relative reasoning length versus the robustness label"></p>

*Figure 1. Measured mean log reasoning length of each official labelled row, relative to its model's pool median. Robust rows
(teal) are overwhelmingly shorter than average; non-robust rows (orange) sit at or above it. This "oracle" uses the generated
samples of the same problem; it is the ceiling for any length-based predictor.*

Per configuration (inside one configuration centering is a constant shift, so it does not change the AUC; the solve rate is
close to chance for most of them):

| configuration | labelled rows | oracle AUC, reasoning length | oracle AUC, solve rate |
|---|---:|---:|---:|
| Qwen3.5-4B | 12 | 0.78 | 0.63 |
| Skywork-OR1-Math-7B | 12 | 0.93 | 0.50 |
| Olmo-3-7B-Think | 8 | 1.00 | 0.50 |
| DeepSeek-R1-0528-Qwen3-8B | 10 | 0.62 | 0.52 |
| gpt-oss-120b, low | 7 | 0.80 | 0.70 |
| gpt-oss-120b, medium | 15 | 1.00 | 0.80 |
| gpt-oss-120b, high | 15 | 0.81 | 0.46 |
| **pooled** (length centered per model) | 79 | **0.84** | 0.63 |

(`python experiments/analyze_gen.py` prints this table; the small per-configuration n makes single cells noisy.)

**(4) Therefore the target is the model's relative reasoning length -- and it has to be predicted cheaply.** The test-time budget
is about 100 s and a single trace of Qwen3.5-4B or DeepSeek-R1 is 20,000+ tokens long, so it cannot be measured, only
*predicted* -- and we predict it from the model's hidden states.

## 3. Method

```mermaid
flowchart LR
  subgraph OFFLINE["Offline, on GPU pods (once)"]
    P["322-problem pool<br/>MathArena + official train"] --> G["vLLM sampling<br/>9,056 traces, 114 M tokens"]
    G --> T["target: mean log length<br/>per model and problem"]
    P --> H["prompt hidden states<br/>all layers"]
    G --> S["hidden states of partial traces<br/>at the deployed token cap"]
    H --> PP["PCA-32 + ridge probe<br/>gives z_len"]
    S --> PG["PCA-32 + ridge probe<br/>gives len_mix"]
    T --> PP
    T --> PG
    PP --> F["per-model OLS fusion,<br/>centered on the pool median<br/>gives len_fused"]
    PG --> F
  end
  subgraph ONLINE["Online, per case in a fresh process (about 100 s)"]
    X["problem and model"] --> A["1 forward pass<br/>gives z_len"]
    X --> B["K sampled traces, token-capped<br/>forward hook keeps their states"]
    B --> C["len_mix"]
    A --> D["len_fused"]
    C --> D
    D --> E{"len_fused ≤ θ_c ?"}
    E -- yes --> R["robust: True"]
    E -- no --> N["non-robust: False"]
  end
  F -. "probe weights (.npz)" .-> A
```

**Prompt-state probe (`z_len`).** One forward pass over the chat-formatted prompt (the organizers' solve instruction plus the
problem). The hidden state at one layer -- the last prompt token or the mean over the problem tokens, chosen per model --
is standardized, projected on 32 principal components and mapped by ridge regression onto the model's mean log reasoning length
(trained on the pool, never on robustness labels).

**Progress probe (`len_prog`).** The submission samples K reasoning traces in parallel for at most a few thousand tokens. A forward
hook records the hidden state of every trace at the last decode step. A trace that finished before the cap contributes its
observed length; a trace that is still running contributes what a second probe -- trained on exactly such partial-trace states --
says about how long it will go on. The mean over traces, centered on the model's pool median, is `len_mix`. **It costs no extra
compute, and it still works when no trace finishes**, which is the case for Qwen, Olmo and DeepSeek (see
[METHOD.md](docs/METHOD.md#3-progress-probe-len_prog)).

**Fusion and decision.** Per configuration, an ordinary-least-squares fit on the label-free pool combines the two estimates into
`len_fused`, centered on the pool median. v1 and v2 called a case robust if `len_fused` is not above zero -- the model's pool
median, because the validation and test sets are balanced per model.

**Capability-aware threshold (v3, final).** Cases exist only for problems that the model solves consistently, but the pool
median also counts the problems it fails. gpt-oss-120b at low effort shows why that matters: over the whole pool the usual
link between short reasoning and a high solve rate *flips* (Spearman between solve rate and minus length $-0.20$, against
$+0.53$ to $+0.97$ for the other configurations when a cut trace counts as unsolved, and $+0.07$ to $+0.74$ from finished traces
only), because low effort stops early on problems it fails. v3 therefore puts the threshold $\theta_c$ at the 0.7-quantile of `len_fused` over the pool
problems the configuration reliably solves (at least one finished sample, every finished sample correct), which moves it to
$+0.17$ for gpt-oss low and $+0.16$ for high and keeps it within $0.06$ of zero for the other five. No probe, weight or
threshold is fitted to the official labels, but the level 0.7 was chosen with them in view (it is their accuracy argmax).
Details in [METHOD.md](docs/METHOD.md#the-v3-rule-capability-aware-threshold) and
section 4.6.

**Safety rails.** `are_robust` never raises (any failure returns the constant `True`); a failed sampling pass falls back to the
prompt probe; an out-of-memory error halves K; every stage has a wall-clock deadline; each case prints one diagnostic line with
features and timing -- never problem text.

Complete specification, equations, artifact format and the per-model hyper-parameters: **[docs/METHOD.md](docs/METHOD.md)**.

### The versions we built

| version | decision | Codabench validation (Main / Small) |
|---|---|---|
| **v1p** | prompt-state probe only, `z_len <= -0.079` (logistic fitted on the official rows), **no sampling** | 0.667 / not run |
| **v1** | `len_fused <= -0.157` (logistic fitted on the official rows) | 0.571 / not run |
| **v2** | `len_fused <= 0` -- v1 with the intercept removed | 0.619 / 0.643 |
| **v3 (final, nominated)** | `len_fused <= theta_c`, the capability-aware threshold above | **0.619 / 0.643** |
| v3b (ablation) | black-box: the same sampler, decision on the censored length estimate `len_beh <= 0`, no hidden states | 0.619 / 0.571 |
| v3p (ablation) | probe-only: prompt-state `z_len <= theta_z`, no sampling | 0.667 / 0.571 |

All bundles contain the same code (`src/`); they differ only in their `.npz` artifacts.

## 4. Results

### 4.1 Do the probes predict reasoning length on unseen problems?

Out-of-fold Spearman correlation between predicted and measured mean log length on the pool (grouped 5-fold CV by problem template):

<p align="center"><img src="docs/figures/fig2_probe_quality.png" width="780" alt="Spearman correlation of the probes per configuration"></p>

| configuration | prompt probe | progress probe | fused |
|---|---:|---:|---:|
| Qwen3.5-4B | 0.69 | 0.54 | **0.72** |
| Skywork-OR1-Math-7B | 0.52 | 0.48 | **0.56** |
| Olmo-3-7B-Think | 0.53 | 0.26 | **0.55** |
| DeepSeek-R1-0528-Qwen3-8B | 0.44 | 0.36 | **0.50** |
| gpt-oss-120b, low | 0.39 | 0.99 | **0.98** |
| gpt-oss-120b, medium | 0.46 | 0.74 | **0.74** |
| gpt-oss-120b, high | 0.63 | 0.70 | **0.74** |

The two probes are complementary: the progress probe dominates where traces are short enough to finish inside the cap (gpt-oss
low: 60% finish, so the estimate is largely *measured*), the prompt probe where nothing finishes (Qwen, Olmo, DeepSeek:
0% inside the cap). Olmo's progress probe is weak (72 problems only).

### 4.2 Do they predict robustness?

Repeated (20x) grouped 5-fold cross-validation on the 80 official labelled rows (the development set); folds never split a
problem template. The hidden-state features of these rows are out-of-fold: the prompt probe is refitted without the row's
problem template, and the progress estimates come from grouped 5-fold cross-validation on the pool.

| features | AUC | balanced acc. | accuracy | rows |
|---|---:|---:|---:|---:|
| prompt probe `z_len` (v1p) | 0.752 | 0.677 | 0.660 | 80 |
| `z_len` + `len_prog`, two-feature logistic | 0.811 | 0.704 | 0.700 | 76 |
| **fused `len_fused`** (v1, v2) | **0.796** | **0.734** | **0.706** | 80 |
| *oracle: measured relative length (needs the generated samples)* | *0.842* | *0.683 at threshold 0* | *0.797* | *79* |

<p align="center"><img src="docs/figures/fig3_cv_auc.png" width="820" alt="Robustness AUC per configuration"></p>

*Figure 3. Per-configuration AUC from the same cross-validation. Each configuration has only 7-15 labelled rows: gpt-oss-low
actually gets worse with fusion (0.90 to 0.80, n = 7), Skywork is unchanged, and Qwen, Olmo, DeepSeek, gpt-oss-medium and -high
improve. We read these bars as consistent with the pooled result, not as individually significant.*

The cross-validation above refits a logistic decision on the labels. The final rule v3 fits no parameter to them (its level
$\rho$ was chosen with them in view): scored on the same 80 rows it reaches AUC 0.804 (threshold-free, the same for v2),
accuracy 0.788 and balanced accuracy 0.749, against 0.763 and 0.716 for v2 (section 4.6).

### 4.3 Ablation: what does the white-box part add?

> **Corrected after review.** The first version of this section said that reading the hidden states "of the same samples" lifts
> the AUC from 0.60 to 0.82. That was wrong. The white-box scores of the official rows come from the offline pool traces (2-6
> per problem, truncated at the deployed cap), while the black-box estimate `len_beh` came from separately collected runs of
> the submission's sampler (61 rows), which store no hidden states and predate the final sampling settings (details under the
> second table). The comparison below gives both sides identical information.

**Identical information** (`experiments/review_analyses.py`; AUC on the official rows, 95% bootstrap interval of the gap,
resampling problem templates):

| stage | hidden-state readout | AUC | black-box estimate from the same input | AUC | 95% CI of the gap | rows |
|---|---|---:|---|---:|---:|---:|
| before reasoning | prompt probe on the prompt state | 0.768 | text-only regressor, same pool target and CV (TF-IDF n-grams or problem length, ridge) | 0.560 | 0.08 to 0.33 | 80 |
| | | | raw problem length | 0.653 | -0.07 to 0.32 | 80 |
| during reasoning | progress probe on the state at the cap | **0.817** | lengths and finish flags of the same truncated traces (censored log-normal estimate) | **0.613** | 0.08 to 0.29 | 76 |

* **During reasoning.** Both estimates use the same offline traces, truncated at the deployed cap. On the pool the two are
  close for gpt-oss low, where 60% of the traces finish inside the cap (Spearman 0.985 vs 0.976), and for Skywork (0.475 vs
  0.486); the probe is ahead for gpt-oss medium (0.736 vs 0.656) and high (0.702 vs 0.407); for Qwen, Olmo and DeepSeek no
  trace finishes inside the cap, so any estimate from lengths and finish flags is a constant. The 4 rows without a progress
  score are Olmo rows (Olmo has partial-trace states for 72 of its 108 problems).
* **Before reasoning.** The prompt probe beats a text-only regressor trained on the same target (pool Spearman 0.39-0.69 vs
  0.22-0.39), but with 80 rows it **cannot be separated from raw problem length** (the interval of the gap includes zero).
* On the same 76 rows the progress probe alone matches the fused score (0.817 vs 0.816; prompt probe 0.789), so on these rows
  the prompt probe adds nothing to the progress probe; it remains the fallback when sampling fails.
* Forced-answer agreement in the separately collected sampler runs reaches AUC 0.577 (61 rows).
* The comparison uses 2-6 offline traces per problem, not the 16-64 samples of the deployed pipeline: it isolates the readout,
  it does not measure the deployed estimate.

**The deployed variants** (camera-ready report, Table 2; each at its deployed threshold; recall = robust / non-robust rows
predicted correctly):

| variant | reads hidden states? | rows | AUC | accuracy | balanced acc. | recall | validation Main / Small |
|---|:---:|---:|---:|---:|---:|---|---:|
| constant "robust" | -- | 80 | -- | 0.738 | 0.500 | 59/59, 0/21 | 0.476 / 0.500 |
| black-box length estimate, different samples (v3b) | no | 61 | 0.603 | 0.705 | 0.578 | 38/45, 5/16 | 0.619 / 0.571 |
| prompt probe `z_len` at its capability threshold (v3p) | yes | 80 | 0.768 | 0.700 | 0.689 | 42/59, 14/21 | 0.667 / 0.571 |
| progress probe `len_prog` alone (not deployed) | yes | 76 | 0.817 | -- | -- | -- | -- |
| fused `len_fused`, pool-median threshold (v2) | yes | 80 | 0.804 | 0.763 | 0.716 | 48/59, 13/21 | 0.619 / 0.643 |
| **fused `len_fused`, capability threshold (v3, final)** | yes | 80 | **0.804** | **0.788** | **0.749** | **49/59, 14/21** | **0.619 / 0.643** |

The scores of the black-box row on the official rows come from separate runs of the submission's sampler on 61 rows
([`runs/pod/runs/behavior/`](runs/pod/runs/behavior)), collected before the final sampling settings were fixed: sampling ran until
the time limit, gpt-oss used K = 64 and its samples reached about 1.3k tokens (deployed: K = 40, cap 1536), Skywork's reached
about 3.4k tokens (deployed cap 4096), and Qwen's are cut back to its deployed cap of 3072. Its validation scores come from the
deployed bundle v3b. On those 61 rows the constant's accuracy is 0.738, so the black-box
variant is *below* the constant (it predicts every Qwen, gpt-oss medium and gpt-oss high row robust), and the final rule reaches
AUC 0.818 and balanced accuracy 0.786. Accuracies are rounded half up: 61/80 = 0.7625 and 63/80 = 0.7875 are exact ties, which
the scripts print as 0.762 and 0.787. On the validation board the three methods are one or two cases apart (22 / 22 / 21 of
35), which no 35-case board can resolve.

**Earlier cross-validated comparison (kept for the record).** A logistic fit on the 61 rows with behavior samples, repeated
grouped 5-fold CV. The two feature families come from different samples (see the note above), so this compares feature sets,
not readouts of the same traces:

| feature set | reads hidden states? | AUC | balanced acc. |
|---|:---:|---:|---:|
| `len_fused` (prompt probe + progress probe) | yes | **0.811** | **0.736** |
| `len_beh`: censored log-normal length estimate from the separately collected sampler runs | no | 0.623 | 0.613 |
| `len_fused` + `len_beh` | yes | 0.812 | 0.744 |
| the above plus the black-box answer-agreement logit | yes | 0.764 | -- |

Adding the solve-rate probe `z_solve` to `z_len` also *reduced* cross-validated AUC.

### 4.4 Codabench validation (Main 21 cases, Small 14 cases)

| bundle | what it is | Main | Small |
|---|---|---:|---:|
| `baseline-always-true` | official constant baseline | 0.476 (10/21) | 0.500 (7/14) |
| `v1p` | prompt-state probe only, no sampling, threshold fitted on the official rows | 0.667 (14/21) | not run |
| `v1` | full white-box, threshold fitted on the official rows | 0.571 (12/21) | not run |
| `v2` | `v1` with the threshold at the pool median | 0.619 (13/21) | 0.643 (9/14) |
| **`v3`** | **final**: capability-aware threshold (section 4.6) | **0.619 (13/21)** | **0.643 (9/14)** |
| `v3b` | black-box ablation: the same sampler, no hidden states | 0.619 (13/21) | 0.571 (8/14) |
| `v3p` | probe-only ablation, capability threshold | 0.667 (14/21) | 0.571 (8/14) |

With 21 (14) cases a score has a standard error of about 0.11 (0.13), so every gap in this table is one or two cases and the
board cannot rank the methods: the final v3 is 1.1-1.3 standard errors above a constant, suggestive and not significant, and
the 35 cases cannot separate it from its black-box and probe-only ablations (22 / 21 / 22 correct). For scale: in the public
leaderboard snapshot of 26 Oct, steady participants (7-15 runs each) averaged 0.66-0.68 on Main, and the single best score
(0.86, 18/21) belonged to a participant whose 20 runs averaged 0.34 -- a maximum of noise. The pipeline ran flawlessly on the
evaluation worker: 0 sampling failures, **88-104 s per case** (2,122 s for all 21 Main cases), which leaves about 55 s of margin
under the 160 s per call that the final evaluation enforces. Per-submission details, IDs and the reasoning behind the final
nomination: [docs/SUBMISSION_LEDGER.md](docs/SUBMISSION_LEDGER.md).

### 4.5 Why v1 scored 0.571: a label-free diagnosis

The per-case stderr lines of the v1 run (features and timing only) show that v1 predicted "robust" for only **3 of 21** cases on
a validation set that is half robust:

<p align="center"><img src="docs/figures/fig4_threshold_shift.png" width="560" alt="Official rows skew easy, v1 threshold sits left of the pool median"></p>

* The **features were fine**: `len_fused` is centered on each model's pool median, and its median over the 21 validation cases is
  +0.004 -- exactly where a balanced set should sit.
* The **threshold was not**: v1 fitted the logistic intercept on the official rows, which are 74% robust and sit at median
  `len_fused` = -0.20, so it only called a case robust below -0.157. That is left of 18 of the 21 validation cases.
  The organizers' own dataset card warns that "calibrating a decision threshold on this prevalence may not transfer".
* **v2** keeps the slope and removes the intercept (`len_fused <= 0`). The change uses no validation label; it follows from the
  stated prevalence mismatch (`experiments/make_v2_artifacts.py`). On the same 21 feature vectors it predicts robust for 10.

Notably, the probe-only bundle (v1p, threshold -0.079, close to the median) was already closer to balanced and scored higher.
v2 then scored 0.619 on Main and 0.643 on Small (4.4).

### 4.6 The final rule: a capability-aware threshold (v3)

v2 put each model's threshold at its pool median. But a validation or test case exists only if the model solves the problem
*consistently* (the organizers exclude the rest, so that labels cannot be read off the base accuracy), and the pool median also
counts the problems the model fails. That misplaces the boundary for a model that answers hard problems quickly and wrongly --
gpt-oss-120b at low effort:

<p align="center"><img src="report/paper/figures/fig_main.png" width="820" alt="Fused scores of the official rows with the two thresholds, and the share of reliably solved problems by length quintile"></p>

*Figure 5 (Figure 2 of the report). (a) Fused score of the official rows (not used for fitting) with the pool-median threshold
(grey) and the capability-aware threshold (black). (b) Share of pool problems that a model reliably solves (every finished
trace correct), by quintile of its own mean reasoning length. For gpt-oss at medium and high effort a short trace means a
reliably solved problem; at low effort the share is flat at about 0.30 across the first four quintiles and lower in the
longest (Spearman between solve rate and $-$length over the whole pool: $-0.20$, against $+0.53$ to $+0.97$ elsewhere when a cut
trace counts as unsolved, $+0.07$ to $+0.74$ from finished traces only).*

Restricted to the problems a model reliably solves -- where cases come from -- the score still tracks difficulty: in
every configuration `len_fused` correlates positively with the *other* models' failure rate on the same problem (Spearman
$+0.20$ to $+0.68$; gpt-oss low $+0.22$; DeepSeek's $+0.20$ rests on 45 problems and is not significant). The rule therefore sets $\theta_c$ at the 0.7-quantile of `len_fused` over those problems:

| configuration | Qwen | Skywork | Olmo | DeepSeek | gpt-oss low | gpt-oss medium | gpt-oss high |
|---|---:|---:|---:|---:|---:|---:|---:|
| $\theta_c$ (v2: 0 everywhere) | -0.04 | -0.05 | -0.03 | -0.04 | **+0.17** | -0.01 | **+0.16** |

Scored on the 80 official rows, the move from the pool median to $\theta_c$ raises accuracy from 0.763 to 0.788 and balanced
accuracy from 0.716 to 0.749. That is two cases (63 instead of 61 of 80), and the gain does not survive a retrain without AIME
2024-2026, which moves the thresholds (balanced accuracy 0.662, against 0.692 for the pool-median rule; `runs/noaime/`). So
**the argument for v3 is the mechanism, not the gain**. $\rho = 0.7$ sits slightly below the robust rate among
the labelled training cases (0.74), as a hedge toward balanced test populations; it is also the accuracy argmax on the
80 rows (balanced accuracy peaks at $\rho = 0.6$), so it is informed by the labels. Sweeping $\rho$ from 0.5 to 0.8 moves the
balanced accuracy between 0.646 and 0.762 (table in [METHOD.md](docs/METHOD.md#the-v3-rule-capability-aware-threshold)). No
probe, weight or threshold is fitted to the official labels. The choice of v3 over v1p and over the probe-only v3p was
re-checked on the training rows, not on the validation board ([ledger](docs/SUBMISSION_LEDGER.md#why-v3-and-not-v1p-v2-or-v3p)).

### 4.7 What the probes read (added after review)

Two controls show that, on the labelled rows, the signal is mostly problem difficulty shared across models
(`experiments/review_analyses.py`, `experiments/cross_model_probe.py`):

| score of a (configuration, problem) row | AUC on the labelled rows |
|---|---:|
| the configuration's own fused score | 0.798 (79 rows) |
| mean fused score of the *other* configurations on the same problem | 0.819 |
| own minus others (the model-specific residual) | 0.495 |
| the configuration's own prompt probe | 0.768 (80 rows) |
| prompt probes trained on the *other* models' hidden states, same target (their averaged score) | 0.759 |

On the pool, probes on the other models' states predict a configuration's reasoning length as well as its own states do (mean
Spearman 0.54 vs 0.52), and Qwen3.5-4B's states give the best probe for six of the seven targets (five besides its own). With one mixed-label
problem among 33, these labels cannot test model-specific prediction; and on a set balanced per problem, such as the
validation board, shared difficulty cannot separate cases of the same problem, which is consistent with the lower validation
scores. Model-specific information enters the pipeline mainly through the per-model centering, the capability-aware threshold
and the progress probe, which reads the model's own partial reasoning. All of this is correlational: the hidden states are
read, never changed, so a causal claim would need an intervention.

**Reliability is not robustness.** The proxy measures how reliably, and with how little reasoning, a model solves the
*original* problem. It should capture the generic fragility of low-margin solutions. It cannot capture solutions that are
reliable on the original but sensitive to its surface, expert edits that make a problem harder, or the expert no-solution
family, and we made no attempt to model the perturbations themselves. Of the 20 non-robust rows with full traces, 11 are
*shorter* than the model's median, and 8 of these are solved in every trace with clearly short traces.

## 5. What did not work

| idea | outcome |
|---|---|
| Solve-rate probe (`z_solve`) as a second feature | with 4-6 samples the rate saturates; adding it lowered cross-validated AUC |
| Black-box budgeted self-consistency (finish rate, answer agreement, forced answers) | at 1.5-4k tokens most traces do not finish; Qwen finished 0 of 32 samples on 5 of 5 validation cases; agreement features hurt CV (0.764 vs 0.812) |
| Censored log-normal length estimate from the sampled lengths (`len_beh`) | AUC 0.62, no gain over the hidden-state features |
| Leave-one-group-out CV | strongly pessimistic for weak features (synthetic null features scored AUC 0.02-0.28 at this n); repeated grouped 5-fold is used for all comparisons |
| Probe hyper-parameter sweeps (PCA 16-64, ridge alpha, layer pairs) | at most +0.03 Spearman; kept one simple configuration |
| A decision threshold fitted on the official rows | did not transfer to a balanced population (section 4.5) |
| Consensus-difficulty probe: a third fusion input trained on the other models' z-scored lengths (`experiments/consensus_probe.py`) | pool correlation rose for DeepSeek (0.47 to 0.51) and nowhere else; training AUC 0.803 to 0.820, which comes from two non-robust Olmo rows; accuracy unchanged. Rejected by the rule fixed beforehand (log T5) |
| Re-fitting the progress-probe recipe (concatenated layers, PCA 32/64, ridge 10/100) | the best variant per configuration gains 0.01-0.05 Spearman, but it is the maximum over 9-12 variants (selection bias); not adopted (log T8) |
| A longer token cap with fewer samples for gpt-oss and Skywork (a GPU re-run) | black-box length estimates improve (gpt-oss medium: Spearman 0.66 to 0.90 at 3-4k tokens), but the expected gain is 0.1-0.3 of the 30-50 test cases per track, for $30-40 and deadline risk; not done (log T7, T9) |
| Choosing between v1p, v2, v3 and the ablations by validation score | one 21-case score has a standard error of 0.11 and every gap is one or two cases; the choice used the training rows (log S1, S2) |

## 6. Engineering lessons

Details, numbers and fixes are in **[docs/ENGINEERING_NOTES.md](docs/ENGINEERING_NOTES.md)**; the ones that cost the most time:

* **`AutoTokenizer` silently strips every space for DeepSeek-R1-0528-Qwen3-8B** in transformers 5.13 and 5.19 -- prompts look
  plausible but are garbled. The solution round-trip-checks the tokenizer and picks one that survives (`aimo_robust.modeling`).
* **gpt-oss-120b loads natively (MXFP4) only with `kernels` in [0.15.2, 0.16)**; any other version silently dequantizes to bf16
  and runs out of memory. In vLLM it needs tensor-parallel 2 and the `TRITON_ATTN` backend on this GPU.
* **Throughput is the real constraint**: plain `generate` gives 0.5-2.7k tokens/s at batch 32-64; Qwen3.5-4B's torch fallback for
  linear attention scales with batch size and Olmo-3's 32 KV heads make it attention-bound. The token caps and sample counts
  per model were fixed from measured ms/step.
* **Truncation**: 61% of Qwen and 69% of DeepSeek samples hit even a 32k-token cap, so "length" is a lower bound for them.
* **Infrastructure**: a tiny multi-GPU job scheduler, chunked SSH uploads through an MTU black hole, and budget triage when
  the prepaid credit ran low -- all in `cloud/`.

## 7. Repository map

```
.
├── README.md · README.ko.md · LICENSE · requirements.txt · requirements-runtime.txt
├── src/                                  the submission
│   ├── solution.py                       Codabench entry point, never raises
│   └── aimo_robust/
│       ├── predict.py                    per-case pipeline: probes -> budgeted sampling -> fusion -> decision
│       ├── sampler.py                    K parallel samples, deadline, OOM halving, forward hook, black-box features
│       ├── prompting.py                  organizers' solve prompt, chat templates, forced-answer suffix, answer parsing
│       └── modeling.py                   offline loading, round-trip-checked tokenizer
├── experiments/                          CPU-side pipeline (no GPU needed)
│   ├── download_data.py · build_pool.py  fetch public datasets, build the 322-problem pool
│   ├── analyze_gen.py · sweep_probe.py   oracle / truncation checks, probe sweeps
│   ├── train_probe.py                    prompt-state probes            -> z_len (and z_solve)
│   ├── train_progress.py                 progress probes                -> len_prog
│   ├── fuse.py                           per-model fusion + decision    -> len_fused, v1 artifacts
│   ├── make_v2_artifacts.py              v2 rule: threshold at the pool median
│   ├── capability_threshold.py           v3 rule (final): label-free capability-aware thresholds -> runs/v3/art
│   ├── make_ablation.py                  black-box (v3b) and probe-only (v3p) ablation artifacts
│   ├── review_analyses.py                post-review analyses (recall, controls, baselines, identical traces) -> runs/review
│   ├── cross_model_probe.py              post-review control: prompt probe on another model's hidden states
│   ├── consensus_probe.py                the cross-model difficulty probe that was tried and rejected
│   ├── fit_wb.py · fit_combiner.py       alternative decision fits (white-box only / behavioral comparison)
│   ├── build_submission.py               build the Main and Small bundles (+ SHA-256 manifest)
│   ├── check_bundle.py · mock_predict_test.py   bundle checks: import / decision path with a fake model (no weights)
│   ├── lb.py · parse_eval_log.py         leaderboard snapshot, evaluation-log diagnostics
│   └── make_figures.py · cvutil.py       README figures, grouped cross-validation
├── cloud/                                GPU side (RunPod): generation, hidden states, benchmarks, scheduler
│   ├── gen_solve.py                      vLLM sampling of the pool        extract_hidden.py    prompt hidden states
│   ├── extract_progress.py               partial-trace states             collect_behavior.py  sampler on train cases
│   ├── bench_hf.py · model_specs.py · check_tokenizers.py                 throughput, specs, tokenizer round trip
│   ├── scheduler.py · after_job.sh · watch.sh · collect_final.sh · pod.sh job queue and pod helpers
│   └── setup_pod.sh · download_models.sh · bootstrap_pod.sh · run_all.sh · jobs_*.jsonl
├── data/                                 README (sources, licenses) + pool_manifest.csv -- no problem text
├── runs/                                 results: probe artifacts (v1, v1p, v2, v3 + the v3b / v3p ablations), report CSVs, vLLM samples,
│                                         benchmarks, post-review numbers (review/), the retrain without AIME 2024-2026 (noaime/)
├── submissions/                          the exact bundles that were built, v1 ... v3 (+ MANIFEST.md with SHA-256)
├── report/                               the technical report: submitted PDF, LaTeX source, figures, number scripts;
│                                         camera_ready/ holds the final version (PDF, source, figures)
└── docs/
    ├── METHOD.md                         full specification, including the v3 rule
    ├── ENGINEERING_NOTES.md              measurements, failure modes, infrastructure
    ├── SUBMISSION_LEDGER.md              plan, rules, per-submission ledger, validation summary, final nomination
    ├── EXPERIMENT_LOG.md                 dated lab notebook (E, I, P, B, M, V, A, C, T, S, R entries)
    ├── REPORT_NOTES.md                   early report outline (the final report is in report/)
    ├── cloud_gpu_manual.ko.md            RunPod walkthrough (Korean)
    └── figures/
```

## 8. Reproduce

Everything except data generation runs on a CPU.

```bash
git clone https://github.com/joon56/AIMO_-interpretability_challenge.git
cd AIMO_-interpretability_challenge
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**A. Look at the results (seconds).**

```bash
python experiments/make_figures.py                          # regenerates docs/figures/*.png from runs/v1/report (needs matplotlib)
python experiments/make_v2_artifacts.py --art runs/v1/art_fused --out /tmp/v2_art   # identical to runs/v2/art
```

**B. Rebuild the data (a minute, no problem text is stored in this repo).**

```bash
python experiments/download_data.py --build                  # official train rows + 16 MathArena sets -> data/pool/problems*.jsonl
python experiments/analyze_gen.py --gen runs/pod/runs/gen    # oracle AUC, truncation and solve-rate statistics of the released samples
```

The rebuilt pool and all 17 source files are byte-identical to the ones the experiments used.

**C. Retrain the probes (needs the hidden states, 1.2 GB, published as a [release](https://github.com/joon56/AIMO_-interpretability_challenge/releases/tag/hidden-states-v1)).**

```bash
for f in hidden.tar progress.tar SHA256SUMS.txt; do curl -LO https://github.com/joon56/AIMO_-interpretability_challenge/releases/download/hidden-states-v1/$f; done
sha256sum -c SHA256SUMS.txt --ignore-missing                 # progress_alt.tar (gpt-oss at an alternative cap) is optional
tar -xf hidden.tar && tar -xf progress.tar                   # -> runs/pod/runs/hidden, runs/pod/runs/progress (git-ignored)

O=/tmp/aimo_rebuild                                          # the rebuilt report CSVs contain problem text: keep them out of git
python experiments/train_probe.py    --gen runs/pod/runs/gen --hidden runs/pod/runs/hidden --art $O/art_probe --report $O/report
python experiments/train_progress.py --gen runs/pod/runs/gen --progress runs/pod/runs/progress --art $O/art_probe --out $O/art_prog --report $O/report
python experiments/fuse.py           --report $O/report --art $O/art_prog --out $O/art_fused      # prints the CV table; identical to runs/v1/art_fused
python experiments/make_v2_artifacts.py --art $O/art_fused --out $O/v2_art                        # identical to runs/v2/art
python experiments/capability_threshold.py --report $O/report --art $O/v2_art --rho 0.7 --out $O/v3_art   # identical to runs/v3/art
```

**D. Build and check a submission bundle.**

```bash
python experiments/build_submission.py --art runs/v2/art --name v2-rebuild --note "threshold at the pool median"   # -> submissions/v2-rebuild-{main,small}.zip
mkdir /tmp/v2s && cd /tmp/v2s && unzip /path/to/submissions/v2-small.zip
PYTHONPATH=. python /path/to/experiments/check_bundle.py v2-small                   # needs requirements-runtime.txt
```

To run a case you need the checkpoint in the local Hugging Face cache and a GPU (the loader is offline-only, as in the
competition): `python -c "from solution import are_robust; print(are_robust('Qwen/Qwen3.5-4B', ['<problem text>'], 'default'))"`.
For the official ingestion/scoring programs use the organizers' [`getting-started`](https://github.com/aimo-interp/getting-started) repository.

**D2. Rebuild the final (v3) artifacts and the report numbers (CPU, seconds; needs the pool from step B).**

```bash
python experiments/capability_threshold.py --art runs/v2/art --rho 0.7 --out /tmp/v3_art   # identical to runs/v3/art (prints the rho sweep on the official rows)
python experiments/make_ablation.py --art /tmp/v3_art --mode blackbox  --out /tmp/v3b_art  # identical to runs/v3b/art
python experiments/make_ablation.py --art /tmp/v3_art --mode probeonly --out /tmp/v3p_art  # identical to runs/v3p/art
python experiments/mock_predict_test.py submissions/v3-main.zip submissions/v3-small.zip   # decision path of the nominated bundles, no weights needed (torch from requirements-runtime.txt)
python report/report_numbers.py                                                           # every number of the report -> report/numbers.json
```

Checked on 14 Nov 2026 with the files in this repository: the three artifact sets are reproduced array for array (266, 196
and 175 identical arrays), `report_numbers.py` reproduces all 145 values of `numbers.json`, and the SHA-256 of every bundle
matches `submissions/MANIFEST.md`.

**D3. Post-review analyses and the retrain without AIME 2024-2026 (CPU, a few minutes; needs steps B and C).**

```bash
python experiments/download_data.py --all                                       # adds the organizers' sample release (section K of the analyses)
python experiments/review_analyses.py   --out /tmp/review_numbers.json          # identical to runs/review/review_numbers.json
python experiments/cross_model_probe.py --out /tmp/cross_model_probe.json       # identical to runs/review/cross_model_probe.json
# retrain without AIME 2024-2026: step C with one more option on the first two commands (results in runs/noaime/)
#   --exclude-sources aime_2024_I,aime_2024_II,aime_2025,aime_2026
```

Checked on 18 Dec 2026 from a fresh clone plus the release files: step C reproduces `runs/v1/art_fused`, `runs/v2/art` and
`runs/v3/art` array for array (245, 245 and 266 identical arrays), the two analysis scripts reproduce every value of the two
JSON files in `runs/review/`, and the retrain reproduces `runs/noaime/art_v3` (266 identical arrays).

**E. Regenerate the GPU data (about $80 on RunPod, 4 x RTX PRO 6000 pods).** See
[docs/ENGINEERING_NOTES.md](docs/ENGINEERING_NOTES.md#5-gpu-data-generation-compute-cost-and-scheduling); in short, on a pod with the
repository at `/workspace/claude`:

```bash
bash cloud/setup_pod.sh                 # two venvs: runtime mirror (torch 2.12.1, transformers 5.13.0) + vLLM 0.32.0
bash cloud/run_all.sh                   # model download, vLLM sampling, prompt hidden states, throughput benchmarks
# progress states, behavior samples, and the Olmo/DeepSeek subsets: the exact jobs are in cloud/jobs_*.jsonl
# (bootstrap_pod.sh <jobs file> starts cloud/scheduler.py on them)
```

## 9. Limitations and next steps

* **Tiny labelled set, used as a development set.** 80 rows, 33 problems, 27 template groups. The final decision has one free
  parameter, $\rho = 0.7$, which is the accuracy argmax on these rows; other design choices were also made with their scores
  in view, so the numbers on these rows are optimistic. The CV estimates carry wide error bars (per-configuration n of 7-15)
  and validation has a standard error of about 0.11 (Main) / 0.13 (Small).
* **Mostly shared difficulty.** On the labelled rows the probes read problem difficulty shared across models (section 4.7).
  The validation board is balanced per problem, the setting in which such a signal helps least.
* **Reliability is not robustness.** The proxy cannot see surface-sensitive but reliable solutions or expert edits, and the
  perturbations themselves are not modeled (section 4.7).
* **Validation cannot confirm the white-box component.** The evidence for it is the identical-information comparison on the
  official rows (section 4.3: 0.817 vs 0.613 on identical traces, interval 0.08 to 0.29, from 2-6 offline traces per problem);
  on the 35 validation cases the black-box and probe-only ablations are within one case of the final method. The composition
  of the final test set is not public, so we cannot say which part of the signal carried the test scores.
* **Pool.** The pool includes AIME 2024-2026 against the organizers' advice; if validation or test problems overlap with the
  pool, their scores may be optimistic.
* **Distribution shift.** The probes are trained on 322 recent competition problems with 2-6 samples each; test problems are new
  and may be harder or differently phrased. Truncation (61% of Qwen's and 69% of DeepSeek's samples at 32k; every sample of a
  problem is cut on 49% and 62% of their pool problems) biases the length targets downward.
* **Uneven data.** DeepSeek has 144 problems with n = 2, Olmo 108 problems (progress states for 72); their probes are the weakest.
* **Budget-limited sampling.** At about 100 s per case only 1.5-4k tokens can be decoded, so the progress probe -- not the traces --
  carries the signal for four of five models.
* **Not modeled:** the `expert_no_solution` family, which the test set may contain.
* **Ideas not tried:** a 64k-token resample of truncated problems; snapshots of the hidden state at several token positions
  instead of the last step; per-model threshold shrinkage toward the pool median; ensembling layers; causal interventions
  (ablating the length direction) for stronger white-box evidence; larger self-built perturbation sets with resampled labels;
  a longer token cap with fewer samples for gpt-oss and Skywork (estimated at 0.1-0.3 test cases of gain, so not worth the GPU
  budget, log T9).

## 10. Data, licenses, compliance and AI disclosure

* **No problem text is redistributed.** MathArena problem sets are CC BY-NC-SA 4.0 and the official training rows carry the
  license `other`; both are downloaded on demand (`experiments/download_data.py`, see [data/README.md](data/README.md)). Released
  result files refer to problems by `pid` (a hash). The code, documentation, figures and probe artifacts here are MIT licensed.
  Model weights are not included and keep their licenses.
* **No label probing.** This workflow never used submissions to infer validation labels: each tracked submission has a stated
  hypothesis in [the ledger](docs/SUBMISSION_LEDGER.md); validation problems were never printed or stored (the solution logs only
  model, features and timing); the submission uses no network and only the documented resources in `submissions/`.
* **Validation was not used to select methods.** Selection used grouped CV on the official rows and the label-free pool, which
  makes the official rows a development set, not a held-out set. The v2
  threshold change followed from a label-free diagnosis (section 4.5), and this repository says so. v3 was chosen by mechanism
  and scored on the training rows (section 4.6); its choice over v1p and over the probe-only ablation was re-checked on those
  rows ([ledger](docs/SUBMISSION_LEDGER.md#why-v3-and-not-v1p-v2-or-v3p)). The validation scores of all variants are listed in
  section 4.4, whatever they were.
* **AI-assistance disclosure.** This project was carried out by the repository owner together with an AI coding agent, **Claude Code
  (Anthropic): Claude Opus 5.5 for the research, implementation, experiments and GPU orchestration, Claude Sonnet 5.5 for the
  packaging and documentation of this repository.** The agent wrote essentially all code, ran the analyses and drafted these
  documents autonomously; the owner supplied the competition materials, rented the GPU pods, uploaded the bundles to Codabench and
  made the account-level decisions. The post-review analyses, the camera-ready revision of the report and the December update
  of this repository were done the same way, with Claude Opus 5.5, Claude Sonnet 5.5 and Claude Fable 5.2. All numbers in this
  repository were produced by the scripts in it.

## 11. Timeline

All times KST. The pipeline from a blank folder to a scored submission took about 15 hours, of which about 7 were GPU generation.

| when | what |
|---|---|
| 26 Oct 18:00 | kickoff: read rules and announcements, survey 12 public solution repositories, analyze the official data |
| 26 Oct 18:34 | timing run on the organizers' test queue: cold start 5-9 s, HF decode 0.7-1.8k tokens/s |
| 26 Oct 19:40-21:30 | two 4-GPU RunPod pods up; vLLM sampling of the pool starts for all seven configurations |
| 26 Oct 20:00 | win plan and pre-registered decision rules D1-D6 |
| 26 Oct 22:27 | runtime test of the probe + sampler path on the evaluation worker |
| 26 Oct 23:00 | the progress-probe idea: use free hidden states of unfinished traces |
| 27 Oct 00:30 | budget triage with $19 left; a short-lived third pod finishes the last Olmo shard overnight |
| 27 Oct ~03:00 | balance reaches zero, pods stop; all data was already pulled |
| 27 Oct 04:27 | v1 and v1p bundles built (CV AUC 0.796 / 0.752) |
| 27 Oct 07:57-08:49 | Codabench: v1 scores 0.571, v1p 0.667; label-free diagnosis; 08:56 v2 built |
| 28 Oct 01:22 | v3 (capability-aware threshold) and the black-box / probe-only ablations built; mock decision-path tests pass; a full CPU re-run from the raw data reproduces the artifacts bit for bit |
| 28 Oct - 29 Oct | Codabench: v2-main 0.619; v3-main 0.619, v3-small 0.643, v2-small 0.643; black-box ablation v3b 0.619 / 0.571 |
| 30 Oct | final nomination decided (v3-main + v3-small; v3 vs v1p re-checked on the training rows); the organizers fix the limit at 160 s per call |
| 1-2 Nov | probe-only ablation v3p run on Codabench (0.667 / 0.571); the submission phase ends on 2 Nov |
| 4 Nov | technical report submitted on OpenReview |
| 13-14 Nov | this repository published (13 Nov) and brought to the final state: v3 bundles and artifacts, report, scripts, results (14 Nov) |
| 23 Nov | author response to the reviews, with the new analyses (`experiments/review_analyses.py`, `cross_model_probe.py`, the retrain without AIME 2024-2026) |
| 12 Dec | talk in the challenge session |
| 16 Dec | final results published: Main 79.6% (1st place), Small 85.5%, White-Box Award |
| 18-21 Dec | camera-ready report, release of the hidden-state dumps, corrections in this repository |

## 12. Citation, acknowledgements, license

If you use this work, please cite the report and, as the organizers ask, the challenge paper (and their findings paper when you refer to the final results), and link this repository:

```bibtex
@misc{yoo2026howlong,
  author       = {Minjoon Yoo},
  title        = {How Long Will It Think? Hidden-State Length Probes Predict the Robustness of Reasoning Models},
  howpublished = {Technical report, AIMO Interpretability Challenge, NeurIPS 2026},
  year         = {2026},
  url          = {https://github.com/joon56/AIMO_-interpretability_challenge}
}

@misc{stefanik2026aimointerp,
  title         = {{AIMO} Interpretability Challenge},
  author        = {Michal {\v{S}}tef{\'a}nik and Philipp Mondorf and Andreas Waldis and Michal Spiegel and Robert Belanec and
            Chuan Yang and Maria Matveev and Jan Mazak and Qianying Liu and Markus Schepers and Josef Kucha{\v{r}} and
            Marek Kadl{\v{c}}{\'\i}k and Adam Vawda-Oomerjee and Chaoran Liu and Simon Frieder and Barbara Plank and
            Fazl Barez and Pontus Stenetorp},
  year          = {2026},
  eprint        = {2607.13899},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2607.13899}
}

@misc{stefanik2027aimointerpfindings,
  title  = {How Model Internals Predict the Reliability of Frontier Mathematical Reasoning: Findings from the 2026 {AIMO} Interpretability Challenge},
  author = {Michal {\v{S}}tef{\'a}nik and Philipp Mondorf and Andreas Waldis and Michal Spiegel and Robert Belanec and
            Chuan Yang and Maria Matveev and Jan Mazak and Qianying Liu and Markus Schepers and Josef Kucha{\v{r}} and
            Marek Kadl{\v{c}}{\'\i}k and Adam Vawda-Oomerjee and Chaoran Liu and Simon Frieder and Barbara Plank and
            Fazl Barez and Pontus Stenetorp},
  year   = {2027}
}
```

**Acknowledgements.** The AIMO Interpretability Challenge organizers for the task, data and evaluation infrastructure, and the
three reviewers of the report, whose checks of the released files led to the corrections above;
[MathArena](https://matharena.ai/) for the curated competition problems; the authors of Qwen3.5, Skywork-OR1, Olmo 3,
DeepSeek-R1 and gpt-oss; the vLLM, Hugging Face `transformers` and scikit-learn projects; RunPod for the GPU pods.

**License.** [MIT](LICENSE) for the code, documentation, figures and probe artifacts in this repository. Datasets and model weights
keep their own licenses ([data/README.md](data/README.md)).
