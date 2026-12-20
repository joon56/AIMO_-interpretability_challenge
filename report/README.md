# Technical report

**[`camera_ready/main.pdf`](camera_ready/main.pdf)** is the final (camera-ready) version of the report, revised after review in
December 2026: de-anonymized, with the corrections and the additional analyses listed in its Appendix B. Read this one.

**`AIMO_report.pdf`** is the technical report exactly as it was submitted to the challenge on OpenReview on 4 Nov 2026:
*How Long Will It Think? Hidden-State Length Probes Predict the Robustness of Reasoning Models.* It is the double-blind
version (anonymous author line), 7 pages: a 5-page main text, then limitations, the AI Use Statement, references and an
appendix. SHA-256 (first 16 hex): `801b3dd54e8ca31f`. It is kept unchanged as a record and contains statements that the review
showed to be wrong (see "What changed after review" below).

| path | what |
|---|---|
| `AIMO_report.pdf` | the submitted PDF |
| `paper/main.tex`, `paper/refs.bib` | LaTeX source |
| `paper/neurips_2026.sty` | the official NeurIPS 2026 style file (`dblblindworkshop` option), kept under its own terms |
| `paper/figures/fig_pipeline.pdf`, `fig_main.pdf` (+ `.png` previews) | the two figures of the report |
| `make_figures.py` | regenerates both figures from `runs/` |
| `report_numbers.py` | recomputes every number quoted in the report and writes `numbers.json` |
| `numbers.json` | the numbers of Table 1 and Table 2 (per-configuration probe quality, thresholds, ablation, bootstrap intervals) |
| `camera_ready/main.pdf`, `main.tex`, `refs.bib`, `neurips_2026.sty` | the camera-ready report and its LaTeX source |
| `camera_ready/figures/`, `camera_ready/make_figures.py` | its two figures and the script that draws them |

The first seven rows belong to the submitted version. The numbers that are new in the camera-ready version come from
`experiments/review_analyses.py` and `experiments/cross_model_probe.py` (outputs in [`../runs/review/`](../runs/review/)) and from
the retrain in [`../runs/noaime/`](../runs/noaime/).

## Rebuild

```bash
python experiments/download_data.py --build                  # the problem pool (no problem text is stored in git)
python report/report_numbers.py                              # recomputes report/numbers.json from runs/ (no fitting on official labels)
python report/make_figures.py --out report/paper/figures     # fig_main and fig_pipeline (PDF + PNG preview)
cd report/paper && tectonic main.tex                         # or pdflatex + bibtex; the PDF is main.pdf

# camera-ready version
python report/camera_ready/make_figures.py                   # writes report/camera_ready/figures
cd report/camera_ready && tectonic main.tex
```

Checked on 14 Nov 2026 with the files in this repository: `report_numbers.py` reproduces all 145 values of `numbers.json`,
and `make_figures.py` reproduces the two PNG figures byte for byte (the PDFs differ only in their creation date).

## What the camera-ready report claims, in one paragraph

The official labels largely track how reliably a model solves a problem, and the model's reasoning length relative to its own
typical length predicts the labels better than the solve rate from the same traces (AUC 0.84 vs 0.63 on the official training
rows, from traces of up to 32k tokens). The submission predicts that length from hidden states: a prompt probe plus a progress probe on the state of a
budgeted rollout, both trained on a label-free pool of 322 problems, and a capability-aware threshold placed among the
problems a model reliably solves. On the 80 official labelled rows, a development set, it reaches AUC 0.80 and balanced accuracy
0.75; on the validation board it scores 0.619 (Main, 13/21) and 0.643 (Small, 9/14); on the final test set the organizers report
a balanced accuracy of 79.6% (Main, first place) and 85.5% (Small, tied for the second-highest score), and the method received a White-Box
Award. On identical truncated traces, the hidden state at the token cap predicts the labels better than the lengths and finish
flags of those traces (AUC 0.817 vs 0.613, 95% interval of the gap 0.08 to 0.29). On the labelled rows the probes mostly read problem difficulty that
is shared across models, and the proxy measures how reliably the original problem is solved, not robustness itself. The README of
this repository has the full write-up, including the early versions that the report only summarizes.

## What changed after review

| submitted version | camera-ready version |
|---|---|
| the hidden-state readout beats the black-box length estimate "from the same samples" (AUC 0.82 vs 0.60) | the two sides used different samples; on identical traces the comparison is 0.817 vs 0.613 (76 rows), and a text-only baseline for the prompt probe is added |
| the 80 official rows are "held out" | they are a development set: nothing is fitted to them, but design choices were made with their scores in view |
| the signal is model-specific; models "carry an internal estimate" of the computation a problem needs | on the labelled rows the probes read difficulty shared across models (other configurations' scores and other models' hidden states predict as well); no causal claim |
| pool = AIME 2023-25 and other contests | AIME 2023-2026; the organizers advised against AIME 2024-2026, and a retrain without them is reported |
| 36 labelled problems; gain of the capability threshold "2-3 cases" | 33 problems; two cases |
| gpt-oss low: length "weakly anti-correlated" with solve rate | the usual link between short reasoning and a high solve rate flips (the sign was described the wrong way round) |

An independent fact-check of the camera-ready draft (18 Dec 2026) corrected a few further numbers and wordings; they are listed
in the top-level README ("Corrections after review") and in `docs/EXPERIMENT_LOG.md` (entry R11).

The method, the bundles, the artifacts and all validation scores are unchanged.
