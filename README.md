# Path Explorer: seeing where 2D pictures of LLM reasoning paths can be trusted

Course project (Graphics, IISc) by **Abhinav Yadav** and **Garima Papnai**.

When a language model answers a question, its internal state after every generated token is a vector of
**5,120 numbers**, so one answer is a *path* through a 5,120-dimensional space. We studied **100 answers of
Qwen3-14B** (MMLU-Pro math and physics; **438,161 states per layer**, layers 10, 20, 30, 40) and asked:

1. What patterns (groups, outliers, structure) do the paths show?
2. Which 2D method (PCA, UMAP, t-SNE) keeps the real structure best, and how does each one fail?
3. Where in a picture, and along a path, can a viewer trust what they see?
4. Can an interactive tool let people explore 438,161 states without drowning in clutter?

Based on: Munz-Körner & Weiskopf, *Exploring visual quality of multidimensional time series projections*,
Visual Informatics 8(2):27-42, 2024 ([code](https://github.com/MunzT/visualQuality)). Their measures were built for about
1,000 points; we re-did the idea with **exact neighbour search on all states** and replaced what did not scale.

## Quick start: the interactive app (no raw data needed)

```bash
cd app
python3 -m http.server 8765
# open http://localhost:8765/index.html in Chrome
```

Vanilla JavaScript + raw WebGL, no libraries, works offline. `app/data/` (about 50 MB) holds the exported results.
Features: three linked pictures (PCA, UMAP, t-SNE) of all 438,161 states per layer; nine colourings (path type,
position, region, token kind, repeated stretch, original vector length, *true neighbours kept close*,
*strangers placed close*, both); fade unreliable dots; box select; click a dot to select its path (lines only for
selected paths); pin a token; reading panel with token text, question and answers; filters by group; overview of the
100 paths (with isolation and outlier flag); per-path timeline of picture quality. Every feature is explained in
`report/Slide_Script.md` and `docs/WALKTHROUGH.md`.

## Main results (all layers, all 438,161 states, exact full-5,120-number neighbours as ground truth)

| Measure (lower is better except qs2 where 0 = good) | PCA (2 dir.) | UMAP | t-SNE |
|---|---|---|---|
| *True neighbours kept close*: median rank, layers 10/20/30/40 | 1,972 / 8,571 / 7,018 / 4,981 | 15 / 52 / 45 / 35 | 7 / 10 / 9 / 10 |
| *Strangers placed close*: median real rank of the 5 nearest dots | 47,672 / 73,116 / 63,509 / 48,802 | 21 / 375 / 203 / 103 | 8 / 11 / 10 / 12 |
| qs2 (paper), mean | .992 / .997 / .996 / .995 | .746 / .861 / .855 / .832 | .583 / .636 / .626 / .648 |

* **t-SNE is best in both directions at every layer; UMAP keeps true neighbours but puts strangers close; 2D PCA is not usable for neighbourhoods.**
* About 0.38 of t-SNE's layer-20 qs2 (0.64) is already lost in the PCA-100 step before the 2D step (the "ceiling").
* **Patterns:** the pictures mostly organise *which token* was just written (same-token neighbours 94 % at layer 10, about 70 % at layers 20-40; chance 1.5 %), then math vs physics (72 % vs 50 % chance). Right vs wrong answers are almost invisible (44 % vs 39 %).
* **Path 43** is an exact 13-token loop (tokens 3,107-16,384, 1,021 repeats) and the only clear outlier at all four layers.
* **Measures from the paper that we tested and dropped** (with evidence): qs1 (measures crowding), qc1/qc2 step metrics (noise), crossings (no extra information over near-misses), stretch (redundant with rank).

Full tables: `docs/RESULTS.md`; numbered findings with verification tags: `docs/FINDINGS.md`; the story and every decision with
the options we tried: `docs/WALKTHROUGH.md` and `docs/PROJECT_DIARY.md`.

## Pipeline (what we tried and chose)

| Step | Chosen | Scripts |
|---|---|---|
| 1 Data | 100 of 1,000 paths; rare wrong / cut-off answers oversampled (36/36/12/12/2/2, seed 0) | `select_subset.py` |
| 2 Prepare vectors | **zu**: scale to length 1, standardise each number (statistics without the 87 giant states), scale to length 1 again; original length kept as an attribute | `save_zu_stats.py`, tests: `verify_centring.py`, `test_z.py`, `check_option_c.py`, `test_giants_pca.py` |
| 3 True neighbours | exact 10-NN of every state in all 5,120 numbers (GPU/MPS, verified vs float64) | `knn_exact.py` |
| 4 Shrink | PCA to 200 numbers (first 100 feed UMAP/t-SNE; sample fit, <= 300 states per path) | `pca_coords.py`, `test_pca_k.py`, `test_pca_full_fit.py` |
| 5 Pictures | PCA, UMAP (n_neighbors 15), openTSNE (defaults), seed 0, all states, 4 layers | `layouts.py`, `knn100.py`, `seed_repeat.py` |
| 6 Judge | rank, qs2, false closeness | `quality_qs.py`, `quality_local.py`, `false_closeness.py`, `fc_nb2d.py`, `quality_recheck.py` |
| 7 Tool + exports | browser app and its data | `export_app_data.py`, `export_tokens.py`, `export_token_display.py`, `export_path_info.py`, `export_fc.py`, `path_overview.py` |
| Pilots (kept as negative/neutral results) | step metrics, crossings, meaning of structure | `pilot_*.py`, `meaning_*.py`, `scale_hd.py`, `loops.py`, `token_structure.py` |
| Audit | 48 automated data checks | `audit_all.py` |

## Repository layout

```
app/        interactive tool (index.html, app.js, data/ = exported results, ~50 MB)
src/        every analysis script (each file starts with a docstring saying what it does)
outputs/    small results: summaries (*.json), logs, figures, subset_100.json, zu_stats_100.npz
report/     one-page report (PDF + LaTeX), slides (Path_Explorer_Slides.pptx) and speaker script (Slide_Script.md)
docs/       FINDINGS, RESULTS, WALKTHROUGH, NOTES, PROJECT_BRIEFING, PROJECT_DIARY, figures/
```

## What is NOT in this repository

* **The raw data** (Qwen3-14B residual vectors, 1,000 trajectories, 132 GiB) is too large for GitHub. It lives in
  `Data/.local/share/llmvis-experiment/runs/pilot-16384-445c2fa33aff/` on our machines (`index.parquet`,
  `pilot/samples/<id>/trajectory.safetensors` + `metadata.json`). The scripts in `src/` expect that layout and read it
  **read-only, one file at a time** (16 GB RAM). Without it you can still run the app and read all results.
* **Large intermediate arrays** (PCA-200 coordinates 4 x 334 MB, exact neighbour lists, false-closeness counts, quality
  arrays; see `.gitignore`). They are regenerated by the scripts above; compact versions that the app needs are in `app/data/`.
* The Qwen3-14B tokenizer (`tokenizer.json`, revision 40c06982...) is downloaded separately; `src/token_check.py` verifies it.

## Reproducing the pipeline (needs the raw data)

```bash
python3 -m venv .venv-dr && .venv-dr/bin/pip install -r requirements.txt   # analysis environment
# order: select_subset -> save_zu_stats -> knn_exact (per layer) -> pca_coords -> layouts (per layer)
#        -> quality_qs / quality_local / fc_nb2d / false_closeness -> export_* -> app
.venv-dr/bin/python src/select_subset.py
```

Each script's docstring states its inputs, outputs and run command. Fixed seeds are used everywhere (seed 0), so
re-runs give the same files.

## Limitations (honest summary)

* 100 of 1,000 paths, deliberately oversampled; about one third of the correct/wrong labels come from a review of answers the automatic parser could not read.
* Each quality measure sees one direction; qs2 is strict; scores are confounded by path length and distance to the nearest neighbour; the choice of preparation (zu) rests on a proxy because there is no ground truth.
* No user study; no touch support; only Chrome was used for testing.
* The 8-token window of the "repeated stretch" mode was chosen without a sensitivity test.

## Authors and thanks

Abhinav Yadav, Garima Papnai. Data: Qwen3-14B answers to MMLU-Pro questions. Reference: Munz-Körner & Weiskopf (2024);
van der Maaten & Hinton (t-SNE, 2008); McInnes et al. (UMAP, 2018); openTSNE (Poličar et al., 2024).
