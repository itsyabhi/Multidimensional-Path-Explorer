# Project briefing: everything we know so far (as of 7 Nov 2026)

Authors: Abhinav Yadav, Garima Papnai (IISc, Graphics). This file is for reading and for answering the professor's questions.

**How to read the tags**
- **[V]** = checked directly in files or by running a command in this session (7 Nov 2026).
- **[R]** = reported by the earlier assistant's audit output (scripts and JSON results exist on disk and I read them, but I did not re-run the audit).
- **[?]** = guess, not verified. Never say these as facts.

---

## 1. The project in one paragraph

We build an interactive visualization system to explore a **collection of hundreds of high-dimensional paths**. Our paths are LLM "thinking" trajectories: for each question, the model (Qwen3-14B) writes a long response token by token, and after each token we have a 5,120-number vector (the residual stream) at four depths (layers 10, 20, 30, 40). Joining those vectors in order gives a path through 5,120-dimensional space. We reduce them to 2D (PCA, UMAP, t-SNE) and add the *projection-quality and uncertainty* techniques of Munz-Körner & Weiskopf (2024), so a viewer can see where the 2D picture is misleading. The main aim is to **find patterns** (groups, outliers, structure). Interpreting what the patterns mean comes later (the professor's instruction). We do **not** propose a new dimensionality-reduction algorithm. [V: proposal PDF]

## 2. The proposal (what we promised)

Seven prioritized features: (1) multi-path overview; (2) interactive path/segment selection; (3) path comparison, clusters, outliers; (4) PCA vs UMAP vs t-SNE comparison; (5) projection-quality analysis (distance variation, local distortion, projected crossings, unreliable regions); (6) uncertainty-aware visualization (highlighting + halo); (7) trajectory-specific analysis (consecutive-state distance, direction changes, stretching/compression, crossings, high-D vs 2D distance correspondence). Pipeline in the proposal: preprocess, PCA to ~50 dims, then 2D with PCA/UMAP/t-SNE keeping time order.

Research questions: (1) How to represent and explore hundreds of paths in 2D? (2) How do DR methods change the perceived structure? (3) What patterns/outliers can users find? (4) What distortions arise, and how can quality/uncertainty techniques expose them?

Note the proposal says "hundreds of paths" and "more than 128 dimensions"; we have 1000 paths and 5,120 dims.

## 3. The reference paper

**Munz-Körner & Weiskopf, "Exploring visual quality of multidimensional time series projections", Visual Informatics 8 (2024) 27–42.** Code (MIT licence) is already on disk in `Graphics Project/visualQuality/`. [V]

**Problem.** When time series are projected to 2D and drawn as dots joined by lines, projection errors can mislead: a short line may not mean a small change, crossing lines look like recurrence, etc.

**Five misinterpretation scenarios.**
- C1 varying distances read as varying speed;
- C2 an erroneous "jump" (large 2D distance, small real distance);
- C3 a wrongly placed sample looks like an outlier (a special case of two jumps);
- C4 an intersection in 2D that does not exist in the data;
- C5 a false intersection that comes with a jump.
Local effects: C1–C3. Global effect: intersections C4–C5.

**Paper's pipeline.** optional z-score, then PCA to 50 dims (when dimension is very high), then 2D projection, then find intersections of connecting lines, reconstruct two high-D points at each intersection, compute metrics, then draw (highlight view or halo view).

**Metrics.** d_ij = distance in the original space, δ_ij = distance in 2D, both normalized to [0,1]. [V: read in PDF page 6 and the code]
- qc1(t) = δ(t,t+1) − d(t,t+1), range [−1,1] (negative = too short in 2D, positive = too long).
- qc2(t) = (δ(t,t+1) − d(t,t+1) − mean of the same difference over the other connections in a window w)/2. Paper uses w=7.
- qs1(t) = average over the k nearest neighbours of x_t **in the original space** of (δ(t,i) − d(t,i)), k=5.
- qs2(t) = 1 − |V∩U|/k, where V = k nearest in 2D, U = k nearest in original space. 0 = neighbourhood kept, 1 = fully lost.
- Intersections: lines are straight or centripetal Catmull–Rom splines, found with the Bentley–Ottmann sweep. At an intersection, the two crossing segments are located in the original space by **piecewise-linear interpolation with the same curve parameters**, and the distance between those two reconstructed points measures how wrong the crossing is.

**Visual designs.** Highlight view colours/sizes points and lines by metric; halo view makes bad points small, bad lines thin or faded, and fades false intersections.

**Paper's evidence.** Artificial data (spirals, clusters, crossing lines; 100–1000 steps); Kármán vortex (801 steps); Hurricane Dorian (95 frames); COVID-19 (162 weeks). No user study.

**Paper's weaknesses (our slides)**: no user study; interpolation can be wrong for non-linear projections; sensitive to choices (metric, scaling, k, w); only diagnoses, does not improve the projection; clutter in crowded regions. [V: your slides]

**Facts about the paper's code (`visualQuality/exploreData.py`).** [V]
- Builds **full N×N pairwise distance matrices** (`getPairwiseDistances`, `sortNearestNeighbors`). Fine for ≤~1000 samples. Our 100-path subset has 438,161 states: the matrix would be ~770 GB in float32 (438,161² × 4 B). So it cannot be reused as is.
- "Normalized to [0,1]" is done by dividing by the **maximum** (max pairwise distance, or max consecutive-step distance).
- Stack: Python (numpy, scikit-learn, umap-learn, numba) + Flask + D3. Old pinned versions (numpy 1.19, Python 3.7).

## 4. Where the data came from (provenance) [V: manifest.json, metadata.json, quality.json]

| Item | Value |
|---|---|
| Model | `Qwen/Qwen3-14B`, 40 transformer layers, hidden size 5,120 |
| Questions | `TIGER-Lab/MMLU-Pro` (revision b189ec76…), multiple choice with options A–J |
| Subjects used | **math** and **physics**, 500 each (the dataset has 1,351 math and 1,299 physics questions). How the 500 were picked is not stated in the files I read |
| Generation | one sampled response per question: temperature 0.6, top-p 0.95, top-k 20, **max 16,384 new tokens**; the model starts every response with a `<think>` token (id 151667, true for all 1000) |
| Capture | the finished response was fed through the model a second time and the activations saved ("no second response was generated"). Precision: BF16 |
| Layers saved | 10, 20, 30, 40 (one-based, output of the block, **before the final normalization**) |
| Hardware | one NVIDIA A100 80 GB; total generation time ≈ 126,016 s ≈ 35 h (math 56,225 s + physics 69,791 s) |
| Run | `pilot-16384-445c2fa33aff`, 1000 committed samples, stop reason "completed_target" |

**Capture checks in the manifest** (reported by whoever made the data): causal-prefix invariance passed; first/last-token alignment passed; "chunked vs one-shot" residual minimum cosine 0.99983 (max abs difference 32); "online vs replay" residual minimum cosine 0.99969 (max abs difference 8). These say the saved vectors are numerically very consistent between ways of computing them. The manifest also contains `data_outcome: "verified_partial"` and I do not know what "partial" refers to. **Ask the professor.**

**How "correct" was decided (important for labels).** [V]
- The automatic answer parser could not read **323 of the 1000** answers (236 math, 87 physics); before review the count was 595 correct (59.5%).
- A later review pass ("saved-final-answer-review-v1", finished 2026-10-14) re-labelled those 323: **291 correct, 32 incorrect**. Reasons recorded: 290 + 32 "unambiguous_final_option" and 1 "terminal_explicit_option_after_deliberation". The report states the tensor and token data were unchanged.
- Final: 886 correct, 95 incorrect, 19 not graded (truncated). Accuracy 88.6% of all, 90.3% of the 981 complete ones.
- The files identify the reviewer only by a hash. **I do not know whether it was a person, a model or a script.** So roughly a third of the labels rest on that review. Ask.

## 5. The files on disk [V unless noted]

```
Graphics Project/
  Graphics_Proposal.pdf                                   our proposal
  uncertainity aware representation of Projected temporal Paths .pdf   = the Munz-Körner paper (16 pages, your highlights)
  Exploring Visual Quality of Multidimensional Time Series Projections.pdf/.pptx   = your presentation of the paper
  visualQuality/                                          the paper's code (MIT)
  Project/
    CLAUDE.md                     running log for the AI assistant (decisions, verified facts, mistakes to avoid)
    PROJECT_BRIEFING.md           this file
    src/select_subset.py          our only code so far (picks the 100 paths)
    outputs/subset_100.json       the chosen 100 paths
    Index summary.png, the Huge states:tokens.png   your screenshots of earlier audit output
    Data/
      llm-trajectories.tar.gz     114,130,458,499 bytes = the compressed archive (this is the "114 GB")
      trajectory-format.md        professor's format description
      .local/share/llmvis-experiment/runs/pilot-16384-445c2fa33aff/    (hidden folder) THE EXTRACTED RUN. READ-ONLY.
        index.parquet             one row per path (1000 rows)
        manifest.json, quality.json, selected.json, reviews/, validation/ (10 extra test samples)
        pilot/samples/0000 … 0999/{trajectory.safetensors, metadata.json}
        .venv/                    Python 3.9 environment
        audit.py, audit2.py, index_summary.py, audit_summary.json, audit2_summary.json
        .git/                     a git repo with NO commits. NEVER `git add` here: it would try to track 132 GB.
```

**Index columns:** sample_id, question_id, category, outcome, correct, answer_score, parsed_answer, gold_answer, prompt_length, response_length, tensor_path, metadata_path, tensor_sha256. Sample ids are ordered 0000–0999 and categories are **interleaved** (each block of 100 has 50 math and 50 physics), so neighbouring ids tell you nothing.

**`trajectory.safetensors` keys.**
- `residual` [T, 4, 5120] BF16: `residual[t, l, :]` is the vector **after processing generated token t** at layer `layer_numbers[l]`.
- `generated_token_ids` [T].
- `layer_numbers` [4] = 10, 20, 30, 40.
- `prompt_anchor` [4, 5120]: the vector of the **last prompt token only**.
- `prompt_token_ids` [P].
- `absolute_positions` [T] int64: **= prompt_length + t** (checked: true for all 1000 paths).
Each state is 4 × 5120 × 2 bytes = 40,960 bytes. All 1000 paths: 3,426,123 states = 140.3 GB decimal = about 132 GiB on disk.

**`metadata.json`** has the question and options, the full decoded response, stopping reason (`eos` for 981, `max_new_tokens` for 19), parse status, generation config, and **`token_regions`**, a list of `{start, end, region}` with three region names:
- `control` (special tokens),
- `thinking` (the model's reasoning),
- `final_answer` (the short final line, median 5 tokens).
Patterns across all 1000 paths: 981 paths have control|thinking|control|final_answer|control; 14 truncated paths have only control|thinking (never finished thinking); 5 truncated paths reach a partial final_answer. Tokens by region: thinking 3,181,914 (92.87%), final_answer 241,242 (7.04%), control 2,967 (0.09%).

## 6. The data in numbers [V: recomputed from index.parquet]

- 1000 paths: 500 physics + 500 math. Total tokens (states per layer) 3,426,123.
- Response length: min 210, p10 467, median 2012, p90 8380, max 16384, mean 3426.
- Prompt length: min 92, median 200, max 846.
- Median length by group: correct 1823, incorrect 5835; math 1860.5, physics 2271 (quality.json prints the upper middle value, 1862 and 2273: same data, different median rule).
- Truncated: 19 paths, all exactly 16,384 tokens (the cap). They are 1.9% of paths but 9.1% of all tokens.

| Group | Paths | Mean length |
|---|---|---|
| math, correct | 466 | 2,650 |
| math, incorrect | 28 | 7,035 |
| math, truncated | 6 | 16,384 |
| physics, correct | 420 | 3,011 |
| physics, incorrect | 67 | 6,239 |
| physics, truncated | 13 | 16,384 |

## 7. The audit (what the earlier assistant found) [R]

**What was run.** `audit.py` and `audit2.py` read **40 random paths** (seed 0; lengths 228–11,674; 154,297 states per layer) one file at a time. `audit2.py` reports counts of states above several norm-ratio levels *without using any cut-off*. "Ratio" = a state's norm divided by the median norm of its own path at that layer.

| Layer | Median norm | p99 norm | Max norm | Median step | Step ÷ norm | Median consecutive cosine |
|---|---|---|---|---|---|---|
| 10 | 64.6 | 83.7 | 118.5 | 41.2 | 64% | 0.808 |
| 20 | 110.6 | 143.5 | 12,595 | 72.3 | 65% | 0.791 |
| 30 | 424.6 | 525.1 | 12,843 | 294.6 | 69% | 0.765 |
| 40 | 1,697.5 | 3,527.6 | 6,071 | 1,213.7 | 72% | 0.762 |

(Step ÷ norm is my own division of the two medians. Interpretation: consecutive states are far apart and fairly different in direction, so the polylines will look jittery, like a hairball.)

**Extreme states.** Only at layers 20 and 30, the **same 28 states** (0.018% of states) in **16 of the 40 paths**.
- Layer 20: ratios 16–115. Next-largest state: 1.9. A huge empty gap.
- Layer 30: ratios 4.5–30. Next-largest: 1.5.
- Layer 10: none (max 1.9). Layer 40: a smooth tail up to 4.4 in all 40 paths, mostly near path ends. Looks structural; do not delete.
- They occur only at positions ≥ 2,027, in paths of length ≥ 4,772 (16 of the 17 such paths in the sample have them), on token ids 13, 15, 16, 220, 1817, 4236. **[?]** My guess that these are punctuation/digit/space tokens (".", "0", "1", " ") is unverified: nobody has decoded them.

**Principal-component check** (first / first five / first fifty components; done on up to 500 random states per path, so about 19,000 states per layer, **not** all 154,297):

| Layer | Raw | Centred + unit length | z-scored |
|---|---|---|---|
| 10 | 4.3 / 12.9 / 40.4 % | 5.5 / 16.9 / 46.6 % | 1.8 / 6.1 / 26.0 % |
| 20 | **48.9** / 54.7 / 69.1 % | **4.4** / 14.9 / 42.6 % | 1.4 / 5.1 / 21.4 % |
| 30 | 9.4 / 17.4 / 39.9 % | 6.2 / 14.0 / 37.5 % | 2.0 / 6.4 / 24.5 % |
| 40 | 24.2 / 35.8 / 57.7 % | 16.8 / 29.0 / 52.8 % | 3.4 / 10.6 / 37.3 % |

Reading: at layer 20, one direction dominated the raw PCA (49%); after centring and normalizing it drops to 4.4%. It is very likely caused by the giants, but the audit did not isolate them, so call it "very likely". At layer 40, one component still takes 16.8% after normalization, so something structural remains there. z-scoring gives the lowest percentages, which does **not** prove it is bad.

**Dimension 731** is the highest-variance dimension at all four layers. Unexplained. (Also at layer 20 the top five dimensions held 80.5% of raw variance.)

## 8. Decisions made so far

| # | Decision | Why | What we give up | Status |
|---|---|---|---|---|
| 1 | Develop on **100 paths** first; N is a setting; final N (maybe ~300, a guess) decided after timing UMAP/t-SNE/metrics | proposal says "hundreds"; 16 GB laptop; fast iteration; storage is not the limit | the first plots show fewer paths than the proposal's aim | decided by you |
| 2 | Pick them by **scheme B**: math-correct 36, physics-correct 36, math-incorrect 12, physics-incorrect 12, math-truncated 2, physics-truncated 2; random inside each group, seed 0, group label stored | patterns are most likely to be interesting in wrong/cut-off paths; a random pick would give only ~11 of them | the 100 are not a fair sample of the 1000 (must be labelled "deliberately oversampled") | decided by you |
| 3 | **Normalize every state to unit length** (option B), keep the original length as a separate value | removes the 28 giants without any cut-off; works at layer 40 where there is no gap; for unit vectors ‖a−b‖² = 2 − 2cos, so the paper's formulas still apply | distances become cosine-based: a deviation from the paper (which uses plain Euclidean) that must be stated; length alone can no longer shape the picture (but can be a colour) | decided ("choose the best", Claude's recommendation) |
| 4 | Keep the original data untouched (`pilot/` is read-only) | safety | nothing | rule |

## 9. What has actually been done

1. Read proposal, paper, your slides, the data format doc, the audit scripts/results, the paper's code (key parts).
2. Installed `poppler` (to read PDFs). Nothing else installed.
3. Created `src/`, `outputs/`; copied and updated `CLAUDE.md`.
4. Wrote `src/select_subset.py`; produced `outputs/subset_100.json`: 100 paths, **438,161 states** (my pre-estimate was ~430k). Checked: re-running gives an identical file; all 100 tensor files exist; each has shape [T,4,5120] and T equals the index's `response_length` (read from file headers only, no tensor data loaded). Counts: math-correct 120,996 states; math-incorrect 75,358; math-truncated 32,768; physics-correct 89,233; physics-incorrect 87,038; physics-truncated 32,768. Length min/median/max 228 / 2,725 / 16,384.
5. **Not done yet:** no PCA, no projection, no metric, no plot, no app.

## 10. Still open / next steps

Open decisions (one at a time, with you): centring (measure ‖mean‖ ÷ ‖state‖ on the 100 subset first: ~18 GB read, not yet run); what to do with flagged giant states (still project them but do not use them to fit the PCA?); metric space (PCA-50 vs full 5,120); smoothing before projecting; final N.
Pipeline plan: clean + PCA-50 per layer (one streaming pass, all 4 layers) → 2D projections (PCA/UMAP/t-SNE; fit on a sample, place the rest) → paper's metrics and trajectory metrics re-implemented with nearest-neighbour search → path-level features and clustering → interactive WebGL app → pattern discovery.
Known scale risks: ~438k states already; UMAP/t-SNE time and crossing counts (could be millions) are **not measured**.

## 11. Corrections: places where earlier statements were looser than the data

1. The PCA percentages (48.9% → 4.4%) come from ~19,000 sampled states per layer, not all 154,297. "Driven by the 28 giants" is a strong inference, not an isolated test. (CLAUDE.md fixed.)
2. I compared layer 20's normalized 4.4% with layer 10's *raw* 4.3%. The like-for-like layer-10 figure is 5.5%.
3. "Steps are about 65–70% of the norm" is really 64–72% across layers.
4. I earlier wrote "900 GB" for the all-pairs matrix without stating the number size: 470 GB at 4 bytes for 343k states; for the actual 438k states it is ~770 GB at 4 bytes (1.5 TB at 8 bytes). Conclusion unchanged: impossible here.
5. Option A in the sampling discussion had rounded counts that summed to 101. Fixed when re-explained.
6. Earlier assistant's mistakes (already listed in CLAUDE.md): wrong path count (700), arbitrary "5× median" cut-off, guess about the length limit, mixing layer-20 and layer-30 norms.

## 12. Questions the professor may ask, with honest answers

**What are your "paths"?** For each question, the ordered list of the model's internal vectors, one per generated token, at one layer. Four layers, kept separate.

**Why four layers separately?** The data notes say so; vectors at different layers live in different spaces and have very different sizes (typical norm 65 → 1,697).

**Why PCA to 50 first?** It is the paper's pipeline for high-dimensional data and cuts cost; the proposal says "such as 50". Open: whether metrics should use PCA-50 or the full 5,120 dims. We don't yet know how much structure PCA-50 keeps (the audit's top-50 share was 37–53% for centred+normalized layers 10–40 on its sample, so a lot is lost; this is a point to raise).

**Why normalize to unit length?** To stop 28 extreme states (up to 115× typical) from dominating PCA and from squashing the paper's max-normalized distances, without picking a cut-off. Cost: distances become cosine-based.

**Why not z-score, as the paper allows?** z-scoring gives all 5,120 dimensions equal weight, which can blow up small, noisy dimensions (my reasoning; not tested). The audit showed it gives the lowest explained variance, which is not proof.

**Why only 100 paths, and why oversample?** Laptop limits and fast iteration; oversampling because wrong/cut-off paths are rare (~9.5% and 1.9%) but are the most likely to differ. Final size comes after timing.

**What are the 28 extreme states?** Unknown. Facts: layers 20 and 30 only; same states; late in long paths; a few token ids. We do not claim a cause.

**Can't you just use the authors' code?** It needs all-pairs distance matrices (~770 GB for our 100-path subset), so the metrics must be re-implemented with nearest-neighbour search. That scaling is a concrete part of our contribution.

**What's new compared to the paper?** (a) Scale: hundreds of paths and hundreds of thousands of states instead of ≤1000 samples; (b) many paths at once, comparison and clustering; (c) a real LLM dataset. We do not claim a new DR method.

**Are the labels reliable?** About a third (323) of correctness labels come from a review pass whose reviewer we cannot identify from the files; 19 paths have no label.

**Is the activation capture trustworthy?** The manifest reports passed consistency checks (cosines ≥ 0.9997). We have not tested this ourselves.

**What results do you have?** Honest answer: data understanding, an audit, decisions, a reproducible 100-path subset. No projections or app yet.

**Questions to ask him** (my default in brackets): final deliverable and deadlines; what "similar paths" means [compare shapes and summary features]; is cosine normalization OK; is a subset OK [100 then ~300]; are approximate nearest-neighbour metrics OK; does he know what the 28 states are; smoothing allowed [show raw and smoothed]; layer comparison [separate]; use of labels for colouring/validation; link points back to text/tokens; one shared projection per layer [yes] with fit-on-sample; lab compute access; reuse of paper's code; what does `data_outcome: "verified_partial"` mean; who did the answer review; will more data come; what patterns he expects; crossings only for selected paths.

## 13. Glossary

- **Residual stream:** the running vector each transformer layer reads and updates for each token.
- **State:** one such vector (one token, one layer). **Path:** all states of one response, in order.
- **PCA:** linear projection onto directions of largest variance. **t-SNE / UMAP:** non-linear methods that keep neighbourhoods; they distort global distances.
- **Normalization (here):** divide each vector by its length; distances then reflect angle (cosine).
- **kNN:** k nearest neighbours. **Intersection:** two projected line segments crossing.
- **Halo / highlight view:** the paper's two uncertainty displays.
- **BF16:** 16-bit number format used to store the vectors.
