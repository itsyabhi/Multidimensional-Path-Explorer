# RESULTS: what we tried and what we got (verified numbers only; source files in brackets)

Layers 10/20/30/40 are always listed in that order. 100-path development subset = 438,161 states. Details and caveats: README.md and CLAUDE.md.

## 1. Which preparation of the vectors? (full-pool 10-nearest-neighbour overlap, 2000 questions; outputs/knn_full_pool_100.json, test_z_100.json)
Overlap = share of the 10 nearest neighbours that two preparations agree on.
| Compared | L10 | L20 | L30 | L40 |
|---|---|---|---|---|
| a (normalize only) vs c (normalize, subtract mean, renormalize) | .93 | .90 | .89 | .83 |
| c vs z (per-dimension z-score, then normalize) | .88 | .74 | .86 | .86 |
| z vs zu (CHOSEN: normalize, z-score, normalize) | .996 | .996 | .997 | .984 |
Neighbours within 5 tokens of the question (hint that time-neighbours are found): c .004/.023/.042/.026 vs z .006/.084/.066/.027.
Chosen: **zu**. Option c is the fallback.

## 2. Giants (87 states with huge length at layers 20/30), effect on PCA directions (outputs/test_giants_pca_100.json)
Top-2 direction overlap with vs without giants: .9996/.9994/.9965/.9998. Decision: no special rule; keep each state's original length as an attribute.

## 3. Squeezing to k PCA numbers: share of the TRUE 10 neighbours (full 5120 numbers) still found (outputs/test_pca_k_100.json)
| k | L10 | L20 | L30 | L40 |
|---|---|---|---|---|
| 50 (paper) | .60 | .49 | .50 | .49 |
| 100 (chosen as input for UMAP/t-SNE) | .69 | .61 | .60 | .61 |
| 200 | .77 | .70 | .69 | .70 |
Variance kept by 50/100/200 numbers: L10 .28/.38/.50, L20 .22/.30/.41, L30 .24/.33/.44, L40 .36/.46/.57 (outputs/pca200_zu_model_L*.npz).

## 4. PCA fitted on a sample (kept) vs on all states (outputs/test_pca_full_fit_100.json)
Overlap of the first 2 / 100 directions: L10 .82/.84, L20 .51/.82, L30 .55/.81, L40 .49/.85. Variance of ALL data kept by 100 directions, sample fit vs full fit:
L10 .389/.408, L20 .297/.317, L30 .322/.345, L40 .488/.508.

## 5. Exact 10 nearest neighbours of all states (full 5120 numbers) (outputs/knn_zu_L*_meta.json)
Calculation time 31/23/29/25 min (L10/20/30/40). Checks against a float64 brute force: 0 neighbour-set differences. Share of the 10 neighbours in the SAME path: .586/.701/.717/.685;
within 5 tokens: .0065/.0842/.0643/.0256. Largest hub (a state that is a neighbour of this many others): 55/70/82/137.

## 6. The 2D layouts (all 438,161 states per layer; outputs/layout_L*_{pca,umap,tsne}.npy, picture outputs/layouts_all_layers.png)
| Layer | UMAP time | t-SNE time |
|---|---|---|
| 10 | 641 s | 195 s |
| 20 | 712 s | 203 s |
| 30 | 2391 s (exact neighbours given) | 214 s |
| 40 | 3086 s | 361 s |

## 7. Quality of the layouts: qs2 = 1 - (true 5 neighbours also among the 5 nearest in 2D)/5; 0 good, 1 bad (outputs/quality_qs_summary.json)
Average qs2:
| Layer | PCA | UMAP | t-SNE |
|---|---|---|---|
| 10 | 0.992 | 0.746 | 0.583 |
| 20 | 0.997 | 0.861 | 0.636 |
| 30 | 0.996 | 0.855 | 0.626 |
| 40 | 0.995 | 0.832 | 0.648 |
Share of states keeping at least 3 of the 5 true neighbours: PCA ~0; UMAP .180/.074/.075/.097; t-SNE .383/.301/.317/.284.
Share keeping none: PCA 97-99%; UMAP .35/.59/.57/.52; t-SNE .14/.17/.16/.18. Worst at the first and last 10% of a path.
Caveat: strict exact-set measure; part of the loss comes from the 100-column PCA squeeze.


## 8. Why the paper's qs1 does not work at our size, and what we use instead (outputs/scale_hd_100.json, quality_local_summary.json)
RECHECK of the planned qs1 scaling: in the 5,120 numbers two RANDOM states are almost all the same distance apart (median 1.42 / 1.42 / 1.42 / 1.42, 1-99% range about 1.2-1.5 at every layer),
and a true neighbour is at 30-55% of that (median true 5-NN distance 0.43 / 0.78 / 0.70 / 0.58). In 2D with 438,161 points a neighbour sits at 0.2-0.4% of the picture width. So qs1 with a global
scaling (maximum OR median of random pairs) is negative for 96-99.9% of states in every layout (mean -0.2 to -0.48) and the methods barely differ (layer 20: UMAP -0.436, t-SNE -0.448):
it measures crowding, not quality. REJECTED as the main measure. Replaced by two scale-free measures (src/quality_local.py, verified against brute force on 150 random states
in 4 layouts: 0 mismatches in rank and in stretch; an earlier float32 version had off-by-one ranks, fixed by float64):
- **rank**: position of each of the 5 true neighbours among ALL states ordered by 2D distance (1 = nearest in the picture). Median rank / share within rank 10 / share within rank 100:
| Method | L10 | L20 | L30 | L40 |
|---|---|---|---|---|
| PCA median rank | 1972 | 8571 | 7018 | 4981 |
| UMAP median rank | 15 | 52 | 45 | 35 |
| t-SNE median rank | 7 | 10 | 9 | 10 |
| PCA within rank 10 | 0.015 | 0.005 | 0.008 | 0.009 |
| UMAP within rank 10 | 0.410 | 0.232 | 0.242 | 0.275 |
| t-SNE within rank 10 | 0.606 | 0.512 | 0.526 | 0.508 |
| UMAP within rank 100 | 0.844 | 0.596 | 0.622 | 0.668 |
| t-SNE within rank 100 | 0.909 | 0.761 | 0.772 | 0.804 |
- **stretch** (log10, 0 = true neighbours are as close in the picture as they are in reality, measured in units of each space's own local neighbourhood radius; +1 = 10x too far). Median stretch:
| Method | L10 | L20 | L30 | L40 |
|---|---|---|---|---|
| PCA | 1.42 | 1.73 | 1.70 | 1.62 |
| UMAP | 0.43 | 0.81 | 0.78 | 0.68 |
| t-SNE | 0.25 | 0.58 | 0.55 | 0.47 |
Same ordering as qs2: t-SNE best, UMAP second, PCA worst. Caveat: layouts come from PCA-100 (60-69% of true neighbours exist there), so part of the loss is the squeeze before 2D.


## 9. Step metrics (qc1/qc2, rank version): PILOT, judged NOT worth the full run (src/pilot_step.py, pilot_step2.py; outputs/pilot_step_L20.npz, pilot_step2_L20.npz, logs)
Idea tested: for a step t -> t+1, true rank = how many of all 438,161 states are closer to t than t+1 is (exact, 5,120 numbers); picture rank = same in 2D;
score = log10(picture rank) - log10(true rank) (rank version of qc1); qc2 = score minus mean of the other steps in a window of 7 (/2), as in the paper. Layer 20 only.
Pilot A: 30,000 random steps. Pilot B: every step of 4 full paths (14,708 steps).
- Reality: the next token is typically one of the ~60 closest states: true rank percentiles 5/25/50/75/95 = 3 / 12 / 59 / 471 / 16,612 (a random state: median 217,708). Step distance median 1.07 vs 1.42 for random pairs.
- Picture: the median picture rank of the next token is 10^4.54 (PCA), 10^5.0 (UMAP), 10^4.74 (t-SNE) out of 438,161: in EVERY layout the step looks like a big jump. Median score +2.60 / +2.71 / +2.49 (PCA/UMAP/t-SNE).
  => the average level does NOT separate the methods (t-SNE vs UMAP vs PCA differ by 0.1-0.2 of 2.6), unlike the neighbour measures (sections 7-8).
- Share of the score explained by the true step size alone (R2): PCA 0.63, UMAP 0.21, t-SNE 0.14 (qc2: 0.43 / 0.17 / 0.10) => for PCA it mostly measures the data, not the layout.
- qc2 is step-by-step noise: lag-1 autocorrelation -0.09 / -0.06 / -0.06 (no runs of consecutive bad steps), standard deviation 0.5-0.66 (a factor 3-5 in rank).
- After removing the true-rank effect, UMAP and t-SNE agree on which steps look odd (residual correlation 0.675; PCA vs UMAP/t-SNE 0.30). Agreement between two different methods means the flag mostly follows the DATA
  (local crowding around t), not a layout-specific error, so it cannot tell which method failed.
- The plain score (qc1-rank) is coherent along a path (lag-1 autocorrelation 0.24-0.38 vs about 0 for random pairs, 2,079 pairs) but that is mainly because consecutive steps share a point.
DECISION (Claude's recommendation after the pilot; user asked to run it only if useful): do NOT run the full 1h40 computation for qc1/qc2. Quality of the layouts is judged with qs2 + neighbour rank + stretch.


## 10. RECHECK of the layout-quality measures (qs2, neighbour rank, stretch) (src/quality_recheck.py, seed_repeat.py; outputs/quality_recheck_L20.json, seed_repeat_L10.log)
40,000 random query states vs all 438,161. Layer 20 for sensitivity/ceiling/ties; layer 10 for seeds.
**Sensitivity (layer 20, t-SNE blurred with Gaussian noise; unit = typical 2D spacing of a state's 5th neighbour):**
| Layout | qs2 | median rank | share rank<=10 | median stretch |
|---|---|---|---|---|
| t-SNE as is | 0.638 | 10 | 0.51 | 0.59 |
| + noise 1x | 0.797 | 19 | 0.345 | 0.60 |
| + noise 4x | 0.950 | 76 | 0.096 | 0.80 |
| + noise 16x | 0.995 | 800 | 0.010 | 1.24 |
| + noise 64x | 1.000 | 10,050 | 0.001 | 1.76 |
| shuffled (random layout) | 1.000 | 219,006 (= N/2, chance) | 0.000 | 2.82 |
=> all three get worse smoothly; qs2 SATURATES (0.95 already at 4x), rank keeps separating.
**Ceiling (the same measures inside the 100-PCA space the layouts start from):** qs2 0.38, median rank 3, share rank<=10 0.79. So 0.38 of t-SNE's qs2 0.64 is lost BEFORE the 2D step
(UMAP: 0.86, PCA-2D: 0.998). The 2D step itself moves the median rank from 3 to 10 (t-SNE) / 53 (UMAP) / 8,533 (PCA).
**Seed noise (layer 10, second random seed):** t-SNE qs2 0.585 / 0.586, median rank 7 / 7, share rank<=10 0.604 / 0.603; UMAP 0.748 / 0.747, 15 / 15, 0.408 / 0.408.
Seed-to-seed difference of the mean log10 rank: t-SNE 0.000, UMAP 0.005 versus the t-SNE-UMAP gap 0.308 => the method ranking is far larger than seed noise.
Per-state scores repeat across seeds: Spearman of the per-state mean log rank 0.947 (t-SNE), 0.736 (UMAP); qs2 overlap 0.863 (t-SNE), 0.470 (UMAP). Per-state UMAP qs2 is noisy.
**Agreement of the three measures (t-SNE, per state, Spearman):** rank vs stretch 0.91 (REDUNDANT), qs2 vs rank -0.67, qs2 vs stretch -0.47.
**Ties:** 12.3% of states have a flat true-neighbour list (10th neighbour distance < 1.03 x 5th; median ratio 1.07). They score worse (t-SNE median rank 47 vs 9, qs2 0.79 vs 0.62), so for them the 'true 5' is partly arbitrary.
**Confounds:** per-state mean log rank correlates 0.60 with the true distance to the 1st neighbour (sparse regions score worse whatever the layout) and -0.64 with path length (per-path medians of the mean log rank:
5th/50th/95th percentile 1.04/1.37/1.83, 99 paths). Method comparisons are safe; reading a coloured map partly shows sparse regions.
VERDICT: USEFUL. Main measure = neighbour RANK (best range, repeatable); qs2 = easy-to-explain companion (saturates); stretch = redundant with rank (kept in files, not reported).
Always report with the ceiling (the loss before 2D) and note ties/crowding confounds.


## 11. Crossings (paper's intersection check): PILOT, judged NOT usable as a score at our size (src/pilot_cross_prep.py, pilot_cross.py; outputs/pilot_cross_L20.json)
Layer 20, the 4 pilot paths (64, 80, 12, 82; 14,708 segments = lines from token t to t+1). For every pair of segments that cross in the picture (not adjacent in the same path), the two crossing points are rebuilt
in the full 5,120-number zu space by linear interpolation along the segments and their distance is measured. Crossing test verified: an independent orientation test agrees on 44,988 random pairs (0 disagreements).
Baselines (distance between two rebuilt points): RANDOM = random segments, random positions (what a crossing looks like if its place carried no information): 5/25/50/75/95% = 1.13/1.21/1.26/1.31/1.36;
TRUE-NEIGHBOUR = a segment and the segment of one of its 5 true neighbours (what a real meeting looks like): 0.50/0.70/0.83/0.96/1.13 (note: rebuilt midpoints are shorter than states, so random is 1.26, not 1.42).
| Layout | median segment length / median random-pair distance in the picture | crossings | crossings per segment | between different paths | crossing distance 5/25/50/75/95% | below true-neighbour median | above random median |
|---|---|---|---|---|---|---|---|
| PCA | 0.36 | 3,143,739 | 427 | 65% | 1.03/1.15/1.22/1.27/1.34 | 0.7% | 28% |
| UMAP | 0.63 | 9,512,012 | 1,293 | 64% | 1.08/1.18/1.23/1.28/1.34 | 0.5% | 34% |
| t-SNE | 0.47 | 5,640,972 | 767 | 63% | 1.05/1.16/1.21/1.26/1.32 | 0.7% | 26% |
READING: a typical step is 36-63% as long as the distance between two random points in the picture, so every segment crosses hundreds of others (0-0.7% of segments have no crossing). Only 0.5-0.7% of crossings look like a
real meeting; the distance at a crossing (median 1.21-1.23) is almost the random value (1.26) and nearly identical in the three layouts, so it does NOT separate the methods. Extrapolation (UNVERIFIED): crossings grow with the number
of segment pairs, x~890 for all 438,061 segments => several billion crossings per layout.
DECISION (Claude, delegated; user asked for a pilot first): no full crossing computation, no crossing score. Consequence for the interface: do NOT draw all lines; use dots/density for the overview and draw lines only for selected paths.


## 12. Overview of the 100 paths: do paths form groups? (src/path_overview.py; outputs/path_overview_summary.json; app/data/overview.json)
Path-to-path relatedness comes from the stored EXACT 10-nearest-neighbour lists (all 5,120 numbers), so it does not depend on any picture: count[a,b] = neighbour slots of states of path a that point into path b;
profile = count / (slots of a outside a); chance = length_b / (N - length_a); enrichment = log2((profile+0.001)/(chance+0.001)). Check run before building (all layers):
| Layer | share of a path's neighbours inside itself (median, p10-p90) | top-3 partner paths hold this share of the OUTSIDE neighbours (chance 0.11) | outside neighbours from the same category math/physics (chance 0.49) | Spearman(own share, path length) |
|---|---|---|---|---|
| 10 | 0.48 (0.26-0.68) | 0.22 | 0.69 | 0.80 |
| 20 | 0.63 (0.36-0.80) | 0.25 | 0.66 | 0.63 |
| 30 | 0.65 (0.36-0.83) | 0.25 | 0.68 | 0.60 |
| 40 | 0.61 (0.33-0.79) | 0.24 | 0.70 | 0.59 |
Cross-layer agreement of the path-pair enrichment (Spearman over all pairs): L10 vs L20 0.91, L20 vs L30 0.95, L30 vs L40 0.93 => the structure is reproducible, not noise.
CAVEAT: the own-path share rises with path length (rho 0.6-0.8), so it is NOT shown as a finding about revisiting; the app labels it 'grows with length'.
Layout of the paths: distance = mean of the two ranks (b among a's partners, a among b's partners) / 99, then metric MDS (seed 0, 8 starts). Fidelity of the layout:
| Layer | Spearman(path distance, layout distance) | share of a path's 5 closest partners kept among its 5 nearest circles (chance 0.051) |
|---|---|---|
| 10 | 0.760 | 0.360 |
| 20 | 0.751 | 0.326 |
| 30 | 0.733 | 0.298 |
| 40 | 0.721 | 0.350 |
App (visual check, layer 20): math paths (blue, cyan) mostly on one side, physics paths (orange, red, yellow) on the other, incorrect paths forming their own groups; hover lists the exact top-3 partners (e.g. path 66 -> #42, #48, #7).
Not tested: whether the groups are the same as clusters by some other path feature, or what they mean (interpretation comes later).


## 13. Token text (tokenizer downloaded with the user's OK) and what the token explains (src/token_check.py, export_tokens.py, token_structure.py; outputs/token_summary.json, token_structure_summary.json)
Download (user agreed 20 Nov): Qwen/Qwen3-14B tokenizer.json (11,422,654 bytes) and tokenizer_config.json (9,732 bytes) at revision 40c069824f4251a91eefaf281ebe4c544efd3e18 (the revision recorded in our data), saved in Data/tokenizer/, parsed only as data.
**Verification:** decoding the stored token ids of all 100 paths (438,161 tokens) gives text exactly equal to the stored decoded_response for 100/100 paths (lengths also equal). Path 0 starts '<think>', '\n', 'Okay', ',', ' let'.
**What the tokens are:** 5,306 different tokens. Share by region: control 0.07%, thinking 94.2%, final answer 5.8%. By kind: word 51.0%, punctuation/symbol 22.7%, digit 18.8%, whitespace 6.4%, partial bytes 1.0%, special 0.07%.
Most frequent: ' ' 5.8%, '.' 4.4%, ',' 4.3%, '1' 3.8%, ' the' 3.7%, '0' 3.2%, '2' 2.7%, ' is' 2.5%.
**The 87 'giants' (layers 20/30), the old unverified guess is now checked:** 95.4% sit on punctuation (37.9%), digit (29.9%) or whitespace (27.6%) tokens (all tokens: 22.7/18.8/6.4%), only 4.6% on words; 95.4% are in the thinking region.
Most frequent giant tokens: '.' 29, ' ' 24, '1' 11, '0' 10. But giants are rare even on those tokens (e.g. 29 of the 19,041 uses of '.' = 0.15%), so the token alone does not make a giant.
**Neighbours are mostly the same token (exact 10-NN lists, full 5,120 numbers):**
| Layer | neighbours with the same token kind (chance 0.351) | neighbours that are the SAME token (chance 0.015) | same token, only states whose token is NOT among the 20 most frequent (56% of states) | variance of PC1 / PC2 explained by token kind | by region |
|---|---|---|---|---|---|
| 10 | 0.997 | 0.941 | 0.914 | 0.37 / 0.42 | 0.003 / 0.000 |
| 20 | 0.908 | 0.692 | 0.683 | 0.24 / 0.11 | 0.015 / 0.000 |
| 30 | 0.903 | 0.694 | 0.668 | 0.22 / 0.22 | 0.009 / 0.001 |
| 40 | 0.952 | 0.703 | 0.640 | 0.42 / 0.30 | 0.003 / 0.004 |
READING: at these layers the state is strongly dominated by which token was just processed; the first two PCA directions partly separate token kinds (digits vs words) and the picture's islands are likely made of token types
(the visual impression that thin curves and compact blobs are runs of digits / whitespace is NOT yet measured). This also explains the earlier finding that neighbours are rarely adjacent tokens (0.7-8% within 5 tokens): they are other uses of the same token. Region (thinking / final answer) explains almost nothing of PC1/PC2.
Caveat: same-token neighbours do not mean the context is irrelevant (the remaining 6-36% and the ordering inside a token group may carry context); this was not tested. Consequence for pattern discovery: structure beyond token identity needs token-aware views (e.g. fix one token or one kind and look at what differs).
**Trust (mean log10 rank of the 5 true neighbours, layer 20, lower = better) by token kind:** t-SNE word 1.48, digit 1.46, punctuation 1.64, whitespace 1.77, partial bytes 1.66; UMAP 1.99, 1.93, 2.08, 2.29, 2.16. By region: t-SNE control 1.08, thinking 1.52, final answer 1.71 (UMAP 1.04, 2.01, 2.20). Whitespace and punctuation tokens are drawn less faithfully. Exploratory.


## 14. Loops and repetition (src/loops.py; outputs/loops_summary.json)
Share of a path's tokens inside an 8-token sequence that occurs at least twice in the path (occurrences >= 8 tokens apart; natural repetition counts too): all tokens 0.504. Mean over paths: math-correct 0.299, physics-correct 0.296,
math-incorrect 0.425, physics-incorrect 0.484, math-truncated 0.736, physics-truncated 0.611. The four truncated paths: 43 (math) 0.959, 60 (physics) 0.655, 66 (physics) 0.567, 21 (math) 0.513.
Path 43 (sample 0519, truncated at 16,384): longest repeated run = tokens 3,107 to 16,384 (13,277 tokens), exact loop period 13 tokens (text ' 19? No! 10 + 9 is 19? No! 10 + 9 is'), 1,021 cycles. Paths 21, 60, 66 have no exact period in their last 6,000 tokens.
Drift of the state at the same position of the cycle after m cycles (median over 3,000 start tokens; consecutive tokens in PCA-100 space are 0.514 apart):
| m cycles | PCA-100 distance | UMAP 2D (units of path-43 spread) | t-SNE | PCA 2D |
|---|---|---|---|---|
| 1 | 0.011 | 0.0008 | 0.0038 | 0.0157 |
| 10 | 0.018 | 0.0034 | | |
| 100 | 0.037 | 0.043 | | |
| 700 | 0.086 | 0.594 | | |
(full table in the json). READING: in a loop the state returns almost to the same point and then drifts slowly and steadily, so each cycle position traces a thin curve of about 1,000 dots with the same word and context: this is what thin UMAP curves of identical text are.
Not tested: whether all thin curves in the pictures are loops. A first 'curve-like state' test (all five nearest dots are adjacent tokens) found almost none and was badly designed.


## 15. App speed before and after the fix (layer 20, the longest paths selected; in-app browser; measured with a script)
| Selected paths | before: overlay of one picture | before: strips only | before: one mouse move (3 overlays + strips + overview + text + 3 dot passes) | after: one mouse move | after: sharp line rebuild after zoom/pan (3 pictures, once) |
|---|---|---|---|---|---|
| 0 | 0 ms | 0 ms | ~3 ms + ~21 ms dots | 1.0 ms | 0 ms |
| 1 | 1.3 ms | 0.9 ms | ~3 ms + overlays + 21 ms dots | n/a | n/a |
| 5 | 3.8 ms | 2.6 ms | ~5 ms + 11 ms + 21 ms dots | 0.4 ms | 7 ms |
| 15 | 7.9 ms | 8.8 ms | ~9 ms + 24 ms + 21 ms dots | 0.4 ms | 29 ms |
| 30 | 15.8 ms | 16.3 ms | ~18 ms + 47 ms + 21 ms dots (~87 ms in total) | 0.5 ms | 55 ms |
| 60 | n/a | n/a | n/a | 1.1 ms | 103 ms |
A dot pass of one picture (438,161 dots, 1,348 x 1,348 pixels, GPU synchronised) took 7.1 ms. During zoom/pan with the cached layer the preview costs 0.6 ms per picture at 30 selected paths.


## 16. App speed, corrected and after the second fix (GPU lines). All numbers: canvas / GPU drawing forced to finish, layer 20, longest paths selected
CORRECTION: the numbers in section 15 timed only the JavaScript. The 2D canvas needs much longer to draw the lines (rasterisation):
| Selected paths | 2D canvas, one picture, smoothing 1 (raw) | 2D canvas, one picture, smoothing 21 |
|---|---|---|
| 1 | 361 ms | 24 ms |
| 5 | 1,905 ms | 137 ms |
| 15 | 4,340 ms | 303 ms |
After moving the selected lines and dots to the graphics card (graphics pass of ONE picture, ms; a zoom/pan frame draws 3 pictures):
| Selected paths | 0 | 1 | 5 | 15 | 30 | 60 |
|---|---|---|---|---|---|---|
| smoothing 1 (raw lines, one pass) | 6.1 | 7.1 | 13.9 | 16.6 | 20.2 | 25.5 |
| smoothing 21 (three passes) | 2.3 | 2.5 | 3.2 | 5.2 | 6.4 | 7.9 |
Mouse-move frame with 30 selected paths: 0.3 ms. Changing the smoothing with 30 paths: 46 ms once. (The dot pass alone varied between 2 and 7 ms between runs.)


## 17. Full audit, 20 Nov 2026 (src/audit_all.py -> outputs/audit_all.json; app tests run in the browser pane)
| Part | Checks | Result |
|---|---|---|
| Data files and exports (lists, PCA, layouts, quality files, app exports, token ids/regions/kinds, overview data, documented numbers recomputed) | 48 | 48 pass |
| App: data loading, token text, 6 colour modes, controls, rendering, 4 layers | 23 | 23 pass |
| App: picking, hover, click-to-pin, reading panel, pin/Unpin/Esc, box selection, path list, buttons | 21 (3 retests) | 21 pass |
| App: selected-path lines, smoothing, markers, timeline strips, overview | 14 | 14 pass |
| App: GPU buffers, overview fade (retests), 6 filters, hidden paths, persistence, speed | 15 | 15 pass |
Problems found and fixed: (a) multi-byte characters (≈, ω, ≡, √, ⁴, θ, ∫ ...) shown as the replacement character in 4,532 token positions (1.03%); now whole, joined text equals the stored text for 100/100 paths (before: 43/100); (b) graphics buffers of deselected paths were not freed. Four of the first five failures were flaws in the tests (browsers round synthetic mouse coordinates; one test box was too small). Most common completed characters: ≈ 1,367, ω 154, ≡ 109, √ 94, ⁴ 89, θ 88, ∫ 60, ⁶ 58, ❌ 38.


## 18. Are the remaining features meaningful? Pilots on layer 20 (29 Nov 2026; src/meaning_*.py; outputs/meaning_*_L20.json)
**What the pictures organise across different paths** (10 nearest dots from OTHER paths agreeing with the state; chance in brackets):
| Label | PCA | UMAP | t-SNE | chance |
|---|---|---|---|---|
| token kind | 0.497 | 0.827 | 0.884 | 0.351 |
| same token | 0.036 | 0.332 | 0.445 | 0.015 |
| category (math/physics) | 0.537 | 0.646 | 0.718 | 0.501 |
| repeated 8-token sequence | 0.557 | 0.609 | 0.629 | 0.500 |
| time quarter in path | 0.261 | 0.303 | 0.332 | 0.250 |
| outcome | 0.383 | 0.412 | 0.437 | 0.390 |
**Removing each token's average vector** (layer 20; tokens with >= 20 uses): token identity explains 18.1% of the variance; same-token neighbours 72.3% -> 63.8%; cross-path same category 70.3% -> 69.8%, same outcome 44.2% -> 44.5%, time difference 0.262 -> 0.259; residual PCA flat (first 10 directions 1.1-0.5% each, first 100: 27.3%; category <= 2.3%, outcome <= 3.7%, time |corr| <= 0.21).
**Real step and turning angle:** step mean 1.07, sd 0.159 (15%); token id explains 19.8%, outcome 0.2%, category 0%; turning cosine mean -0.383. Picture vs real (Spearman): step length PCA 0.468 / t-SNE 0.424 / UMAP 0.309; turning cosine 0.422 / 0.305 / 0.262.
**Crossings of smoothed lines (4 paths, 14,708 segments):**
| Smoothing window | crossings per segment (PCA / UMAP / t-SNE) | look like a real meeting (PCA / UMAP / t-SNE) | random segment pairs | segments without crossing |
|---|---|---|---|---|
| 1 (raw) | 427 / 1,293 / 767 | 0.7 / 0.4 / 0.7% | 0.1% | 0 / 0.1 / 0.7% |
| 21 | 6.7 / 37.5 / 14.8 | 6.6 / 3.2 / 6.3% | 0.6% | 9 / 4 / 6% |
| 101 | 0.9 / 4.6 / 1.7 | 32.1 / 27.5 / 39.0% | 3.7% | 53 / 23 / 36% |
**Path groups and topic:** average-linkage clusters unbalanced (k=2: 99+1); adjusted Rand index with category <= 0.21, outcome <= 0.06; lone outlier = path 43 (the looping path); small group 62, 80, 86, 92. Question-text similarity vs path distance Spearman 0.23.
**Path features vs outcome (AUC, 24 incorrect vs 72 correct):** length 0.746, repeated share 0.745, own-path share 0.699, turning cosine 0.659; after removing length and category 0.557 / 0.585 / 0.628 (repeated / own / turning).


## 19. Correction of the crossing result and the false-neighbour check (29 Nov 2026; src/meaning_cross_fair.py, src/meaning_false_neighbours.py)
Section 18 compared crossings of smoothed lines with random segment pairs; that baseline was unfair. Fair baseline = near-misses (close in the picture, not crossing):
| Smoothing window / picture | median real distance: crossing vs near-miss | looks like a real meeting: crossing vs near-miss |
|---|---|---|
| 21 PCA | 0.598 vs 0.602 | 6.8% vs 6.0% |
| 21 UMAP | 0.625 vs 0.630 | 3.0% vs 2.6% |
| 21 t-SNE | 0.596 vs 0.602 | 5.7% vs 6.0% |
| 101 PCA | 0.341 vs 0.347 | 32.7% vs 32.6% |
| 101 UMAP | 0.342 vs 0.346 | 27.0% vs 24.9% |
| 101 t-SNE | 0.310 vs 0.318 | 39.3% vs 37.0% |
=> crossings add nothing beyond 2D proximity; the crossing feature is not built.
**False neighbours on real unsmoothed dots** (layer 20, 3,000 states; rank in the real space of the 5 nearest dots of each state; chance 219,080):
| Picture | median real rank of the 5 nearest dots | within rank 10 | within rank 100 | old direction: median rank of true neighbours |
|---|---|---|---|---|
| PCA | 72,750 | 0.3% | 1.3% | 8,046 |
| UMAP | 386 | 20% | 40% | 65 |
| t-SNE | 11 | 49% | 81% | 15 |
Per-state Spearman between the two directions: 0.50 / 0.73 / 0.74.


## 20. Does the green of the trust colouring mean the dot is safe? (29 Nov 2026; layer 20, 3,000 random states; outputs/meaning_trust_vs_false_closeness_L20.json)
Green = mean log10 rank of the true neighbours <= 1.25 (first quarter of the colour ramp). 'Surrounded by strangers' = median rank of the dot's 5 nearest dots in the real space >= 100.
| Picture | dots green in the app | green dots surrounded by strangers | ...with real rank >= 1,000 | non-green dots surrounded by strangers | Spearman of the two numbers |
|---|---|---|---|---|---|
| PCA | 0.2% (7 dots) | n/a (too few) | n/a | 99.6% | 0.50 |
| UMAP | 27.7% | 15.9% | 8.9% | 80.1% | 0.73 |
| t-SNE | 52.8% | 2.2% | 0.1% | 29.5% | 0.74 |


## 21. False closeness, all layers (29 Nov 2026; src/false_closeness.py, src/export_fc.py; outputs/false_closeness_summary.json)
Median real rank (among 438,161 states) of a dot's 5 nearest dots in the picture; lower is better.

| | L10 | L20 | L30 | L40 |
|---|---|---|---|---|
| PCA | 47,672 | 73,116 | 63,509 | 48,802 |
| UMAP | 21 | 375 | 203 | 103 |
| t-SNE | 8 | 11 | 10 | 12 |

Green dots (kept-close colouring) with strangers close (real rank >= 100): PCA .24/.26/.21/.23, UMAP .068/.151/.138/.115, t-SNE .017/.023/.023/.028. float64 check: <= 4 rank places off on up to 15 of 120 slots (ties).

(This file is extended every time a new result arrives.)
