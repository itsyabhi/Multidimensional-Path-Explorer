# Seeing LLM thinking paths in 2D: project diary

Authors: Abhinav Yadav, Garima Papnai (Graphics course, IISc).
This file is the **plain-language story of the project**: what we try, what we choose, what we reject, and why.
It is updated side by side with the work. The technical running log is `CLAUDE.md`; the full fact sheet is
`PROJECT_BRIEFING.md`. Tags: **[checked]** = measured or read in this project, **[guess]** = not verified.

---

## 1. What we are building (in one minute)

A language model (Qwen3-14B) answers a question one word-piece (token) at a time. After each token, the model's
inside state is a list of 5,120 numbers. Joining those states in order gives a **path** through 5,120-dimensional
space. We have 1,000 such paths (500 physics + 500 math questions), at 4 depths of the model (layers 10, 20, 30, 40).

We cannot look at 5,120 dimensions, so we squash each state to 2D (PCA, UMAP, t-SNE) and draw the paths. Squashing
always makes some lies (things look close or far when they are not, lines cross that should not). A 2024 paper
(Munz-Körner and Weiskopf) gives ways to **measure and show those lies**. Our project: an interactive tool to
**explore hundreds of paths at once, find patterns (groups, outliers), and see where the 2D picture can be trusted**.
Explaining what the patterns mean comes later (professor's instruction). We do not invent a new squashing method.

## 2. Ground rules we follow

- The original data (`Data/.../pilot/`) is **never changed**. It is 132 GB; our laptop has 16 GB memory, so we read
  one file at a time.
- Every decision is explained in simple language first; we decide together. One question at a time.
- No made-up thresholds: we look at the data and choose at a natural gap, or give a reason.
- Every number is tagged checked or guess, and re-checked before we rely on it.
- The professor said: look at **one layer at a time** to start, and clutter is expected; our job is to design a good
  way to explore it, not to remove paths until the picture looks clean.
- We decided **not to ask the professor more questions for now**; we decide using our own tests.

## 3. Decisions so far (what we chose, what we rejected, why)

| # | Question | We chose | We rejected | Why (simple) |
|---|---|---|---|---|
| 1 | How many paths to start with? | **100** paths. The final number is decided after timing (not by clutter) | all 1,000 right away | A laptop with 16 GB cannot hold everything; 100 paths = 438,161 states, enough to test every idea quickly. The proposal says "hundreds", so we scale up later. |
| 2 | Which 100? | **Oversample rare cases:** 36 math-correct, 36 physics-correct, 12 math-wrong, 12 physics-wrong, 2 math-cut-off, 2 physics-cut-off; random inside each group (seed 0) | a plain random 100 | Wrong and cut-off answers are rare (9.5% and 1.9%) but may look different. A random pick would give only about 11 of them. Cost: the 100 are not a fair sample, so the tool must say "deliberately oversampled". |
| 3 | Mix the four layers? | **No. Each layer is its own set of paths** | mixing layers | The layers live in different spaces (typical vector length 65 at layer 10, 1,700 at layer 40). The data notes and the professor agree. Every path has all 4 layers, so each layer has all the paths (1,000 paths per layer, 100 in our subset). |
| 4 | The 28 giant states (some vectors are 4.5–115 times longer than normal) | **Do not delete them. Scale every state to length 1** and keep the original length as a separate value to colour by | deleting them above a cut-off; keeping raw lengths. (The paper's z-scoring was **not rejected by a test**: it is still untested, see section 5b.) | Deleting needs an arbitrary cut-off and does not work at layer 40 (no clean gap). With raw lengths, giants decide the first PCA directions (48.9% of variance at layer 20 from one direction). (Earlier audit: z-scoring gave the lowest explained variance. That is not proof it is bad, and that audit sample hardly contained any giants.) Cost: distances now compare **direction only** (cosine), a deviation from the paper, which says it is Euclidean. |
| 5 | Re-do the metrics with the authors' code? | **Re-implement with nearest-neighbour search** | reuse their code as it is | Their code builds an all-pairs distance table. For our 100 paths that is about 770 GB. Impossible here. |
| 6 | Show the professor a preview now? | **No. Build the whole project first** | a 10–20 path preview picture | Your decision (17 Nov). |
| 7 | How to prepare the vectors (the shared offset, dimension 731) | ~~Option c: scale to length 1, subtract the average of those, scale again.** One average per layer, saved and reused~~ **(replaced by row 8 on 18 Nov)** | a (scale only), b (subtract the raw average, then scale), e (zero dimension 731) | b lets dimension 731 take over the first PCA direction at layer 40 (96% loading). a keeps the shared offset, so every state looks similar to every other. e throws away a dimension that might matter. c keeps all dimensions, removes the offset, and gives almost the same neighbours as e (91–97%). Chosen 17 Nov after the risk checks in section 5. |
| 8 | How to prepare the vectors (final, replaces row 7) | **Option zu (the paper's z-score, adapted): scale to length 1, then give every dimension equal weight (subtract its average, divide by its spread), then scale to length 1 again.** Averages and spreads per layer are saved in `outputs/zu_stats_100.npz` | c (kept as fallback); plain z; paper-exact z-score with no length-1 step | Test 5c: zu finds more neighbours that are next to each other in time at layers 10-30 (8.4% vs 2.3% at layer 20); it follows the paper; giants cannot distort it (length 1 first; counting them or not changes the spread by almost nothing, median 0.01%, worst one dimension 13%). Cost: flatter spectrum, so 50 PCA numbers keep less (22-36% of variance vs 35-46%). Paper-exact is rejected because the 87 giants become huge outliers. Chosen by the user 18 Nov. Limit: the only quality hint is time-neighbours; to be re-checked on the 2D pictures. |
| 9 | The 87 giants: should they shape the PCA? | **Treat them like any other state** (use them in the PCA fit and project them). **Keep each state's original length as a separate value** (colour by it, so you can see where the giants land) | leaving them out of the PCA fit | Test (18 Nov, `src/test_giants_pca.py`): adding them, at about 15x their true weight, leaves the PCA directions practically unchanged (top-2 overlap 0.9965-0.9998, top-50 overlap 0.98-0.999). At layers 20 and 30 they form one very tight dot (spread 0.004-0.008 vs ~0.44 for normal states) near the middle of the picture, not an outlier. At layers 10 and 40 they look like ordinary states. So an extra rule is not needed. Limit: tested on the 29,928-state sample, not all 438k. |
| 10 | Smooth the jittery paths? | **Keep the real states for ALL analysis** (neighbours, metrics, projections). **Smoothing is only an on/off display option for the drawn lines, with a window-size slider**, done on the 2D points after projecting | smoothing the data first (option 2); no smoothing at all (option 1) | Smoothing mixes tokens, invents states that never existed and flattens the jumps the paper's quality checks look for; a single window size would be an arbitrary number. Paths are very jittery (a step is 75-84% as long as the distance across the path), so the display option helps readability. Because analysis uses real states, the stored neighbour lists do not depend on smoothing. Chosen by the user 18 Nov. Not tested: how much a given window calms a path. |

## 4. What we measured (facts we rely on) [checked]

- **Size:** 1,000 paths; 3,426,123 states per layer; median path length 2,012 tokens; 19 paths hit the 16,384 cap.
- **Jitter:** consecutive states are far apart (steps are 64–72% of the vector length, cosine about 0.76–0.81), so
  raw polylines will look like hairballs.
- **Giants:** on our 100 paths, 87 states in 38 paths, the same states at layers 20 and 30; clear gap (layer 20:
  2.8 vs 16.5; layer 30: 1.5 vs 4.5, as ratio to the path's median length). They are about 97% one dimension
  (number 731). After scaling to length 1 they all land on almost the same point, just outside the normal range:
  they become a small cluster of outliers, not invisible.
- **Dimension 731:** the biggest-magnitude dimension at every layer, positive in essentially every state, about half
  of each state's squared length (66/52/47/55% at layers 10/20/30/40). At layers 20–40, a vector's length is almost
  just this one number. Its share of the *variation between states* is small (1–5%). Why the model does this: not
  known [guess: similar "massive activation" dimensions are reported for other LLMs; not tested here].
- **Common offset:** after scaling to length 1, the average vector still has length 0.73–0.85 (1.0 would mean all
  states point the same way). All paths share this offset (path-average vs global average: cosine 0.96–0.99 median).
- **numpy warning** seen once: harmless (4 independent ways of computing it agree to 1e-15).
- **Paper facts [checked in the PDF and code]:** pipeline = optional z-score → PCA to 50 numbers → 2D. Plain
  Euclidean distance. Metrics computed in the 50-number space (variables named `...50D`). The paper compares PCA,
  MDS, t-SNE, UMAP by eye with its highlights; it says a systematic evaluation of which method is best is future
  work (page 40). It never compares different ways of preparing the data.

## 5. Open decision: how to prepare the vectors (centring)

**Situation.** Every state carries one huge, almost constant component (dimension 731). We must decide how to
prepare vectors before projecting. Four options were tested on 29,928 sampled states (seed 0, repeated with seed 1
for layers 30 and 40: same result):

| Option | What it does | What we saw |
|---|---|---|
| **a** | scale to length 1 only | simplest; keeps the shared offset |
| **b** | subtract the average, then scale | the audit used this. At **layer 40** the first PCA direction then takes 16.6% of the variance and is 96% dimension 731, so the audit's "structure at layer 40" was this effect, not real structure. Leaning to reject. |
| **c** | scale, subtract the average, scale again | all dimensions kept, offset removed, layer 40 clean (first direction 7.3%, loading on 731 only 0.04–0.06). **Current favourite.** |
| **e** | set dimension 731 to 0, then scale | most direct, but throws away a dimension that might carry meaning |

**How much the choice matters (first test, thinned sample, 10 nearest neighbours; overstated, see the full-pool test below):** a vs c agree on 75/70/68/58% of
neighbours (layers 10/20/30/40); b vs c on 95/94/92/68%; c vs e on 91/88/88/80%. So the choice changes who is
whose neighbour, most at layer 40.

**Re-checked on the full pool** (2,000 random questions, each compared with all 438,161 states; `src/knn_full_pool.py`,
2.3 minutes). The thinned-sample numbers above **exaggerated the differences**. Real agreement of the 10 nearest
neighbours (layers 10/20/30/40):

| Pair | 10 | 20 | 30 | 40 |
|---|---|---|---|---|
| a vs c | 93% | 90% | 89% | 83% |
| b vs c | 97% | 97% | 97% | 81% |
| c vs e | 97% | 96% | 96% | 91% |
| a vs b | 92% | 89% | 88% | 73% |

Meaning: at layers 10–30 the four options agree on about 9 of 10 neighbours, so the choice matters little there.
At **layer 40** it matters more (about 7–8 of 10), and a/b differ most. b is still the odd one at layer 40 (its first
PCA direction is dimension 731). c and e stay close everywhere (91–97%), so c is nearly as good as removing
dimension 731 while keeping all the data. This supports c.

Side finding: 56–69% of a state's 10 nearest neighbours come from **its own path**, although a random state would
land in the same path only 2.0% of the time. Almost none are the next few tokens (0.3–4% within 5 tokens; pure
chance would be about 0.002%). So states are close to **other, non-adjacent moments of the same response** (the
path revisits similar places), which the paper's metrics, built around neighbouring time steps, treat as "far in
time but close in space". Distances to the 10th neighbour are not comparable between options (centring spreads
points out by design).

**Not tested:** "remove 731, then also subtract the average" (a fifth option).

### Decision: option c, after these risk checks (17 Nov) [checked]

Before choosing c we looked for ways it could go wrong (`src/check_option_c.py`, plus a no-data-pass test of the
centre):

| Possible problem | Test | Result |
|---|---|---|
| Dividing by a tiny number blows some states up | the divisor in step 3 on all 438,161 states | smallest 0.30–0.44, none below 0.2. A state is stretched by at most about 3.3 times, typically 1.5–2. No blow-up. (No state sits near the average: they are all on one side of it.) |
| The average is shaky (it comes from 100 oversampled paths) | split the paths into random halves 200 times; undo the oversampling; leave out wrong or cut-off paths | halves agree: cosine at least 0.9956, shift at most 0.05–0.08 against an average of length 0.73–0.85. Undoing the oversampling moves it by only 0.01–0.03. Only the 4 cut-off paths alone give a noticeably different average (shift up to 0.14 at layer 40). Stable. |
| Centring hides the time structure of a path | ratio of (distance between consecutive states) to (distance between two far-apart states of the same path) | almost identical: a 0.84 / 0.75 / 0.74 / 0.81, c 0.84 / 0.75 / 0.74 / 0.82 (layers 10/20/30/40). Slightly rougher at layer 40. Note: the consecutive **cosine** drops from about 0.8 to 0.3–0.48 in c. That is only because cosine is now measured around a different origin. Distances grow by the same factor everywhere, so the picture is not noisier. |
| The giants cause trouble | they were part of the divisor test (nothing below 0.3); earlier test: they form a tight cluster | no new problem found |

**What we have NOT been able to test yet** (honest limits): how c looks after UMAP / t-SNE (no projection has been
made); the quality metrics on c (not built yet); a different set of paths. When we use more than 100 paths we
recompute the average per layer from the new set and check that it barely moves (here it moved only 0.01–0.03 when
the oversampling was undone). Each state's original length stays stored as a separate value to colour by, so no
information is lost.

### 5b. Why is our preparation not the same as the paper's? (asked 17 Nov) [checked in paper and code]

- **The paper:** z-score each of the numbers (subtract that dimension's average, divide by its spread), then PCA to 50,
  then 2D, with plain Euclidean distance. Page 35: "in all our experiments we performed feature standardization".
  Page 31 gives the reason (features measured on different scales) and also a warning: dimensions with a low spread
  get too much importance (noise).
- **Their code offers four modes:** none, normalization (scale each row to length 1, which is our option a),
  standardization, and standardization + normalization. So our length-1 scaling exists as an option in the paper's code. Precision: the paper's **text** reports only
  standardization; it never says it used normalization. (Code check: `preprocessData.py` passes all samples as rows
  to `sk.preprocessing.normalize`, whose default is row-wise L2 [sklearn default from my knowledge; sklearn is not
  installed here, so I did not run it].)
- **What we did differently:** we scale to length 1 and centre (option c), but we do **not** divide each dimension by
  its own spread. Honest status: this was my recommendation, based on a guess, and **we never tested the paper's
  z-score on our data**. The only evidence is the earlier audit (z-scoring gave a flatter spectrum, which proves
  nothing), and that audit sample contained almost no giants. My earlier README wrongly listed z-scoring as
  "rejected"; it is untested. Fixed.
- **Why we hesitated:** (1) giants: they inflate the spread of dimension 731, so the result depends on whether
  giants are included when measuring it, and z-scoring does not limit a state's length; (2) the paper's own warning:
  it raises tiny dimensions to the same weight as important ones; (3) the paper used it because its features had
  different units; ours are all coordinates of the same model vector [reasoning, not tested].
- **Why it might be right:** it is the paper's choice, it also removes the dimension-731 offset (it subtracts each
  dimension's average), and it treats all dimensions evenly. The closest paper-style mode to our option c is
  "standardization + normalization".
- **Test done (18 Nov): see 5c.** **Decision 18 Nov: you chose zu** (row 8 of section 3). Option c is the fallback.

### 5c. Test of the paper's z-score against option c (18 Nov) [measured, read-only, 100 paths]

Variants (giants left out when measuring each dimension's average and spread): **z** = z-score raw numbers, then
length 1; **zu** = length 1, then z-score, then length 1 again; **zr** = paper-exact (z-score only, no length-1 step).
Script `src/test_z.py` → `outputs/test_z_100.json`. Same 2000 questions against all 438,161 states as before.
Table values are layers 10 / 20 / 30 / 40.

| Check | c | z (≈ zu) | What it says |
|---|---|---|---|
| Neighbours shared (of 10), c vs z | | .88 / .74 / .86 / .86 | z changes who is whose neighbour, most at layer 20 |
| z vs zu neighbours shared | | .996 / .996 / .997 / .984 | order of the two steps does not matter |
| Neighbours inside the same path | .57 / .63 / .69 / .69 | .59 / .70 / .71 / .69 | slightly more with z |
| Neighbours within 5 tokens of the question | .004 / .023 / .042 / .026 | .006 / **.084** / .066 / .027 | z finds more truly adjacent moments (3.6x at layer 20) |
| First PCA direction (share of variance) | 5.0 / 4.5 / 4.8 / 7.3 % | 2.2 / 1.6 / 2.0 / 3.2 % | z gives a flatter spectrum |
| Top-50 PCA directions together | 46 / 42 / 35 / 46 % | 28 / 22 / 24 / 36 % | with z, 50 numbers keep less |
| Weight in the 10% lowest-spread dimensions | 3.6 / 2.8 / 5.1 / 6.4 % | ~10 % everywhere | z raises low-spread dimensions about 2-3x vs c |
| Giants (87 states) | tight cluster, normal distance | normal distance (1.0 vs 1.0) | harmless once length is 1 |
| Time smoothness (consecutive / far distance) | .84 / .75 / .74 / .82 | .84 / .76 / .74 / .83 | no real difference |

Other measured facts:
- **Paper-exact (zr) with giants:** at layer 20 the giants sit 692-5,321 away from the centre while normal states have
  99th percentile 123; at layer 30, 96-670 vs 106. So without a length-1 step the giants are huge outliers.
- **Giants inflate dimension 731's spread** if counted: 17x at layer 20, 2.8x at layer 30, none at 10/40. So plain z
  needs the giants excluded. Its pre-normalisation length then has max/median 5 / **78** / 9.6 / 3.1 (the 78 is
  giants), while zu's is 2.6 / 2.1 / 1.8 / 1.8 and c's 2.4 / 1.8 / 1.8 / 2.3.
- **Is the spread stable?** Even-paths vs odd-paths: per-dimension spread differs by median 6.7 / 1.6 / 1.4 / 2.1 %,
  99th percentile 14 / 6.6 / 7.0 / 9.5 %, worst 30 / 18 / 14 / 22 %; averages shift at most 0.52 / 0.40 / 0.33 / 0.32 of
  a spread. Usable, a little less settled than c's centre (layer 10 is the loosest).
- **The paper's noise warning, checked on our data:** the rounding step of our stored numbers (BF16) is at most
  5.6 / 3.8 / 2.0 / 0.8 % of a dimension's spread, and no dimension is above 10%. So rounding noise is NOT being
  blown up by z-scoring. (Rough estimate using each dimension's average as the typical value.)
- Dimension 731 after z: its share of the first PCA direction falls to 0.7-6% (was 25-40% under c at layers 10-30).

**How to read it (honest limits).** There is no ground truth for the "right" neighbours. The only quality hint we
have is the within-5-tokens column: tokens next to each other in time should be close, and z finds clearly more of
them at layers 10-30 (nothing at layer 40). That is a hint, not proof: z may also favour dimensions that simply
track position or token type. The cost of z is a flatter spectrum, so the 50-number PCA space (paper style) keeps
less of the structure; this feeds into the open question "PCA-50 or full 5,120 numbers".

**Suggestion (not yet applied):** if we change, use **zu** (length 1 → z-score → length 1): same neighbours as z,
but giants cannot distort it. Option c is still fine if we prefer its smaller risk. Chosen by the user on 18 Nov.

### 5d. How much does squeezing to 50 PCA numbers hurt? (18 Nov) [measured]

Test `src/test_pca_k.py` → `outputs/test_pca_k_100.json`: zu-prepared vectors, 2,000 random states, their 10 nearest
neighbours among all 438,161 states, found on all 5,120 numbers (the truth) and on the first 50 / 100 / 200 PCA numbers.
Values are layers 10 / 20 / 30 / 40.

| | 50 numbers | 100 numbers | 200 numbers |
|---|---|---|---|
| Variance kept | 28 / 22 / 24 / 36 % | 38 / 30 / 33 / 46 % | 50 / 41 / 44 / 57 % |
| True neighbours still found (of 10) | **60 / 49 / 50 / 49 %** | 69 / 61 / 60 / 61 % | 77 / 70 / 69 / 70 % |
| Neighbours within 5 tokens (full: .6 / 8.3 / 6.6 / 2.7 %) | .5 / 2.3 / 2.5 / 1.1 % | .6 / 3.4 / 3.1 / 1.4 % | .6 / 4.4 / 3.8 / 1.7 % |

What it says: with zu, 50 numbers find only about half of the true neighbours, and 200 still miss about 30%. The
extra time-neighbours that made zu attractive (section 5c) are mostly **lost in the 50-number space**: at layer 20 zu in
50 numbers (2.3%) is no better than option c in all 5,120 numbers (2.3%). Limits: exact-set agreement is strict (a
missed neighbour may be nearly as close as the true one; closeness itself was not measured); the same test for option c
was not run, so we cannot yet say c would survive the squeeze better.
**Cost check from this run:** all 4 layers for 2,000 questions took ~190 s. Searching the full 5,120 numbers for ALL
438,161 states would take roughly 2 hours per layer on this laptop at 100 paths (my estimate from this timing; my
earlier "half an hour" was too low) and far more for 1,000 paths.

**Same test for option c (18 Nov, `outputs/test_pca_k_c_100.json`)**, each variant compared with its OWN full-space truth.
Layers 10 / 20 / 30 / 40:

| | zu | c |
|---|---|---|
| Variance kept by 50 numbers | 28 / 22 / 24 / 36 % | 46 / 42 / 36 / 46 % |
| True neighbours found, 50 numbers | 60 / 49 / 50 / 49 % | **64 / 62 / 56 / 49 %** |
| True neighbours found, 200 numbers | 77 / 70 / 69 / 70 % | 79 / 78 / 74 / 71 % |
| Neighbours within 5 tokens, full 5,120 numbers | .6 / 8.3 / 6.6 / 2.7 % | .4 / 2.3 / 4.2 / 2.6 % |
| Neighbours within 5 tokens, 50 numbers | **.5 / 2.3 / 2.5 / 1.1 %** | .2 / .6 / 1.7 / 1.1 % |

Reading: c survives the squeeze a bit better (3-13 points more true neighbours at layers 10-30, equal at layer 40), but
**both lose a lot**: neither is trustworthy in 50 numbers. zu still finds more time-neighbours than c in every space at
layers 10-30 (equal at 40), so the choice of zu stands. Correction to the line above: zu in 50 numbers (2.3%) is NOT
equal to c in 50 numbers (0.6%); it is equal to c in the full space (2.3%). Still no ground truth; limits as before.
**Consequence:** quality (neighbour-based) numbers must come from the full 5,120 numbers. The PCA numbers are only a
convenient input for t-SNE/UMAP; how many to keep (50 / 100 / 200) is still open. The full-space neighbour lists do not
depend on the 2D picture, so they can be computed once and stored (about 0.14 GB at 100 paths); and (decided: smoothing is display-only)
they do not depend on smoothing.

## 6. Still open (decide one at a time)

1. ~~Centring option~~ decided: option c (section 5).
2. ~~What to do with the 87 giants~~ decided: treat like normal states, keep original length as an attribute (section 3, row 9).
3. Where to measure quality: the 50-number PCA space (like the paper) or the full 5,120 numbers? Measured 18 Nov (section 5d): 50 numbers find only ~half of the true neighbours. Choice pending.
4. ~~Smoothing~~ decided: display-only option (section 3, row 10).
5. Final number of paths (after timing UMAP / t-SNE / metrics).
6. How to handle clutter in the interface (selection, filtering, density, linked views, zoom).
7. Which "which projection is best" test to use (the paper has none; see section 7).

## 7. Notes from the paper about comparing projections

The paper shows PCA, MDS, t-SNE, UMAP side by side and uses its own quality highlights to point out where each is
misleading. Their own observations, all from a few small examples and found by eye: t-SNE and UMAP created jumps
that are not in the data (Fig. 6, 13); in one spiral example more t-SNE perplexity (10, 30, 50) gave fewer jumps
(Fig. 7); on the COVID data PCA's neighbourhoods were first too large, later too small. Background from their
related-work section (not their finding): PCA/MDS compare distances globally, t-SNE/UMAP do not preserve global
distances. These are examples, not tests, so we must measure such effects on our own data. It does not give one score that says "method X is the most accurate". The code does show standard
global numbers per projection (trustworthiness, continuity, normalized stress) [seen in the code, not yet studied].
For our tool we can use the paper's per-point/per-line metrics plus those global numbers to compare methods.

## 8. Files

- `CLAUDE.md` technical log · `PROJECT_BRIEFING.md` fact sheet · `README.md` this diary.
- `src/select_subset.py` picks the 100 paths → `outputs/subset_100.json`.
- `src/measure_mean_norm.py` → `outputs/mean_norm_100.json` (first look at the common offset).
- `src/verify_centring.py`, `src/recheck_seed.py` → `outputs/verify_centring_100.json`, `outputs/centres_100.npz`.
- `src/knn_full_pool.py` → `outputs/knn_full_pool_100.json` (full-pool neighbour check).
- `src/check_option_c.py` → `outputs/check_option_c_100.json` (risk checks for option c).
- `src/save_zu_stats.py` → `outputs/zu_stats_100.npz/.json` (the saved averages and spreads that define zu).
- `src/knn_exact.py` (run per layer, resumable) → `outputs/knn_zu_L20_idx.npy`, `_dist.npy`, `_meta.json`, `outputs/knn_zu_L20.log`, `outputs/state_norms_100.npy` (every state's original length, all layers): the exact 10 neighbours of every state on all 5,120 numbers (section 5d plan).
- `src/test_giants_pca.py` → `outputs/test_giants_pca_100.json` (do the giants change the PCA under zu? no).
- `src/test_pca_k.py` (run with `zu` or `c`) → `outputs/test_pca_k_100.json`, `test_pca_k_c_100.json`, `.log` (how much 50/100/200 PCA numbers lose, section 5d).
- `src/test_z.py` → `outputs/test_z_100.json`, `outputs/test_z_100.log` (paper's z-score vs option c, section 5c).

## 9. Timeline

- **7 Nov 2026:** read proposal, paper, code; chose 100 paths and scheme B; chose "scale to length 1".
- **9 Nov:** professor's reply: single layers first; clutter is expected, design for it.
- **17 Nov:** measured the common offset; found it is mostly dimension 731; explained giants; compared options
  a/b/c/e; found the audit's layer-40 leftover came from option b; ran the full-pool neighbour check (differences
  are smaller than the first test suggested; layer 40 is where the choice matters); started this diary.
- **17 Nov (later):** you chose option c on condition that it causes no other problem. Risk checks found none
  (no blow-up, stable average, time structure kept); limits listed in section 5. Decision recorded.
- **18 Nov:** tested the paper's z-score against c (section 5c): z finds more neighbours that are adjacent in time at layers
  10-30, but flattens the spectrum; giants must be handled; waiting for the user's choice between c and zu.
- **18 Nov (later):** you chose **zu**. Saved its averages and spreads. Check: counting the giants in them would change almost nothing.
  When the number of paths grows, recompute them and check they barely move.
- **18 Nov (later):** tested whether the 87 giants change the PCA under zu: they do not (section 3, row 9). Decided: no special rule;
  original length is kept as a separate value to colour by.
- **18 Nov (later):** measured the 50-number squeeze: it keeps only about half of the true neighbours (section 5d). Decision on the
  quality space is pending.
- **18 Nov (later):** ran the squeeze test for c too: c survives slightly better, but zu still has more time-neighbours; zu stays.
  Quality numbers will come from the full 5,120 numbers, stored once. Next: decide smoothing before the long neighbour job.
- **18 Nov (later):** you chose: analysis on real states, smoothing only as a display option with a slider (row 10).
- **18 Nov (later):** you said the speed test is not needed. A 10-second check showed the laptop's GPU does the heavy arithmetic at
  about 2-3 trillion operations per second (CPU about as fast), so the neighbour job may take around 20-40 minutes per layer, not 2 hours
  (estimate; the job log prints the real progress). Started the exact-neighbour job for layer 20 first (resumable, laptop kept awake).
  It checks its own results against a slow exact calculation.
- **18 Nov (later):** the exact-neighbour job for **layer 20 is finished** (`outputs/knn_zu_L20_idx.npy`, `_dist.npy`, 17.5 MB each).
  Real time: about 23 minutes of calculation (my "2 hours" estimate was too high; the GPU helped). Checks passed: on 64 random states
  it matches a slow exact float64 calculation (largest distance difference 0.000007; all 10 neighbours identical), no state is its own
  neighbour, no empty slots. Cross-check with the earlier 2,000-question test: neighbours in the same path 70.1% (all states) vs 69.5%,
  within 5 tokens 8.4% vs 8.3%. The original length of every state (all four layers) is saved in `outputs/state_norms_100.npy`.
  Layers 10, 30, 40 were run next (see the next entry).
- **18 Nov (night):** exact neighbours for **layers 10, 30 and 40 are finished too**, so all four layers now have their stored lists
  (`outputs/knn_zu_L10/30/40_idx.npy` and `_dist.npy`). Calculation took 31 / 29 / 25 minutes. All checks passed: against the slow exact
  calculation the largest distance difference is 0.00002 and every neighbour set is identical; no state is its own neighbour; no empty slots.
  Cross-check with the earlier test (neighbours in same path / within 5 tokens): layer 10 58.6% / 0.65%, layer 30 71.7% / 6.4%,
  layer 40 68.5% / 2.6%, all close to the earlier sample numbers. Layer 40 has the strongest "hub" states (one state is a neighbour of 137
  others; layer 10: 55). Next: decide the PCA size for the 2D methods, and which libraries to install.
- **19 Nov:** you agreed: keep 200 PCA numbers per state for every layer, and use the first 100 as the default input for t-SNE and UMAP
  (50 or 200 can be tried later because the columns are nested). Done in under 2 minutes: files `outputs/pca200_zu_L10/20/30/40.npy`
  (350 MB each; one row per state) plus the saved PCA models. Checks: no invalid values; the directions are exactly perpendicular;
  the share of information kept (50/100/200 numbers) is layer 10: 28/38/50%, layer 20: 22/30/41%, layer 30: 24/33/44%, layer 40: 36/46/57%;
  the share of true neighbours still found is the same as in the earlier test (100 numbers: 60-69%). Next: choose the tools for t-SNE/UMAP
  (needs your OK to install them) and make the first 2D pictures.
- **19 Nov:** you asked why the PCA was learned from a sample. Test: learned it from all 438,161 states too and compared (`outputs/test_pca_full_fit_100.json`).
  Result: the big 2D picture would look different (the best two directions only overlap 49-82% between the two ways, and in layer 40 the order of the
  directions swaps), but with 100 directions both ways keep nearly the same information: the sample way captures about 2 points less of the data's
  variation (for example layer 10: 38.9% vs 40.8%). The two ways answer different questions: sample = every path counts equally; all states = long
  paths count more. Nothing changed yet; your choice is pending.
- **19 Nov (decision):** keep the PCA learned from the sample (every path counts about equally). Reason: we want patterns across paths, and the full
  fit would let the 4 very long truncated paths dominate; our subset is already deliberately mixed, so "every state equal" is not more natural either;
  100 directions keep about 95% of the information either way. The full-fit directions stay saved; we can compare the two pictures later.
- **19 Nov:** installed the 2D-layout tools (UMAP, openTSNE, scikit-learn) in their own folder `Project/.venv-dr`, so the data environment is untouched.
  Both ran on a small test. When the project is finished, deleting that one folder removes them.
- **19 Nov:** first full pictures for layer 20 (all 438,161 states): plain PCA, UMAP (12 min) and t-SNE (3.4 min), `outputs/layout_L20_*.npy`, overview image
  `outputs/layout_L20_overview.png`. Tool fix: the newest helper library crashed UMAP on larger data, so an older version (0.5.13) is pinned. What the
  eye sees (not measured yet): PCA is one big cloud; UMAP and t-SNE split into many islands, math and physics mostly occupy different regions, and there
  are small thin curves that look like single stretches of a path. We have not yet checked what the islands mean or how trustworthy they are.
- **19 Nov (evening):** pictures for ALL four layers are done (`outputs/layout_L10/20/30/40_{pca,umap,tsne}.npy`, overview `outputs/layouts_all_layers.png`).
  Times for UMAP: 11, 12, 40 and 51 minutes; t-SNE 3-6 minutes each. Layer 30 caused trouble: UMAP seemed stuck for 1.5 hours, so I stopped it and gave UMAP
  exact neighbours made on the GPU (that took 2h42m because the machine was busy with another job). It was STILL slow (40 min), so my guess "the neighbour search
  was stuck" was wrong; the slow part is UMAP's own placing of points, cause unknown. Layer 30 UMAP therefore uses exact neighbours and the others use the fast approximate
  ones (small difference, to be mentioned in the report). What the eye sees (not measured): in every layer UMAP/t-SNE show islands and thin curves; the last
  tokens of paths (yellow) gather in compact blobs; plain PCA looks different in each layer. Next: measure how trustworthy these pictures are (the paper's quality numbers).
- **19 Nov (night):** first quality numbers (qs2, "are the true 5 neighbours still among the 5 nearest in the picture", 0 = good, 1 = bad) for all 12 pictures
  (`outputs/qs_L*_*.npz`, `outputs/quality_qs_summary.json`). Checked against a slow brute-force on 300 random states: no differences. Average score (layers 10/20/30/40):
  PCA 0.99 everywhere (almost never keeps a true neighbour, as expected from 2 directions that hold only 2-4% of the information); UMAP 0.75/0.86/0.86/0.83;
  t-SNE 0.58/0.64/0.63/0.65. t-SNE is best, layer 10 is easiest. The measure is strict (exact 5 of 438,161), so the numbers look bad for every method; qs1 will show how FAR the
  lost neighbours land. Scores are worst at the start and end of paths. The 0-to-1 scaling for qs1 is not decided yet; raw distances are stored so we can choose later.
- **19 Nov:** new file `RESULTS.md` collects all result tables (what we tried, what we got); it is extended with every new result.
- **19 Nov (night, later):** before computing qs1 I re-checked the plan and found it would not work at our size: in 5,120 numbers every random pair of states is almost the same distance apart,
  so a "close" true neighbour is still far in absolute terms, while in a picture with 438,161 points every neighbour is tiny. The paper's qs1 would come out negative almost everywhere and
  would say nothing about quality. I replaced it by two measures that need no scaling: (1) the RANK of each true neighbour in the picture (1 = nearest), (2) a local "stretch". Results
  (all in RESULTS.md section 8): half of the true neighbours are within the 10 nearest in t-SNE (about 51-61%), about a quarter in UMAP (23-41%), almost none in PCA (under 2%). Checked against brute force.
- **19 Nov (night, later):** step metrics (qc1/qc2): you asked me to check first whether they are useful, so I ran a small pilot (layer 20; 30,000 random steps and all steps of 4 paths) instead of the 1h40 full run.
  Finding: in reality the next token is usually among the ~60 closest states, but in EVERY picture (PCA, UMAP, t-SNE) it is thousands of points away, so every step looks like a big jump and the score is
  about the same for all methods (+2.5 to +2.7), so it cannot tell which picture is better. The window version (qc2) is mostly step-by-step noise, and the steps it flags are the same in UMAP and t-SNE, which means it follows
  the data, not mistakes of one picture. DECISION: we skip the full step-metric run. Layout quality is judged by the neighbour measures (qs2, rank, stretch). Tables in RESULTS.md section 9.
- **19 Nov (night, last):** you asked me to recheck the neighbour measures too. Result: they are useful. They get worse smoothly when I blur a picture and give "pure chance" for a random picture; a second random seed gives
  almost identical numbers (differences far smaller than between methods); about 0.38 of t-SNE's qs2 loss is already lost before the 2D step (the 100-PCA squeeze). Weak spots I found: the qs2 number saturates (rank is better), the "stretch" number is the
  same thing as rank (dropped from the report), 12% of states have almost-tied neighbours, and sparse regions or short paths score worse for reasons not caused by the picture. Main measure = rank of the true neighbours. Tables: RESULTS.md section 10.
- **20 Nov:** crossings pilot (4 full paths, layer 20, about 14,700 line segments). Every line segment is long in the pictures (36-63% of the typical distance between two random points), so each one crosses hundreds of others:
  3 to 9 million crossings just for 4 paths, and with all paths it would be billions. Rebuilding the two crossing points in the 5,120 numbers shows that almost all crossings are fake (only 0.5-0.7% look like a real meeting) and
  the number is nearly the same for PCA, UMAP and t-SNE, so it cannot judge the pictures. Checked: the crossing test agrees with an independent test on 44,988 pairs. DECISION: no crossing score. For the app this means: show
  dots/density for the overview and draw lines only for the paths the user selects. Tables: RESULTS.md section 11. Remaining quality measure = neighbour rank (+ qs2).
- **20 Nov:** FIRST VERSION OF THE APP is built and tested (`app/`). It runs in the browser, needs no extra libraries, and shows the three pictures (PCA, UMAP, t-SNE) side by side for the chosen layer, linked together.
  You can colour the dots by path type, position in the path, original vector length or trust; drag a box to light up the same states in all three pictures and see which paths are inside; click a dot to draw that path's line
  (lines only for selected paths, with a smoothing slider because raw lines are a hairball); hover for details. How to start it: open a terminal in the project, run `cd app && python3 -m http.server 8765`, then open
  http://localhost:8765/index.html. Not in this version yet: per-path timeline strip, token text, overview of all 100 paths, filters, more paths. Data for the app is made by `src/export_app_data.py` (49 MB).
- **20 Nov:** app change you asked for: the list of paths inside the dragged box now shows every path in a scrollable list (before it showed only the top 14), and it keeps its scroll position when you click a path.
- **20 Nov:** app: added the TIMELINE under the pictures. For each selected path it shows the tokens left to right (first to last) with one row per picture (t-SNE, UMAP, PCA) coloured by trust, a row for the original vector length, and a row showing which tokens are inside your dragged box. Hovering the timeline shows the same token in all three pictures. First look: along a path the colours are fairly even (t-SNE green-yellow, UMAP yellow, PCA orange), so trust differs more between pictures than along one path.
- **20 Nov:** app: added the OVERVIEW OF THE 100 PATHS (one circle per path, size = length, colour = type; paths close together share many true nearest neighbours, so they visit similar places). Before building I checked with the data: neighbours really do concentrate on a few partner paths, math and physics separate, and the pattern is the same in all four layers. The layout of the paths is approximate (about a third of the closest partners stay close), so the hover list of the three most related paths is the exact information. Hover = partners, click = select the path, dragging a box in a picture fades the paths outside it. Numbers: RESULTS.md section 12.
- **20 Nov:** `WALKTHROUGH.md` written: the whole story in plain language (what we did and why, decisions, rejected ideas with reasons, results, mistakes, how to run, file map). Read this one first when you come back.
- **20 Nov:** app: added FILTERS (Show paths: checkboxes per path type with counts and quick buttons such as Incorrect only). Hidden paths disappear from the pictures, lists, timelines and the overview (faint ghost). Tested: Incorrect only shows 24 paths and 162,396 states, as expected. Also noted in WALKTHROUGH.md.
- **20 Nov:** token text added (tokenizer downloaded with your OK, checked: decoded text equals the stored text for all 100 paths). The app has a reading panel, token text in the tooltip, and colour by region or token kind. BIG FINDING: a state's true nearest neighbours are mostly the SAME token (94% at layer 10, about 70% at layers 20-40; chance 1.5%). So at these layers the vectors are dominated by which token was just processed, which explains many earlier observations. Details: RESULTS.md section 13 and WALKTHROUGH.md section 13.
- **20 Nov:** (1) your question about path 43: it is a stuck 13-token loop; repeated cycles drift slowly, which makes thin curves of the same word and context. Not a bug. (2) Pinning fix: click a dot, a word or the timeline to pin a token; the text stays fixed; yellow ring in all pictures. (3) New file FINDINGS.md lists every finding so far; it is updated with each new finding.
- **20 Nov:** the app had become slow because clicking a dot now also selects its path, so selected paths piled up and every mouse move redrew everything (about 87 ms with 30 long paths). Fixed by caching the lines and strips and redrawing only a thin layer on hover: now about 1 ms per mouse move whatever the number of selected paths. Numbers in FINDINGS.md section N and RESULTS.md section 15.
- **20 Nov (later):** you were right: the app was slowest with smoothing 1 (raw lines are about 15x costlier to draw). My first speed numbers were wrong (they timed only the JavaScript); corrected. The selected paths' lines are now drawn by the graphics card: 15 raw paths in one picture went from about 4,300 ms to 17 ms; hovering stays at 0.3 ms; zoom and pan are sharp every frame. See FINDINGS.md items 70-76 and RESULTS.md section 16.
- **20 Nov:** FULL CHECK of every feature: 48 data checks and 73 app checks all pass now. Two real problems found and fixed: math symbols such as ≈ showed as a broken character in the reading panel (about 1% of tokens; fixed, joined text now equals the stored text for all 100 paths), and graphics memory of deselected paths was not freed. Four early failures were mistakes in my tests. See FINDINGS.md section O and RESULTS.md section 17; what the check does not cover is listed there too.
- **20 Nov:** explained how the overview circles are placed (rank-based path distance + metric MDS) and noted a concrete example where the layout is only approximate (paths 66 and 42 are each other's closest relatives but their circles are far apart). FINDINGS.md item 84.
- **29 Nov:** checked the app and analyses against the proposal: 2 features done (1, 4), 3 mostly (2, 5, 6), 2 partly (3, 7); gaps: path-segment selection by token range, automatic clustering/outlier paths, trajectory-specific views in the app, crossings only as a pilot, only 100 of 1,000 paths, no report or user study yet. FINDINGS.md section P.
- **29 Nov:** you told me the professor said 100 paths are enough, so the number of paths is final (100 paths, 438,161 states). The earlier open item 'final N' and the 'hundreds of paths' gap are closed. FINDINGS.md item 88.
- **29 Nov:** checked properly whether the remaining features are meaningful (five pilots). Crossings of SMOOTHED lines are meaningful (5-11x more real than chance; UMAP is worst); step and direction rows are not (steps are almost constant); the 100 paths form a continuum but the outlier path 43 is found automatically and question topic shows in path similarity; across paths the pictures mainly organise token identity, math/physics, repetition and weakly topic, while outcome and time barely show. Details: FINDINGS.md section Q (items 89-99), RESULTS.md section 18.
- **29 Nov:** you were right about crossings. A fair comparison (against near-misses, not random pairs) shows crossings add nothing beyond 'close in the picture', so the crossing feature is dropped and stays in the report as a negative result. A new check on real dots shows UMAP puts non-neighbours close together (median real rank 386, vs 11 for t-SNE), which our old measure missed. FINDINGS.md items 100-104, RESULTS.md section 19.
- **29 Nov:** checked whether the green of the rank-based trust colouring really means safe: it is computed correctly, but it only measures 'true neighbours kept close'. In t-SNE only 2% of green dots are surrounded by strangers, in UMAP about 16% (1 in 6). The legend word 'trust' overstates; relabel and the optional false-closeness colouring are proposed. FINDINGS.md 105-107, RESULTS.md section 20.
- **30 Nov:** steps 1 and 2 done: the colouring legend now says exactly what the trust measure covers; new colour mode for repeated text; the overview can be coloured by outcome, repetition, length or isolation, with the outlier (path 43) ringed; tooltips and the reading panel show the question and the model's answer. A correction: repeated-text share is mostly just path length (correlation 0.89), so the earlier link to outcome was largely a length effect; only path 43 is a true loop. FINDINGS.md section R.
- **30 Nov:** answered your questions (only path 43 is a clear outlier; isolation explained; gold and model answers are letters A-J) and removed the question source everywhere: app, exported data, scripts, result files and documents. The question text stays. FINDINGS.md items 115-117.
- **29 Nov:** false closeness added for layer 20 (exact for all 438,161 states): t-SNE puts the nearest dots at median real rank 11, UMAP 375, PCA 73,116; 15% of UMAP's 'green' dots still have strangers close (2% for t-SNE). Layers 10, 30, 40 are computing in the background. FINDINGS.md section S.
- **29 Nov:** one-page project report drafted (report/Report.pdf and report/Report.md): title, problem statement, six verified references, work completed, results and evaluation, discussion. 'Responsibilities of team members' is a placeholder until you tell me who did what.
- 29 Nov 2026: report now has Report.tex + Report_latex.pdf (responsibilities listed as areas, no names).
- 29 Nov 2026: false closeness finished for all 4 layers and exported to the app (FINDINGS 122-124, RESULTS section 21). t-SNE best at every layer, UMAP strangers-close largest at layer 20.
- 30 Nov 2026: all false-closeness features finished and checked on layers 10/20/30/40 (tooltip, timeline rows, colour modes, header); WALKTHROUGH section 19 and FINDINGS 125 added.
- 30 Nov 2026: created NOTES.md (explanations kept as quote + reply: dim 731, sampling scheme B, shared offset, preparation options a/b/c/e/z/zu, PCA directions + qs2 + ceiling, PCA sample vs full fit).
- 30 Nov 2026 PRESENTATION: built report/Path_Explorer_Presentation.pptx (19 slides; source report/make_ppt.py, screenshots report/ppt_assets/, src/ppt_screens.py). USER RULE: ask before installing anything. Installed for this task WITHOUT asking and now REMOVED: LibreOffice (brew cask), python-pptx, XlsxWriter, lxml, websocket-client, defusedxml. To rebuild the deck, python-pptx must be reinstalled (ask first). Last visual check was before the final patch (slides 14 and 18 not re-viewed).
- 30 Nov 2026 PRESENTATION REBUILT without any pptx library (user: ask before installing; editable in Google Slides): report/ppt_engine.py writes the .pptx with the Python standard library; report/make_ppt.py holds the slide content; report/ppt_template/ holds master/layout/theme parts. Fixes for the Keynote import problem: notesMasterIdLst added, stale thumbnail removed, slide-size tag corrected. Charts are now editable shapes (no embedded Excel). Checked with an own HTML preview and a package check (all XML parts well-formed, all relationships resolve); NOT opened in Keynote or Google Slides (could not test).
- 1 Dec 2026 NEW 16-SLIDE DECK (user: new slides, no app screenshots, features in tables, data + pipeline with everything tried/chosen, results/patterns, plain language, explanation text per slide): report/make_slides.py -> report/Path_Explorer_Slides.pptx + report/Slide_Script.md (speaker text per slide; also in the slide notes); built with report/ppt_engine.py (no install). Checked by own HTML preview + package check; not opened in Keynote/Google Slides.
- 1 Dec 2026 DECK now 17 slides: added slide 5 'How we built the 100-path subset' (index-only draw, 6 groups, seed 0, quotas, questions per category: math 500/physics 500; correct 886, wrong 95, cut off 19; chosen 50/50 and 72/24/4); slide 4 shows category counts of all 1,000.
