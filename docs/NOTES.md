# NOTES

Short explanations kept for later (report, viva, presentation). Each note has a section heading, the quoted
text it belongs to, and the explanation (reply). Numbers come from FINDINGS.md / RESULTS.md (layers 10/20/30/40 = L10/L20/L30/L40).
Tags: [V] verified, [G] guess / explanation not tested.

---

## 1. Dimension 731 (why one number matters)

> **Dimension 731.** One of the 5,120 numbers is large in every state at every layer. At layers 20–40 a state's length is essentially this one number (correlation 0.97–0.998).

Dimension 731 is the one number out of 5,120 that is large in every state at every layer. [V]
- It is positive in 100% of states (99.4% at layer 40). [V]
- It holds about 47–66% of a state's squared length (median 66/52/47/55% at L10/20/30/40). [V]
- Correlation between a state's length and |dim 731|: 0.55 / 0.998 / 0.97 / 0.97, so at L20–40 the length IS essentially this number. [V]
- Its share of the variance of the unit-length vectors is small (1.9/0.8/1.5/5.5%), i.e. it is a shared offset, not a source of variation. [V]
- The "massive activation" name for such dimensions comes from outside literature; we did not test it. [G]

---

## 2. Choosing the 100 paths (sampling)

> **Rare paths were deliberately oversampled.** Truncated paths are 1.9% of paths but 9% of tokens, and wrong answers are rare.
>
> **Scheme B (seed 0):**
>
> | Group | Paths | States |
> |---|---|---|
> | math correct | 36 | 120,996 |
> | physics correct | 36 | 89,233 |
> | math incorrect | 12 | 75,358 |
> | physics incorrect | 12 | 87,038 |
> | math truncated | 2 | 32,768 |
> | physics truncated | 2 | 32,768 |
>
> **Total:** 100 paths, **438,161 states** per layer. Runs are repeatable (byte-identical).
> **Final N = 100.** The professor said this is enough. A 1,000-path run would also take about 60 times longer for exact neighbours.

Reply / context:
- Full data is 1,000 paths (132 GiB); with 16 GB RAM we stream one file at a time. [V]
- Strata in the full index (n, mean length): math-correct 466/2,650, math-incorrect 28/7,035, math-truncated 6/16,384, physics-correct 420/3,011, physics-incorrect 67/6,239, physics-truncated 13/16,384. [V]
- Random choice inside each stratum, seed 0. The stratum of each path is stored, so counts can be re-weighted. The app must say the subset is deliberately oversampled (a plain random sample would contain almost no wrong or truncated answers). [V]
- Median length of the 100 paths: 2,725 tokens. All 100 files exist and the length in the file equals the length in the index. [V]
- "Final N = 100" is the user's report of what the professor said (not seen in writing). The earlier plan said "hundreds"; this closes it. [reported]
- "About 60 times longer" is an extrapolation of exact-neighbour cost (cost grows with N squared; 10x paths gives ~100x pairs, and ~60x is the earlier estimate). It was never measured. [G]

---

## 3. The shared offset and why option "a" leaves it

> The shared offset (mostly dim 731) remains

Every state vector has 5,120 numbers. Most numbers differ from state to state, but a few behave almost the same way in every state. The shared offset is that common, nearly constant part, and dimension 731 is where most of it sits.

**An analogy.** Imagine 100 people's positions on a map, but every position is measured from a point 10 km away. All the coordinates carry the same large "10 km" shift. The real differences between people are small next to it. If you compare people by raw coordinates, the shift dominates.

**What we measured** [V]
- Dimension 731 is positive in 100% of states (99.4% at layer 40).
- It holds about 47–66% of a state's squared length (66/52/47/55% at layers 10/20/30/40).
- At layers 20–40 a state's overall length is essentially this one number (correlation 0.97–0.998).
- After making every vector length 1, the average of all vectors is still long: 0.85/0.78/0.73/0.75 at layers 10/20/30/40. If states pointed in unrelated directions, that average would be near 0. So all states lean in the same direction, and dimension 731 carries 85–91% of that average's squared length.

**Why it matters.** Distances and cosines between states are then dominated by this shared lean rather than by what the token or the reasoning is doing. Everything looks more similar than it really is.

**Why "option a" leaves it.** Option a only rescales every vector to length 1. That fixes the length differences, including the giants, but does not subtract the common lean. So the offset "remains".

**What we did instead.** Option zu subtracts the average and divides each dimension by its spread (z-score). That removes the offset and stops dimension 731 from dominating. After this, dimension 731's share of the first principal direction (PC1) is only 0.7–6%. [V]

---

## 4. The preparation options we tried (a, b, c, e, z, zu)

> The problem: giants and dimension 731 would dominate any distance. We tried several recipes:
>
> | Option | What it does | Outcome |
> |---|---|---|
> | a | Make every vector length 1 | The shared offset (mostly dim 731) remains |
> | b | Subtract the mean, then normalise | Odd at layer 40, where PC1 loaded 0.96 on dim 731 |
> | c | Normalise, subtract the mean, renormalise | Good; the first choice |
> | e | Zero out dim 731, then normalise | Similar to c |
> | z | Paper-style per-dimension z-score | Gives giants distances of 692–5,321 if used raw |
> | **zu (chosen)** | Normalise, z-score each dimension (stats without giants), normalise again | **Final** |

Reply / numbers behind each row [V unless marked]:
- **Giants:** 87 states in 38 of the 100 paths, the SAME states at L20 and L30, 97% of their squared length in dim 731, on punctuation/digit/space tokens (95.4%). After normalising they are NOT odd directions: nearly the same point just beyond the normal range.
- **a (normalise only):** removes the giants' length but keeps the common lean (section 3). PC1 share L10/20/30/40: 4.4/4.3/4.5/8.3%.
- **b (centre the raw vectors, then normalise):** PC1 share 5.4/4.4/6.3/16.6%; at L40 PC1 loads 0.96 on dim 731. The audit's "L40 still 16.8% after centring" was a property of this method plus dim 731, not evidence of structure.
- **c (normalise, subtract mean of unit vectors, renormalise):** PC1 5.0/4.5/4.8/7.3%. Divisor ||u-m|| min 0.30/0.43/0.44/0.36, so no blow-up. Centre is stable (200 random half-splits: cosine >= 0.9956). Chosen first on 17 Nov; replaced by zu on 18 Nov. Its files are the fallback.
- **e (zero dim 731, then normalise):** PC1 4.7/4.2/4.1/7.4%; nearly the same neighbours as c (full-pool overlap .97/.96/.96/.91).
- **z (paper-style per-dimension z-score):** the paper standardises per dimension then PCA-50. Raw z (paper-exact, no normalising) puts the giants 692–5,321 (L20) and 96–670 (L30) away from the centre, versus a normal p99 of about 123/106. Giants would inflate dim-731 spread 17x at L20 if counted in the statistics. This was never tested before 18 Nov (an earlier note wrongly said "rejected").
- **zu (chosen 18 Nov):** u = x/||x||; w = (u - mean_u)/std_u per dimension (statistics from non-giant states); result w/||w||. Counting the giants in the statistics changes std by a median of about 0.01%, so that worry is closed.
- Full-pool 10-NN overlap (2,000 questions vs all 438,161 states): c-z .88/.74/.86/.86; a-c .93/.90/.89/.83; z-zu .996/.996/.997/.984.
- Why zu over c: finds more time-adjacent neighbours at L10-30 (within 5 tokens, full space: zu .006/.083/.066/.027 vs c .004/.023/.042/.026). This is a hint only; there is no ground truth. [G for "better"]
- Cost of zu: flatter spectrum (PCA-50 keeps 22–36% instead of 35–46%).
- Not tested: UMAP/t-SNE/metrics on c vs zu directly, "e + centre".
- Consequence: all distances are cosine-like (for unit vectors ||a-b||^2 = 2 - 2cos), a deviation from the paper's plain Euclidean. Must be stated in the report.

---

## 5. PCA directions kept vs true neighbours found

> | Directions kept | Variance kept (L10/20/30/40) | True neighbours found |
> |---|---|---|
> | 50 | .28/.22/.24/.36 | .60/.49/.50/.49 |
> | 100 | .38/.30/.33/.46 | .69/.61/.60/.61 |
> | 200 | .50/.41/.44/.57 | .77/.70/.69/.70 |

### 5a. What qs2 scores (and the formula)

**What we are scoring.** qs2 asks, for each state: "Of its 5 true neighbours, how many are also among its 5 nearest neighbours in the picture?" The score runs from 0 (all kept, good) to 1 (none kept, bad). The true neighbours always come from the exact full 5,120-number comparison.

**Definition (from the paper, as we use it).** For a state x_t:
- U_k = its k nearest neighbours in the original space. We use the exact full 5,120-number space.
- V_k = its k nearest neighbours in the 2D picture.
- k = 5.

qs2(t) = 1 - |V_k ∩ U_k| / k

|V_k ∩ U_k| is the number of states that appear in both lists. The score is 0 when all 5 agree (good) and 1 when none agree (bad).

Example: if 2 of a state's 5 true neighbours are also among its 5 nearest dots in the picture, then qs2 = 1 - 2/5 = 0.6.

Possible values: only 0, 0.2, 0.4, 0.6, 0.8 and 1. In the code the "overlap" is stored as 0..5, and qs2 = 1 - overlap/5.

What the reported numbers are: the mean of qs2 over all 438,161 states. For example, t-SNE at layer 20 has a mean of 0.636. [V]

Our implementation: U_k = first 5 entries of the stored exact lists; V_k from a KD-tree in 2D with the state itself removed; brute-force check on 300 random states: 0 mismatches. [V]

Limits:
- It is a strict exact-set test. A true neighbour that lands in 6th place in the picture counts as lost, the same as one that lands far away. That is why we pair it with the rank measure, which shows how far off the lost neighbours are.
- It saturates at 1: with a lot of noise it stops getting worse (0.95 at 4x noise), while the rank measure keeps changing.

### 5b. The chain behind a picture

5,120 numbers -> PCA shrinks them to 100 -> t-SNE flattens them to 2D.

We lose information at two steps, but qs2 only sees the total loss, so a bad score does not say which step caused it.

### 5c. The ceiling test

To separate the two losses, we scored the 100-number data itself with the same qs2 rule. We took each state's 5 nearest neighbours among the 100-number versions and compared them with the true 5 from the full data. This was done for layer 20.

- The result was **0.38** (0 would mean the shrunken data agrees perfectly with the truth). [V]
- So before any 2D flattening happens, the input already gets only part of the neighbours right.
- No 2D picture made from that input can reliably beat this. A perfect copy of the 100-number data into 2D would still score about 0.38. That number is the ceiling, the best score the picture can reach.
- The same test in rank terms: median rank 3 in the PCA-100 space. [V]

### 5d. What it means for t-SNE's 0.64

At layer 20, t-SNE scored 0.636. Roughly:
- about 0.38 of that comes from the PCA shrinking, which is not t-SNE's fault;
- the remaining about 0.26 comes from squashing 100 numbers into 2D.

This split is only approximate. The two losses do not simply add up. [G]

### 5e. Why it matters

If we had judged t-SNE against neighbours from the 100-number data, it would have looked much better, because the PCA error would be hidden. Judging against the full data keeps the comparison honest, and the ceiling tells you how much of the bad score was unavoidable at that stage. We report this in the write-up so a reader does not blame the projection method for the PCA loss.

**Caveat:** the ceiling was measured on layer 20 only. The other layers' PCA recall (about 60–69% of true neighbours found at 100 directions) suggests they are similar, but the qs2 ceiling test was not repeated there.

---

## 6. PCA fitted on a sample vs on all states

> (the same table as in section 5, and the comparison below)

| | L10 | L20 | L30 | L40 |
|---|---|---|---|---|
| Top-2 directions overlap (1 = identical) | .82 | .51 | .55 | .49 |
| Top-5 | .75 | .73 | .72 | .74 |
| Top-100 | .84 | .82 | .81 | .85 |
| Variance in the first 100 directions, sample fit vs full fit | .389 vs .408 | .297 vs .317 | .322 vs .345 | .488 vs .508 |

Reply [V unless marked]:
- **Top-100 overlap of about 0.82–0.85:** the two fits give mostly the same 100-direction space.
- **The sample fit captures about 95% of what the full fit captures** (it loses about 2 points of the roughly 30–50% kept). It is never higher than the full fit, which is a consistency check.
- **The top-2 directions differ a lot** (L20 overlap only .51; at L40 the second direction matches at .11). My explanation is that the first few directions have nearly equal spread, so which one comes first is unstable and they mix. This is a guess and was not tested. [G]
- Decision (19 Nov, user): KEEP the sample fit (<= 300 non-giant states per path + the 87 giants, every path an equal say). Reasons: the goal is patterns across paths (a full fit lets the 4 truncated 16k-token paths dominate); the subset is already oversampled, so "every state equal" is not the natural population either; 100 columns keep ~95% of what the full fit keeps. The full-fit directions are saved (outputs/pca_fullfit_model_L*.npz) and a re-projection takes about 2 minutes.
- Not measured: how the two plain-PCA 2D pictures differ visually.
