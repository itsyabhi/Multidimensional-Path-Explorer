# WALKTHROUGH: everything we did, and why (plain language)

Written 20 Nov 2026 so you can re-read the whole story later. Numbers are the verified ones from our own runs (details and sources: `RESULTS.md`; day-by-day log: `CLAUDE.md`; diary: `README.md`).
Anything marked GUESS was not tested.

---

## 1. What the project is

- **Goal.** An interactive tool to look at many long paths of an LLM's internal state in 2D and find patterns (groups, outliers). Interpreting what a pattern means comes later (the professor's advice).
- **The data.** Qwen3-14B answered 1,000 questions (500 physics, 500 math, MMLU-Pro). For every generated token we saved the model's internal vector (5,120 numbers) at four layers (10, 20, 30, 40). One question = one **path** (a chain of tokens). Total 3,426,123 tokens. Each layer is analysed separately (professor: "focus on single layers first").
- **Reference paper.** Munz-Körner & Weiskopf (2024), a method to judge how trustworthy a 2D picture of a time series is. We use its ideas but had to change them because our data is ~400x bigger than theirs.
- **Working rules you set.** Explain in simple language first; one question at a time; no arbitrary thresholds; always recheck; mark verified vs guessed; keep every result table (`RESULTS.md`); keep a diary (`README.md`); "if it does not come correct we will discuss and change the approach".

## 2. The development subset

- Reading all 132 GB is slow and the laptop has 16 GB RAM, so we develop on **100 paths = 438,161 tokens** (we call a token's vector a **state**).
- Chosen with **sampling scheme B** (seed 0): the rare path types are over-sampled so they are visible: math-correct 36, physics-correct 36, math-incorrect 12, physics-incorrect 12, math-truncated 2, physics-truncated 2. So group sizes in the app are NOT natural proportions.
- Everything is designed so that N can grow later; the final N was not decided (we showed layouts on all 438k states take minutes, so size is not the problem).

## 3. Cleaning the vectors (why and what)

1. **The "giants".** 87 states (in 38 paths) at layers 20 and 30 have a vector 5 to 100 times longer than normal. A clear gap separates them (L20: next-largest 2.8x the path median vs 16.5x for giants). Most of their length is in one dimension, **dimension 731**, which is large and positive in almost every state at every layer (a shared offset). After making every vector length 1, giants are just a tight cluster of ordinary-looking points.
2. **Why not just delete them / z-score only?** We tested several preparations of the vectors by asking: "who are each state's 10 nearest neighbours?" and comparing preparations. Variants: a (make length 1), b (centre, then length 1), c (length 1, subtract mean, length 1), z (per-dimension z-score then length 1), zu, e (zero dim 731). The paper z-scores, so we tested that too (our earlier note "rejected" was wrong; it had never been tested).
3. **Chosen: zu** = (1) make every vector length 1, (2) for each of the 5,120 numbers subtract its mean and divide by its spread (measured without the giants), (3) make length 1 again. Reasons: follows the paper, and it finds more time-adjacent states as neighbours at layers 10-30 (only a hint, no ground truth). Cost: the information is spread over more directions (PCA-50 keeps only 22-36%). Option c is kept as fallback.
4. **Giants get no special rule** (tested: top-2 PCA directions with and without them overlap .9965-.9998). We keep every state's original length as a separate value you can colour by ("original vector length").
5. Consequence to remember: all distances are now cosine-like (a deviation from the paper's plain Euclidean distance).

## 4. How many numbers do the 2D methods get? (PCA squeeze)

- t-SNE/UMAP cannot run on 5,120 numbers x 438k states comfortably, so the vectors are first squeezed by PCA. Tested how many true neighbours (from all 5,120 numbers) survive: 50 numbers (paper) 49-60%, 100 numbers 60-69%, 200 numbers 69-77%.
- **Decision:** store 200 PCA columns per layer; use the **first 100** as input for t-SNE/UMAP (the columns are nested, so 50 or 200 can be tried later).
- **PCA fitted on a sample** (<= 300 states per path + the 87 giants) so every path has a similar say. We also fitted on ALL states and compared: the first two directions differ clearly (overlap 49-82%) but 100 directions keep ~95% of the same information. Kept the sample fit (the full-fit directions are saved).

## 5. Exact neighbour lists (the backbone of all quality numbers)

- For every state, its **10 true nearest neighbours in the full 5,120 numbers** were computed exactly on the laptop's GPU for all four layers (~25-31 minutes each) and checked against a slow float64 brute force (0 differences). Files: `outputs/knn_zu_L{10,20,30,40}_{idx,dist}.npy`.
- They are independent of any picture, so every picture can be judged against the same truth. Notes: 59-72% of a state's neighbours come from its own path; only 0.7-8% are within 5 tokens (neighbours are similar moments, not adjacent tokens).

## 6. Smoothing

- Paths are jittery (consecutive states are 75-84% as far apart as unrelated ones). **Decision:** smoothing is display-only (a slider on the drawn line); all analysis uses the real unsmoothed states.

## 7. The 2D pictures

- For each layer: **PCA** (first 2 directions), **UMAP** (n_neighbors 15), **t-SNE** (openTSNE defaults), seeds fixed, all 438,161 states. Files `outputs/layout_L{L}_{pca,umap,tsne}.npy`, overview image `outputs/layouts_all_layers.png`.
- Times: UMAP 11, 12, 40, 51 minutes (L10..L40), t-SNE 3-6 minutes.
- **Layer-30 incident (a wrong guess of mine):** UMAP seemed stuck for 1.5 hours. I blamed the neighbour search, built exact neighbours (took 2h42m), and UMAP was still slow, so the real cause (UMAP's own optimisation on this layer) is unknown. Layer 30's UMAP therefore uses exact neighbours; the others use UMAP's fast approximate ones (small difference, mention in the report). The UMAP helper library was pinned to an older version (newer one crashed).
- What the eye sees (not measured): PCA is one big cloud; UMAP/t-SNE show islands and thin curves; late tokens of paths form compact blobs; math and physics mostly occupy different regions.

## 8. How good are the pictures? (the quality measures)

Idea from the paper: for each state, are its true neighbours still near it in the picture?
- **qs2** = 1 - (how many of the true 5 neighbours are also among the 5 nearest in the picture) / 5. 0 good, 1 bad. Average: PCA ~0.99-1.00; UMAP 0.75/0.86/0.86/0.83; t-SNE 0.58/0.64/0.63/0.65 (layers 10/20/30/40). Strict (exact 5 of 438,161) and it saturates quickly under noise.
- **The paper's qs1 was REJECTED.** It compares distances after scaling to 0-1. At our size, in 5,120 numbers almost every pair of states is about the same distance apart (1.42), so even a true neighbour is "far", while in a picture with 438k dots every neighbour is tiny. Result: qs1 would be negative for 96-99.9% of states in every picture and would not separate methods; it measures crowding, not quality.
- **Chosen main measure: neighbour RANK.** Line up all other dots by distance from a dot in the picture; the rank is where the true neighbour stands (1 = nearest dot). Median rank of true neighbours: PCA 1,972 / 8,571 / 7,018 / 4,981; UMAP 15 / 52 / 45 / 35; t-SNE 7 / 10 / 9 / 10 (layers 10/20/30/40). Half of the true neighbours are within the 10 nearest dots in t-SNE (51-61%), about a quarter in UMAP (23-41%), almost none in PCA (<2%). A "stretch" number is the same thing as rank (correlation 0.91) and is not reported.
- **Rechecked** (RESULTS.md section 10): worsens smoothly when we blur a picture, random picture gives chance level (rank 219,006 = half of N); a second random seed gives nearly identical numbers (t-SNE median rank 7 and 7; UMAP 15 and 15); 0.38 of t-SNE's qs2 is already lost before the 2D step (the 100-PCA squeeze). **Weak spots:** 12% of states have almost-tied neighbours (worse scores); the score correlates 0.60 with how isolated a state is and -0.64 with path length, so sparse regions and short paths score worse for reasons not caused by the picture. Method comparisons are safe; a coloured map partly shows sparse regions.
- **Step metrics (qc1/qc2) SKIPPED after a pilot.** The next token is usually one of the ~60 closest states in reality, but in every picture it is thousands of dots away, so every step looks like a jump and the score is the same for all methods (+2.5 to +2.7). The window version (qc2) is noise, and UMAP and t-SNE flag the same steps (it follows the data, not picture errors).
- **Crossings SKIPPED after a pilot.** A typical line segment is 36-63% as long as the distance between two random dots, so every segment crosses hundreds of others (3-9 million crossings among just 4 paths; extrapolated: billions for all). Only 0.5-0.7% of crossings look like a real meeting, and the number is the same for all three pictures. **Consequence for the app: no lines in the overview; lines only for selected paths.**

## 9. The app (Path Explorer), what each part does and why

Run it: in a terminal in the project folder run `cd app && python3 -m http.server 8765`, then open http://localhost:8765/index.html (if the port is "already in use", the server is already running: just open the address). Data for it: `src/export_app_data.py` -> `app/data/` (49 MB); path overview data: `src/path_overview.py`.
- **Three linked pictures** (PCA, UMAP, t-SNE) of the same states for one layer (selector). Why: compare projections, and brushing in one shows where the same states land in the others.
- **Colour by** path type / position in path / original vector length / neighbour-rank trust (green = true neighbours stayed close, red = lost). "Fade low-trust dots" = the paper's halo idea. Why: pattern discovery plus uncertainty.
- **Drag a box** = brush (others dim, same states light up everywhere) and a scrollable list of all paths in the box; the percentage there = the share of that path's tokens inside the box (list sorted by count). **Click a dot** = select its path: its line is drawn (smoothing slider; the line is smoothed so the real dot can lie away from it).
- **Hover** = tooltip with path, token number and approximate rank of true neighbours in each picture, plus a ring at the same state in all pictures.
- **Timeline strips**: per selected path, rows t-SNE/UMAP/PCA coloured by trust, original vector length, and which tokens are inside your box. First look: colours are fairly even along a path; trust differs more between pictures than along one path.
- **Overview of the 100 paths**: one circle per path (size = length, colour = type); close circles share many true nearest neighbours (computed from the exact lists, independent of the pictures). Checked first: top-3 partner paths hold 22-25% of a path's outside neighbours (chance 11%); same math/physics category 66-70% (chance 49%); same pattern across layers (rank correlation 0.91-0.95). The circle layout is approximate (30-36% of the 5 closest partners kept among the 5 nearest circles; chance 5%), so the hover list is the exact information.
- **What "N× chance" in the overview tooltip means:** take all neighbour slots of path A's states that point OUTSIDE A (e.g. path 66: 33,256). If these were spread over the other paths in proportion to their sizes, path B would get length_B / (all states - length_A). For B = path 42 that is 5,002 / 421,777 = 1.19%. Actually 1,664 of the 33,256 point into path 42 = 5.00%. The ratio is about 4.2x; the tooltip shows 4x because 0.001 is added to both shares before dividing (stops tiny shares giving silly ratios). So "4x chance" = "path 66's states have path 42's states as neighbours about 4 times more often than size alone would predict".
- **Filters ("Show paths")** in the header: one checkbox per path type (math/physics x correct/incorrect/truncated, with counts) and quick buttons (All, Math only, Physics only, Correct only, Incorrect only, Truncated only). A hidden path disappears from all three pictures, cannot be hovered, picked or boxed, drops out of the lists and timelines, and is a faint ghost in the overview; hidden paths are removed from the selection and from a dragged box (the box is recomputed). A label shows "showing X of 100 paths (Y states)". Why: with over-sampled groups you often want to compare just two groups (e.g. incorrect math vs incorrect physics). Tested: "Incorrect only" -> 24 paths, 162,396 states (= 75,358 + 87,038 from the subset table), no hidden state drawn, no hidden state returned by picking (2,157 random picks).
- **Token text (tokenizer downloaded with your OK):** I downloaded two public files (tokenizer.json 11.4 MB and tokenizer_config.json 9.7 KB, Qwen/Qwen3-14B at the exact revision recorded in our data) into `Data/tokenizer/` and used them only as data. **Safety check:** decoding all 438,161 stored token ids gives exactly the stored answer text for 100/100 paths. In the app: hovering shows the token and its context in the tooltip; a **reading panel** shows ~500 tokens of text around the token you point at (click a word to mark that token in all pictures; ↵ = new line); two new colourings: **region** (thinking / final answer / control) and **token kind** (word, digit, punctuation, whitespace, special, partial bytes). Data: `src/export_tokens.py` -> `app/data/token_id.u32, region.u8, kind.u8, tokens.json`.
- Limits of this version: no clustering table, only 100 paths, no frame-rate or user testing.

## 10. Mistakes made (so they are not repeated)
- Early notes: "~700 paths" (true: 1,000); a "5x median norm" cut-off with no justification; the "z-scoring rejected" note when it was never tested.
- My time guesses were wrong several times (exact neighbours "2 hours/layer" was too high; exact neighbours in 100 PCA columns "15 minutes" took 2h42m on a busy machine).
- Layer-30 UMAP diagnosis was wrong (see section 7).
- A float32 rounding bug gave off-by-one ranks; found by the brute-force check, fixed by float64.
- For the pilots I picked example paths whose label test also matched "incorrect" for "correct"; the printed strata were still the intended ones, no result was affected.

## 11. Open items / ideas
Token-aware views (fix one token or kind and look at what differs); clustering of paths with path features; more paths (final N undecided); compare PCA-50 vs 100 vs 200 layouts; compare full-fit PCA picture; interpret groups; professor's unanswered questions (deadline, meaning of "verified_partial", who reviewed the labels). The professor said clutter is expected and the design must handle it; do not shrink N to avoid clutter.

## 12. Where things are
- `README.md` diary; `RESULTS.md` all tables; `CLAUDE.md` detailed log; `PROJECT_BRIEFING.md` early facts; `src/` all scripts; `outputs/` all results (neighbour lists, PCA coordinates, layouts, quality files, pilots); `app/` the tool; `.venv-dr/` the UMAP/t-SNE tools (delete the folder when the project is finished).
- Order to rebuild: select_subset -> save_zu_stats -> knn_exact (per layer) -> pca_coords -> layouts (per layer; layer 30 needs knn100) -> quality_qs -> quality_local -> export_app_data -> path_overview.

## 13. A finding the token text revealed (important for interpreting everything above)
- **Nearest neighbours are mostly the SAME token.** Exact 10-NN lists: the share of neighbours that are the same token as the state is 94% (layer 10), 69%, 69%, 70% (layers 20/30/40); chance is 1.5%. Same token kind: 91-99.7% (chance 35%). Even for states whose token is not among the 20 most frequent (56% of states) the same-token share is 91/68/67/64%.
- So at these layers the state is dominated by "which token was just processed". This explains why neighbours were rarely adjacent tokens, why PCA's first two directions partly separate digits from words (token kind explains 22-42% of PC1 variance, region almost 0%), and why the pictures have islands and thin curves (the visual idea that curves/blobs are digit/whitespace runs is still unmeasured).
- The 87 giants sit 95% on punctuation, digit or whitespace tokens (vs 41% for all tokens), but only a tiny share of all uses of those tokens are giants.
- For the project: patterns beyond token identity (context, reasoning stage) need token-aware views. This is the natural next investigation. Numbers: RESULTS.md section 13.
- Bug fixed on the way: the browser kept a cached old app script; `index.html` now loads `app.js` with a timestamp so edits always show after a refresh.

## 14. Loops (your question about path 43) and the pin fix
- You noticed thin curves in UMAP where every dot has the same word and context (path 43) and asked if that is wrong. It is not: path 43 is a model that got stuck in an exact 13-token loop (" 10 + 9 is 19? No!") for 13,277 tokens until the length cap cut it. In a loop the model's state returns almost to the same point each cycle and drifts only slowly, so ~1,000 repeats of the same position form a thin curve. The share of repeated 8-token sequences is higher in truncated paths (74% in math) than in correct ones (30%), BUT this is mostly a length effect (see section 18): only path 43 is a verified loop. Numbers: FINDINGS.md J, RESULTS.md section 14.
- You reported that the reading panel followed the mouse and clicking a word did not stay marked. Fixed with PINNING: clicking a dot, a word in the text, or the timeline pins that token (yellow ring in all three pictures, yellow line on the timeline, text fixed while you hover); selecting a path from the overview or list pins its first token; Esc or the "Unpin token" button releases it.
- New file `FINDINGS.md`: every finding so far in one list with tags [V]erified / [M]easured / [O]bserved / [G]uess. It is updated the same turn as each new finding.

## 15. The sudden slowness and its fix
- Cause: since clicking a dot selects its path, selected paths pile up, and every mouse move redrew everything (all dots on the graphics card, every selected line, every timeline strip). With 30 long paths selected one mouse move took about 87 ms (about 11 frames per second).
- Fix: hovering now touches only a thin overlay layer; the selected lines and the timeline strips are cached as images; zoom and pan move the cached lines and redraw them sharply a moment after you stop. A mouse-move frame now costs about 1 ms whatever the number of selected paths. Numbers in FINDINGS.md N and RESULTS.md section 15. Tip: remove paths you no longer need.

## 16. Speed, second round (your hunch about smoothing 1 was right)
- Measuring again with the drawing forced to finish showed that raw lines (smoothing 1) were ~15x costlier to draw than smoothed ones on the 2D canvas (361 ms for ONE raw path in one picture, 4.3 s for 15), and that my first speed numbers had timed only the JavaScript (a mistake, now corrected in FINDINGS.md 73).
- The selected paths' lines and dots are now drawn by the graphics card together with the other dots; zoom and pan redraw them sharply every frame. 15 raw paths in one picture: ~4,340 ms before, 16.6 ms now. Smoothed lines: 5.2 ms. Hovering still costs ~0.3 ms.
- I introduced one bug on the way (lines missing in the first GPU version) and fixed it the same turn. Visible changes: none in the layout or colours; raw lines are one thin pass, smoothed lines slightly thicker.

## 17. The full check of everything (you asked: does every feature still work as before?)
- Data side: a script re-checks the neighbour lists, PCA files, all 12 pictures, the files exported to the app, and recomputes key results independently (48 checks, all pass; documented numbers unchanged).
- App side: I tested every feature in the live page (73 checks): colours, sliders, layers, picking, hover, pin, reading panel, box selection, lists, lines and smoothing, markers, timeline, overview, filters, hidden paths, speed. All pass now.
- Two real problems were found and fixed: (a) about 1% of tokens (math symbols split over several tokens, e.g. ≈) showed as "�" in the reading panel; now whole characters are shown and the joined text equals the stored text for all 100 paths; (b) graphics memory of deselected paths was not freed.
- Four early "failures" were mistakes in my tests (browsers round synthetic mouse coordinates). What is NOT covered: other browsers/screens, phones, keyboard-only use, long sessions, colour-blind viewing, real users. Details: FINDINGS.md section O and RESULTS.md section 17.

## 18. Annotating the overview, and a correction about repetition (30 Nov)
- Done (steps 1 and 2 of the plan you approved): the trust colouring and its legend now say exactly what it measures ('true neighbours kept close', one direction only, with the UMAP caveat); a colour mode 'repeated stretch'; the overview can be coloured by path type, outcome, repeated-text share, length or isolation; the outlier (path 43, the same at all four layers) has a red dashed ring; tooltips and the reading panel show the question (gold answer, the model's answer); the timeline got a 'repeat' row; the page no longer jumps while hovering.
- A correction I owe you: repeated-text share is mostly just LENGTH (correlation 0.89; length and category explain 77%). My earlier sentence that repetition is the one pattern that links to results (30% / 43-48% / 61-74%) mostly reflected that incorrect and truncated paths are longer. After removing length and category it separates incorrect from correct only weakly (AUC 0.557). Only path 43 is a real loop. Numbers: FINDINGS.md section R.

## 19. False closeness for all four layers (29-30 Nov)
- **Why:** the rank colouring only asks "did the true neighbours stay close?". A picture can pass that and still put strangers next to a dot. False closeness asks the other way: take a dot's 5 nearest dots in the picture and look up how near they really are (rank among all 438,161 states in the 5,120-number space; 1 = a real nearest neighbour).
- **Done:** exact for every state, every picture, every layer (about 26-33 min of GPU per layer; checked against a float64 recomputation on 8 states x 15 slots: at most 4 rank places off, only next to ties). Median real rank of the 5 nearest dots, layers 10/20/30/40: PCA 47,672 / 73,116 / 63,509 / 48,802; UMAP 21 / 375 / 203 / 103; t-SNE 8 / 11 / 10 / 12. t-SNE is best everywhere; UMAP keeps true neighbours but places strangers close (worst at layer 20).
- **In the app (all four layers):** colour modes 'strangers placed close' and 'both directions (the worse of the two)'; a second median in each picture header; a line in the tooltip; timeline rows 'close ...' next to the renamed 'kept ...' rows; the fade option uses the worse of the two.
- **Checked on layers 10, 20, 30, 40:** data files load (438,161 values per picture), tooltip shows the real rank line, the timeline has all 8 rows, no console errors, and the exported colour values match the stored counts (largest difference 1 of 255, rounding).
- Numbers: FINDINGS.md 122-125, RESULTS.md section 21.
