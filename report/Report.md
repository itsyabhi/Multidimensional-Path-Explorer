# Path Explorer: Exploring Collections of High-Dimensional LLM Reasoning Paths and the Reliability of Their 2D Projections
Abhinav Yadav, Garima Papnai  |  Graphics course project, IISc

## Problem statement
When a language model answers a question, its internal state after every generated token is a vector of 5,120 numbers, so one answer is a path of thousands of such states. We wanted to look at a whole collection of these paths at once (100 paths, 438,161 states per layer, four layers of Qwen3-14B) to find groups, outliers and structure by flattening them to 2D. Two things make this hard: the collection is so large that drawn paths become hairballs, and every 2D picture of 5,120-number data distorts it, so a viewer can read patterns that are not there. Our goal is an interactive tool that shows the paths and also shows where each picture can mislead.

## Related work
[1] T. Munz-Körner and D. Weiskopf, “Exploring visual quality of multidimensional time series projections,” Visual Informatics, vol. 8, no. 2, pp. 27–42, 2024. doi:10.1016/j.visinf.2024.04.004
[2] T. Munz-Körner, visualQuality: Visual Analysis System to Explore the Visual Quality of Multidimensional Time Series Projections, GitHub, https://github.com/MunzT/visualQuality
[3] L. van der Maaten and G. Hinton, “Visualizing data using t-SNE,” Journal of Machine Learning Research, vol. 9, pp. 2579–2605, 2008.
[4] L. McInnes, J. Healy and J. Melville, “UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction,” arXiv:1802.03426, 2018.
[5] A. Yang et al., “Qwen3 Technical Report,” arXiv:2505.09388, 2025.
[6] Y. Wang et al., “MMLU-Pro: A More Robust and Challenging Multi-Task Language Understanding Benchmark,” NeurIPS 2024 Datasets and Benchmarks Track, arXiv:2406.01574.

## Work completed
- Data and preparation: stratified 100-path subset (correct, incorrect, truncated answers to MMLU-Pro math and physics questions); vectors made unit length and standardised per dimension; 87 extreme “giant” states analysed; PCA to 100 numbers; exact 10 nearest neighbours of every state in the full 5,120-number space (GPU, verified against float64).
- Projections: PCA, UMAP and t-SNE of all 438,161 states for layers 10, 20, 30 and 40 (12 pictures).
- Quality analysis: rank-based “true neighbours kept close” and exact “strangers placed close” measures for every dot; the paper’s qs1, step-length and crossing metrics were tested in pilots and replaced or dropped, with the evidence recorded.
- Interactive WebGL app: three linked pictures; box and path selection; GPU-drawn smoothed lines; pinning a token; colourings by path type, position, token kind, repetition and both quality measures; timeline strips; overview of the 100 paths with outlier flag and filters; reading panel with token text, question and answer.
- Validation: more than 100 automated data and interface checks; every finding, correction and negative result written down.

## Results and evaluation
Projection comparison (layer 20, all states). The table shows how well each picture keeps true neighbours close and avoids placing strangers close (lower rank is better). t-SNE is best in both directions; UMAP keeps true neighbours fairly well but places strangers close: 15% of its “good” dots still have strangers close (t-SNE 2%).

| | PCA | UMAP | t-SNE |
|---|---|---|---|
| Median rank of a dot’s true neighbours in the picture | 8,571 | 52 | 10 |
| Median real rank of a dot’s 5 nearest dots in the picture | 73,116 | 375 | 11 |

Patterns found. (1) States are dominated by which token was just processed: 94% (layer 10) and about 70% (layers 20–40) of nearest neighbours are the same token (chance 1.5%). (2) Math and physics separate: 72% of the nearest dots from other paths in t-SNE share the category (chance 50%). (3) Path 43 is stuck in an exact 13-token loop for 13,277 tokens; its repeats form thin, slowly drifting curves, and it is the only clear outlier at all four layers. (4) Outcome and position in the path are barely visible (nearest dots from other paths share the outcome 44% of the time vs 39% by chance, and the position quarter 33% vs 25%). Negative results: crossings carry no more information than near-misses in the picture; the real step length is almost constant (variation 15%); repetition share is mostly a length effect (correlation 0.89).

Evaluation. The key numbers were checked by brute force or by a second method (e.g. neighbour ranks reproduced exactly on 300 sampled states for each of three pictures; false-closeness ranks within 2 places of a float64 recomputation). The app draws 438,161 dots in three linked pictures; a mouse move costs under 1 ms with 30 selected paths (drawing 15 raw paths in one picture went from 4.3 s to 17 ms after moving the lines to the GPU). No user study was done.

## Discussion
Most difficult: the quality analysis at this scale. The paper’s measures were designed for about 1,000 points; with 438,161 points, distances between unrelated states concentrate, drawn steps are long, and its scaled-distance and crossing scores stopped carrying information, so we had to design, test and verify replacements (the exact all-states “strangers placed close” rank needs a 438,161 × 438,161 GPU comparison per layer). Most exciting: reading the model’s reasoning inside the picture: hovering a dot shows the text, question and quality at that token, and the looping path 43 shows up as thin, slowly drifting curves that the tool also flags as the one outlier path.

## Responsibilities of team members
The work splits into these areas (the two team members assign owners among themselves): (1) data subset, cleaning and preparation; (2) exact neighbour computation, PCA, UMAP and t-SNE layouts; (3) quality measures, pilots and rejected metrics; (4) interactive app: rendering, selection, timeline and overview; (5) pattern analysis and findings (tokens, loops, outliers); (6) validation, audits and performance measurements; (7) documentation, report and presentation.
