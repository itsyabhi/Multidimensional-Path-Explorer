"""Repetition / loops in the paths and what a loop looks like in the pictures. READ-ONLY. Uses app/data/token_id.u32, tokens.json, outputs/pca200_zu_L20.npy, outputs/layout_L20_*.npy.
(1) share of each path's tokens inside an 8-token sequence that occurs at least twice in the path (occurrences >= 8 tokens apart); by stratum and for the truncated paths.
(2) path 43 (math-truncated, 16,384 tokens): exact loop period in the tail and the drift of the state at the same position of the cycle after m cycles (PCA-100 space and UMAP/t-SNE/PCA pictures, layer 20).
Output outputs/loops_summary.json   Run: .venv-dr/bin/python -W ignore src/loops.py"""
import json, collections, numpy as np
P = json.load(open("outputs/subset_100.json"))["paths"]; lens = np.array([p["response_length"] for p in P]); off = np.concatenate([[0], np.cumsum(lens)]); N = int(off[-1])
tid = np.fromfile("app/data/token_id.u32", np.uint32); tok = json.load(open("app/data/tokens.json")); G = 8; rep = np.zeros(N, bool)
for p in range(100):
    ids = tid[off[p]:off[p + 1]].tolist(); d = collections.defaultdict(list)
    for t in range(len(ids) - G + 1): d[tuple(ids[t:t + G])].append(t)
    for pos in d.values():
        if len(pos) >= 2 and pos[-1] - pos[0] >= G:
            for s in pos: rep[off[p] + s:off[p] + s + G] = True
share = np.array([rep[off[p]:off[p + 1]].mean() for p in range(100)]); out = {"repeated_8gram_share_all_tokens": round(float(rep.mean()), 3), "by_stratum_mean_of_path_shares": {}, "truncated_paths": {}}
for st in ("math-correct", "physics-correct", "math-incorrect", "physics-incorrect", "math-truncated", "physics-truncated"):
    out["by_stratum_mean_of_path_shares"][st] = round(float(share[[p for p in range(100) if P[p]["stratum"] == st]].mean()), 3)
for q in [i for i, x in enumerate(P) if "truncated" in x["stratum"]]: out["truncated_paths"][str(q)] = {"stratum": P[q]["stratum"], "share_in_repeated_8grams": round(float(share[q]), 3)}
o = off[43]; ids = tid[o:off[44]].astype(np.int64); seg = ids[5000:16000]
per = next(p for p in range(1, 400) if (seg[:-p] == seg[p:]).mean() > 0.97)
r = rep[o:off[44]]; runs = []; s = None
for t, v in enumerate(r):
    if v and s is None: s = t
    if (not v) and s is not None: runs.append((s, t)); s = None
if s is not None: runs.append((s, len(r)))
a, b = max(runs, key=lambda x: x[1] - x[0]); out["path43"] = {"sample_id": P[43]["sample_id"], "longest_repeated_run": [int(a), int(b), int(b - a)], "loop_period_tokens": int(per), "loop_text": "".join(tok[str(int(x))] for x in ids[a + 20:a + 20 + per * 3]),
                                                            "cycles_in_run": round((b - a) / per, 1)}
X = np.load("outputs/pca200_zu_L20.npy", mmap_mode="r")[o:off[44], :100].astype(np.float64); T = np.arange(5000, 8000); rng = np.random.default_rng(0)
Y = {m: np.load(f"outputs/layout_L20_{m}.npy").astype(np.float64)[o:off[44]] for m in ("umap", "tsne", "pca")}
span = {m: float(np.median(np.linalg.norm(Y[m][rng.integers(0, 16384, 3000)] - Y[m][rng.integers(0, 16384, 3000)], axis=1))) for m in Y}
drift = {}
for m_ in (1, 2, 5, 10, 50, 100, 300, 700):
    bb = T + per * m_; ok = bb < 16384; drift[str(m_)] = {"pca100_distance": round(float(np.median(np.linalg.norm(X[T[ok]] - X[bb[ok]], axis=1))), 3),
                                                        **{f"{m}_distance_over_span": round(float(np.median(np.linalg.norm(Y[m][T[ok]] - Y[m][bb[ok]], axis=1)) / span[m]), 4) for m in Y}}
out["path43"]["drift_same_cycle_position_after_m_cycles"] = drift
out["path43"]["consecutive_tokens_pca100_distance"] = round(float(np.median(np.linalg.norm(X[T] - X[T + 1], axis=1))), 3)
json.dump(out, open("outputs/loops_summary.json", "w"), indent=1, ensure_ascii=False); print(json.dumps({k: v for k, v in out.items() if k != "path43"}, indent=1)); print({k: v for k, v in out["path43"].items() if k != "drift_same_cycle_position_after_m_cycles"})
