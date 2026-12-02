"""Scale-free replacements for qs1 (global [0,1] scaling is dominated by crowding, see RESULTS.md section 8). READ-ONLY on data.
For every state t with its 5 TRUE neighbours i (first 5 of the exact full-5120-D lists):
  rank2d(t,i)   = position of i among all states ordered by 2D distance from t (1 = nearest in the picture). Scale-free. Reported as log10 rank.
  stretch(t)    = log10( mean_i d2(t,i) / r2(t) ) - log10( mean_i dh(t,i) / rh(t) )  where r2 = 2D distance to t's 5th nearest 2D neighbour, rh = true distance to t's 5th true neighbour
                  (each space measured in units of its own local neighbourhood radius; log scale because the ratio is heavy-tailed; >0 = true neighbours pushed away in the picture, +1 = 10x)
Outputs outputs/ql_L{L}_{method}.npz (log10rank float32 [N,5], stretch float32 [N]) and outputs/quality_local_summary.json
Run: .venv-dr/bin/python -W ignore src/quality_local.py [layer method ...]  (default all 12)"""
import json, sys, time, numpy as np
from sklearn.neighbors import KDTree
T0 = time.time(); log = lambda *a: print(f"[{time.time()-T0:5.0f}s]", *a, flush=True)
jobs = [(int(sys.argv[i]), sys.argv[i + 1]) for i in range(1, len(sys.argv), 2)] or [(L, m) for L in (10, 20, 30, 40) for m in ("pca", "umap", "tsne")]
P = json.load(open("outputs/subset_100.json"))["paths"]; lens = np.array([p["response_length"] for p in P]); N = int(lens.sum())
import os
summ = json.load(open("outputs/quality_local_summary.json")) if (len(sys.argv) > 1 and os.path.exists("outputs/quality_local_summary.json")) else {}
for L, m in jobs:
    dh = np.load(f"outputs/knn_zu_L{L}_dist.npy")[:, :5].astype(np.float64)
    Y = np.load(f"outputs/layout_L{L}_{m}.npy").astype(np.float64); T5 = np.load(f"outputs/knn_zu_L{L}_idx.npy")[:, :5]; d2 = np.linalg.norm(Y[T5] - Y[:, None, :], axis=2)   # float64 (stored float32 d2 caused off-by-one ranks)
    tree = KDTree(Y); dist6, _ = tree.query(Y, k=6); r2 = dist6[:, 5]   # self at column 0 (no duplicate 2D points)
    assert (dist6[:, 0] == 0).all() and (r2 > 0).all()
    stretch = np.log10(d2.mean(1) / r2) - np.log10((dh / dh[:, 4:5]).mean(1))
    rk = np.empty((N, 5), np.float32)
    for j in range(5):
        cnt = tree.query_radius(Y, r=d2[:, j] * (1 + 1e-9) + 1e-12, count_only=True)   # includes self and the neighbour itself
        rk[:, j] = np.log10(np.maximum(cnt - 1, 1))
    np.savez(f"outputs/ql_L{L}_{m}.npz", log10rank=rk, stretch=stretch.astype(np.float32))
    s = {"median_rank_of_true_neighbours": round(float(10 ** np.median(rk)), 1), "mean_log10_rank": round(float(rk.mean()), 3),
         "share_true_nn_within_rank_10": round(float((rk <= 1).mean()), 4), "share_within_rank_100": round(float((rk <= 2).mean()), 4),
         "mean_stretch": round(float(stretch.mean()), 3), "median_stretch": round(float(np.median(stretch)), 3), "share_stretch_gt0": round(float((stretch > 0).mean()), 4)}
    summ[f"L{L}_{m}"] = s; log(L, m, s)
    json.dump(summ, open("outputs/quality_local_summary.json", "w"), indent=1)
