"""RECHECK of the layout-quality measures (qs2, neighbour rank, stretch). READ-ONLY. Layer 20 unless noted; 40,000 random query states (seed 9) against ALL 438,161 states.
Tests: (1) sensitivity: do the measures get worse when t-SNE is blurred with noise / shuffled? (2) ceiling: same measures computed in the 100-PCA space the layouts start from;
(3) ties: states whose 6th-10th true neighbours are as close as the 5th; (4) agreement between the three measures; (5) spread over paths. Output outputs/quality_recheck_L20.json
Run: .venv-dr/bin/python -W ignore src/quality_recheck.py"""
import json, time, numpy as np
from sklearn.neighbors import KDTree
from scipy.stats import spearmanr
T0 = time.time(); log = lambda *a: print(f"[{time.time()-T0:5.0f}s]", *a, flush=True)
L = 20; P = json.load(open("outputs/subset_100.json"))["paths"]; lens = np.array([p["response_length"] for p in P]); N = int(lens.sum())
bounds = np.concatenate([[0], np.cumsum(lens)]); pid = np.repeat(np.arange(100), lens)
T = np.load(f"outputs/knn_zu_L{L}_idx.npy")[:, :5]; dh = np.load(f"outputs/knn_zu_L{L}_dist.npy").astype(np.float64)
q = np.sort(np.random.default_rng(9).choice(N, 40000, replace=False)); out = {}

def measures(Y, label):
    tree = KDTree(Y); dd, ii = tree.query(Y[q], k=6); r2 = dd[:, 5]
    nb = ii[:, 1:]; ov = (T[q][:, :, None] == nb[:, None, :]).any(2).sum(1)
    d2 = np.linalg.norm(Y[T[q]] - Y[q][:, None, :], axis=2)
    rk = np.stack([np.log10(np.maximum(tree.query_radius(Y[q], r=d2[:, j] * (1 + 1e-9) + 1e-12, count_only=True) - 1, 1)) for j in range(5)], 1)
    st = np.log10(d2.mean(1) / r2) - np.log10((dh[q, :5] / dh[q, 4:5]).mean(1))
    r = {"mean_qs2": round(float(1 - ov.mean() / 5), 3), "median_rank": round(float(10 ** np.median(rk)), 1), "share_rank_le10": round(float((rk <= 1).mean()), 3), "median_stretch": round(float(np.median(st)), 3)}
    out[label] = r; log(label, r); return ov, rk, st

Yt = np.load(f"outputs/layout_L{L}_tsne.npy").astype(np.float64); ov0, rk0, st0 = measures(Yt, "tsne (as is)")
sp = float(np.median(KDTree(Yt).query(Yt[q[:5000]], k=6)[0][:, 5]))
for f in (1, 4, 16, 64):
    measures(Yt + np.random.default_rng(f).normal(0, f * sp, Yt.shape), f"tsne + noise {f}x local spacing")
measures(Yt[np.random.default_rng(0).permutation(N)], "tsne shuffled (random layout)")
for m in ("umap", "pca"):
    measures(np.load(f"outputs/layout_L{L}_{m}.npy").astype(np.float64), f"{m} (as is)")

# (2) ceiling: the 100-PCA space itself
X = np.ascontiguousarray(np.load(f"outputs/pca200_zu_L{L}.npy", mmap_mode="r")[:, :100], dtype=np.float32); xn = (X.astype(np.float64) ** 2).sum(1)
rk = np.empty((len(q), 5)); ov = np.empty(len(q)); dpca = np.empty((len(q), 5))
for s in range(0, len(q), 400):
    qi = q[s:s + 400]; d = xn[qi][:, None] + xn[None, :] - 2 * (X[qi] @ X.T).astype(np.float64)
    d[np.arange(len(qi)), qi] = np.inf
    for j in range(5):
        dn = d[np.arange(len(qi)), T[qi, j]]; rk[s:s + 400, j] = np.log10(np.maximum((d < dn[:, None]).sum(1), 1) + 0)
        dpca[s:s + 400, j] = np.sqrt(np.maximum(dn, 0))
    nn5 = np.argpartition(d, 5, axis=1)[:, :5]; ov[s:s + 400] = (T[qi][:, :, None] == nn5[:, None, :]).any(2).sum(1)
out["ceiling_in_PCA100_space"] = {"mean_qs2": round(float(1 - ov.mean() / 5), 3), "median_rank": round(float(10 ** np.median(rk)), 1), "share_rank_le10": round(float((rk <= 1).mean()), 3)}
log("ceiling PCA-100 space", out["ceiling_in_PCA100_space"])

# (3) ties
r105 = dh[q, 9] / dh[q, 4]; flat = r105 < 1.03
out["ties"] = {"median_d10_over_d5": round(float(np.median(r105)), 3), "share_flat (d10/d5<1.03)": round(float(flat.mean()), 3),
               "tsne_median_rank_flat/nonflat": [round(float(10 ** np.median(rk0[flat])), 1), round(float(10 ** np.median(rk0[~flat])), 1)],
               "tsne_mean_qs2_flat/nonflat": [round(float(1 - ov0[flat].mean() / 5), 3), round(float(1 - ov0[~flat].mean() / 5), 3)]}
log("ties", out["ties"])
# (4) agreement of the three measures (t-SNE, per state)
mr = rk0.mean(1); out["agreement_spearman_tsne"] = {"qs2_overlap vs mean_log_rank": round(float(spearmanr(ov0, mr).correlation), 3), "qs2_overlap vs stretch": round(float(spearmanr(ov0, st0).correlation), 3), "mean_log_rank vs stretch": round(float(spearmanr(mr, st0).correlation), 3)}
log("agreement", out["agreement_spearman_tsne"])
# (5) spread over paths (t-SNE, per-path median of mean log rank) and relation to path length / first neighbour distance
pq = pid[q]; med = np.array([np.median(mr[pq == p]) if (pq == p).sum() >= 30 else np.nan for p in range(100)]); ok = ~np.isnan(med)
out["per_path_median_mean_log10_rank_tsne"] = {"paths_with_>=30_queries": int(ok.sum()), "p5/p50/p95": [round(float(np.percentile(med[ok], p)), 2) for p in (5, 50, 95)],
                                              "spearman_with_path_length": round(float(spearmanr(med[ok], lens[ok]).correlation), 3)}
out["spearman_mean_log_rank_vs_true_1st_neighbour_distance (local crowding in reality)"] = round(float(spearmanr(mr, dh[q, 0]).correlation), 3)
log("per path", out["per_path_median_mean_log10_rank_tsne"], out["spearman_mean_log_rank_vs_true_1st_neighbour_distance (local crowding in reality)"])
json.dump(out, open("outputs/quality_recheck_L20.json", "w"), indent=1); log("done")
