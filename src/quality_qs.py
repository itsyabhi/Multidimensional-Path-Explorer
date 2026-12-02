"""qs2 (and raw ingredients of qs1) for every state of every layout. READ-ONLY on data.
True neighbours = first 5 of the stored exact 10-NN lists (outputs/knn_zu_L{L}_idx.npy, full 5120 zu numbers; paper k=5).
2D neighbours = 5 nearest states in the layout (KDTree, Euclid, self removed).
 qs2 = 1 - |true5 ∩ 2D5| / 5  (0 good, 1 bad)   stored as overlap count uint8 (0..5)
 qs1 raw ingredients: d2[N,5] = 2D distance from each state to its 5 TRUE neighbours; the true high-D distances are knn_zu_L{L}_dist.npy[:, :5].
   (qs1 needs a scaling of both distances to [0,1]: not decided yet, so only the raw distances are stored.)
Outputs: outputs/qs_L{L}_{method}.npz (overlap uint8 [N], d2 float32 [N,5]) and outputs/quality_qs_summary.json
Run: .venv-dr/bin/python -W ignore src/quality_qs.py"""
import json, time, numpy as np
from sklearn.neighbors import KDTree
T0 = time.time(); log = lambda *a: print(f"[{time.time()-T0:5.0f}s]", *a, flush=True)
P = json.load(open("outputs/subset_100.json"))["paths"]; lens = np.array([p["response_length"] for p in P]); N = int(lens.sum())
pos = np.concatenate([np.arange(l) / l for l in lens]); dec = np.minimum((pos * 10).astype(int), 9)
res = {}
for L in (10, 20, 30, 40):
    T = np.load(f"outputs/knn_zu_L{L}_idx.npy")[:, :5]
    for m in ("pca", "umap", "tsne"):
        Y = np.load(f"outputs/layout_L{L}_{m}.npy").astype(np.float64); assert Y.shape == (N, 2)
        _, I = KDTree(Y).query(Y, k=6)
        selfm = I == np.arange(N)[:, None]
        keep = np.where(selfm.any(1)[:, None], ~selfm, np.arange(6)[None, :] < 5)   # drop self, or the last column when self is absent (duplicate points)
        nb = I[keep].reshape(N, 5)
        ov = np.array([len(set(a) & set(b)) for a, b in zip(T.tolist(), nb.tolist())], np.uint8) if False else (T[:, :, None] == nb[:, None, :]).any(2).sum(1).astype(np.uint8)
        d2 = np.linalg.norm(Y[T] - Y[:, None, :], axis=2).astype(np.float32)
        np.savez(f"outputs/qs_L{L}_{m}.npz", overlap=ov, d2=d2)
        q = 1 - ov / 5
        res[f"L{L}_{m}"] = {"mean_qs2": round(float(q.mean()), 4), "share_all5_kept": round(float((ov == 5).mean()), 4), "share_none_kept": round(float((ov == 0).mean()), 4),
                            "share_ge3_kept": round(float((ov >= 3).mean()), 4), "mean_qs2_by_position_decile": [round(float(q[dec == d].mean()), 3) for d in range(10)]}
        log(L, m, {k: v for k, v in res[f"L{L}_{m}"].items() if k != "mean_qs2_by_position_decile"})
json.dump(res, open("outputs/quality_qs_summary.json", "w"), indent=1); log("done")
