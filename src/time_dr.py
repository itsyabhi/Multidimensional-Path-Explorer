"""Timing only: UMAP and openTSNE on random subsets of growing size (layer 20, first 100 PCA columns, seed 0). Output outputs/time_dr_L20.json"""
import json, time, sys, numpy as np, umap
from openTSNE import TSNE
X = np.load("outputs/pca200_zu_L20.npy", mmap_mode="r"); N = X.shape[0]
res = {}
for n in (20000, 50000, 100000):
    idx = np.sort(np.random.default_rng(0).choice(N, n, replace=False)); A = np.ascontiguousarray(X[idx, :100], dtype=np.float32)
    t = time.time(); U = umap.UMAP(n_neighbors=15, random_state=0).fit_transform(A); tu = time.time() - t
    t = time.time(); T = np.asarray(TSNE(random_state=0, n_jobs=8).fit(A)); tt = time.time() - t
    res[n] = {"umap_s": round(tu, 1), "tsne_s": round(tt, 1), "finite": bool(np.isfinite(U).all() and np.isfinite(T).all())}
    print(n, res[n], flush=True)
    json.dump(res, open("outputs/time_dr_L20.json", "w"), indent=1)
