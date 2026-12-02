"""2D layouts of ALL states of one layer from the stored PCA-200 coordinates (zu, sample fit). Seeds fixed (0).
  pca  = first 2 PCA columns;  umap / tsne = UMAP (n_neighbors=15) / openTSNE (defaults) on the first K=100 columns.
Usage: .venv-dr/bin/python -W ignore src/layouts.py <layer> [K]   -> outputs/layout_L{L}_{pca,umap,tsne}.npy float32 [N,2] + layout_L{L}.json (timings)
"""
import json, sys, time, numpy as np, umap
from openTSNE import TSNE
L = int(sys.argv[1]); K = int(sys.argv[2]) if len(sys.argv) > 2 else 100
X = np.load(f"outputs/pca200_zu_L{L}.npy", mmap_mode="r"); N = X.shape[0]
t = {}
np.save(f"outputs/layout_L{L}_pca.npy", np.ascontiguousarray(X[:, :2], dtype=np.float32))
A = np.ascontiguousarray(X[:, :K], dtype=np.float32)
import os
kn = f"outputs/knn100_L{L}_idx.npy"   # exact neighbours (only made for layer 30, where pynndescent never finished); first column = the state itself
pk = (np.load(kn).astype(np.int64), np.load(kn.replace("_idx", "_dist")), None) if os.path.exists(kn) else None
t["umap_neighbours"] = "exact (precomputed)" if pk is not None else "pynndescent"
s = time.time(); U = umap.UMAP(n_neighbors=15, random_state=0, precomputed_knn=pk if pk is not None else (None, None, None), verbose=True).fit_transform(A); t["umap_s"] = time.time() - s
np.save(f"outputs/layout_L{L}_umap.npy", U.astype(np.float32)); print("umap", round(t["umap_s"]), "s", flush=True)
s = time.time(); T = np.asarray(TSNE(random_state=0, n_jobs=8).fit(A)); t["tsne_s"] = time.time() - s
np.save(f"outputs/layout_L{L}_tsne.npy", T.astype(np.float32)); print("tsne", round(t["tsne_s"]), "s", flush=True)
json.dump({"layer": L, "K": K, "n": N, "finite": bool(np.isfinite(U).all() and np.isfinite(T).all()), **t}, open(f"outputs/layout_L{L}.json", "w"), indent=1)
