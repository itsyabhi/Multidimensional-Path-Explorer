"""The 5 nearest dots (in the 2D picture) of every state, for all 12 pictures. READ-ONLY. Output outputs/fc_nb2d_L{L}_{pca,umap,tsne}.npy int32 [N,5] (nearest first, the state itself excluded).
Run: .venv-dr/bin/python -W ignore src/fc_nb2d.py"""
import time, numpy as np
from sklearn.neighbors import KDTree
t0 = time.time(); N = 438161
for L in (10, 20, 30, 40):
    for m in ("pca", "umap", "tsne"):
        Y = np.load(f"outputs/layout_L{L}_{m}.npy").astype(np.float64); _, I = KDTree(Y).query(Y, k=6); assert (I[:, 0] == np.arange(N)).all(), "duplicate points: self not first"
        np.save(f"outputs/fc_nb2d_L{L}_{m}.npy", I[:, 1:].astype(np.int32)); print(L, m, round(time.time() - t0), "s", flush=True)
