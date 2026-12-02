"""Run-to-run noise check: same input (layer L, first 100 PCA columns), SECOND random seed for t-SNE and UMAP. Usage: .venv-dr/bin/python -W ignore src/seed_repeat.py <layer> <seed>
Output: outputs/layout_L{L}_{tsne,umap}_seed{S}.npy. (UMAP uses pynndescent neighbours unless outputs/knn100_L{L}_idx.npy exists.)"""
import sys, time, numpy as np, umap
from openTSNE import TSNE
L, S = int(sys.argv[1]), int(sys.argv[2]); X = np.load(f"outputs/pca200_zu_L{L}.npy", mmap_mode="r"); A = np.ascontiguousarray(X[:, :100], dtype=np.float32)
t = time.time(); T = np.asarray(TSNE(random_state=S, n_jobs=8).fit(A)); np.save(f"outputs/layout_L{L}_tsne_seed{S}.npy", T.astype(np.float32)); print("tsne", round(time.time() - t), "s", flush=True)
t = time.time(); U = umap.UMAP(n_neighbors=15, random_state=S).fit_transform(A); np.save(f"outputs/layout_L{L}_umap_seed{S}.npy", U.astype(np.float32)); print("umap", round(time.time() - t), "s", flush=True)
