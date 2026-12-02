"""EXACT 15 nearest neighbours (self included as first) of every state in the first K=100 PCA columns of the zu states (one layer), on the GPU.
Used to feed UMAP directly (bypasses pynndescent, which never finished on layer 30). Output outputs/knn100_L{L}_idx.npy int32 [N,15], _dist.npy float32 [N,15].
Run: RUN/.venv/bin/python -W ignore src/knn100.py <layer>"""
import sys, time, numpy as np, torch
L = int(sys.argv[1]); K = 100; KN = 15
X = np.load(f"outputs/pca200_zu_L{L}.npy", mmap_mode="r")[:, :K]; N = X.shape[0]
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
P = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)).to(dev); pn = (P ** 2).sum(1)
I = np.empty((N, KN), np.int32); D = np.empty((N, KN), np.float32); t = time.time(); BQ = 1024
for s in range(0, N, BQ):
    e = min(s + BQ, N); Q = P[s:e]
    d = pn[s:e, None] + pn[None, :] - 2 * (Q @ P.T)
    v, i = d.topk(KN, dim=1, largest=False)
    I[s:e] = i.cpu().numpy(); D[s:e] = v.clamp_min(0).sqrt().cpu().numpy()
    if (s // BQ) % 60 == 0: print(f"{e}/{N} {time.time()-t:.0f}s", flush=True)
# check: self first for (almost) every state; exact float64 check on 20 random states
self_first = float((I[:, 0] == np.arange(N)).mean())
rs = np.random.default_rng(3).choice(N, 20, replace=False); bad = 0
Xd = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float64))
for q in rs:
    dd = (Xd - Xd[q]).pow(2).sum(1); top = set(dd.topk(KN, largest=False).indices.tolist())
    bad += len(top ^ set(I[q].tolist())) > 0
print("self first share", round(self_first, 5), "| random states with a different neighbour set (ties possible):", bad, "of 20", flush=True)
np.save(f"outputs/knn100_L{L}_idx.npy", I); np.save(f"outputs/knn100_L{L}_dist.npy", D); print("done", round(time.time() - t), "s")
