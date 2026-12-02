"""READ-ONLY on the data. PCA coordinates (first 200 components) of the zu-prepared states, per layer.
zu: u = x/||x||; w = (u - mean_u)/std_u; result = w/||w||  (outputs/zu_stats_100.npz).
PCA is fitted per layer on the sample (<=300 non-giant states per path, seed 0, plus the 87 giants, as decided),
exact eigen-decomposition of the 5120x5120 covariance. ALL 438,161 states are then projected.
Giants are found from outputs/state_norms_100.npy (norm / path-median norm > 3.0 at layers 20/30; same rule as before, assert 87).
Outputs: outputs/pca200_zu_L{L}.npy  float32 [N,200] (nested: first k columns = k-component PCA),
         outputs/pca200_zu_model_L{L}.npz (mean, components [5120,200], explained variance ratio of the first 200, all-eigenvalue total)
Run: RUN/.venv/bin/python -W ignore src/pca_coords.py
"""
import json
import time
import numpy as np
import torch
from verify_centring import stream, PROJECT, SUBSET, LAYERS, GIANT_RATIO, GIANT_LAYERS, PER_PATH

T0 = time.time()
K = 200
log = lambda *a: print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)
sub = json.loads(SUBSET.read_text())
paths = sub["paths"]; P = len(paths); N = sub["total_states"]
lens = np.array([p["response_length"] for p in paths])
bounds = np.concatenate([[0], np.cumsum(lens)])
z = np.load(PROJECT / "outputs/zu_stats_100.npz")
mean_u = torch.from_numpy(z["mean_u"]).float(); std_u = torch.from_numpy(z["std_u"]).float()
unit = lambda v: v / v.norm(dim=-1, keepdim=True)
zu = lambda x, l: unit((unit(x) - mean_u[l]) / std_u[l])

norms = np.load(PROJECT / "outputs/state_norms_100.npy"); assert norms.shape == (N, 4) and np.isfinite(norms).all()
med = np.stack([np.median(norms[bounds[i]:bounds[i + 1]], axis=0) for i in range(P)])
ratio = norms / np.repeat(med, lens, axis=0)
gflag = np.zeros(N, bool)
for l in GIANT_LAYERS:
    gflag |= ratio[:, l] > GIANT_RATIO
assert gflag.sum() == 87
rng = np.random.default_rng(0)
sflag = np.zeros(N, bool)
for i in range(P):
    idx = np.arange(bounds[i], bounds[i + 1]); idx = idx[~gflag[idx]]
    sflag[idx if len(idx) <= PER_PATH else rng.choice(idx, PER_PATH, replace=False)] = True
log("giants", int(gflag.sum()), "sample", int(sflag.sum()))

# pass 1: collect fit set
rows = []
for i, off, a, b, x in stream(paths):
    m = torch.from_numpy(sflag[off + a:off + b] | gflag[off + a:off + b])
    if m.any(): rows.append(x[m].clone())
SX = torch.cat(rows); del rows
log("fit set", tuple(SX.shape))
mu, V, ratios = [], [], []
for l in range(4):
    A = zu(SX[:, l, :], l).double()
    m = A.mean(0, keepdim=True); A = A - m
    w, v = torch.linalg.eigh((A.T @ A) / (A.shape[0] - 1))
    w = torch.flip(w, [0]).clamp_min(0); v = torch.flip(v, [1])[:, :K]
    mu.append(m[0].float()); V.append(v.float().contiguous()); ratios.append((w[:K] / w.sum()).numpy())
    log(f"layer {LAYERS[l]}: variance kept by 50/100/200 = {ratios[-1][:50].sum():.3f}/{ratios[-1][:100].sum():.3f}/{ratios[-1].sum():.3f}")
    del A
del SX

# pass 2: project every state
out = [np.lib.format.open_memmap(PROJECT / f"outputs/pca200_zu_L{L}.npy", mode="w+", dtype=np.float32, shape=(N, K)) for L in LAYERS]
for i, off, a, b, x in stream(paths):
    for l in range(4):
        out[l][off + a:off + b] = ((zu(x[:, l, :], l) - mu[l]) @ V[l]).numpy()
    if a == 0 and i % 10 == 9:
        log(f"projected path {i + 1}/{P}")
for l, L in enumerate(LAYERS):
    out[l].flush()
    np.savez(PROJECT / f"outputs/pca200_zu_model_L{L}.npz", mean=mu[l].numpy(), components=V[l].numpy(), explained_ratio=ratios[l])
log("done")
