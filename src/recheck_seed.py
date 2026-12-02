"""Seed-robustness recheck of the PCA numbers in verify_centring.py (READ-ONLY).
Different random sample (seed 1, 300 states/path, giants NOT excluded), layers 30 and 40, variants a,b,c.
Centres are loaded from outputs/centres_100.npz (written by verify_centring.py).
Run: RUN/.venv/bin/python src/recheck_seed.py
"""
import json
import numpy as np
import torch
from verify_centring import stream, pca_stats, PROJECT, SUBSET

sub = json.loads(SUBSET.read_text())
paths = sub["paths"]
c = np.load(PROJECT / "outputs/centres_100.npz")
rng = np.random.default_rng(1)
pick = {}
rows = {l: [] for l in (2, 3)}
for i, off, a, b, x in stream(paths):
    if a == 0:
        T = paths[i]["response_length"]
        pick[i] = set(rng.choice(T, min(T, 300), replace=False).tolist())
    idx = [t - a for t in range(a, b) if t in pick[i]]
    if idx:
        for l in (2, 3):
            rows[l].append(x[idx, l, :].clone())
out = {}
for l in (2, 3):
    X = torch.cat(rows[l])
    mr = torch.from_numpy(c["m_raw"][l]).float(); mu = torch.from_numpy(c["m_unit"][l]).float()
    U = X / X.norm(dim=1, keepdim=True)
    Cc = X - mr; Bv = Cc / Cc.norm(dim=1, keepdim=True)
    W = U - mu; Cv = W / W.norm(dim=1, keepdim=True)
    out[int(c["layers"][l])] = {n: {k: round(v, 4) for k, v in pca_stats(M).items() if k in ("pc1", "top5", "top50", "pc1_abs_loading_dim731")}
                                for n, M in (("a", U), ("b", Bv), ("c", Cv))}
    out[int(c["layers"][l])]["n"] = int(X.shape[0])
print(json.dumps(out, indent=1))
