"""READ-ONLY. Compute and SAVE the numbers that define the chosen preparation 'zu':
    u = x/||x||;  w = (u - mean_u) / std_u  (per dimension);  result = w/||w||
mean_u, std_u are measured over all 100-path states EXCEPT the 87 giants (same giant rule as test_z.py).
Also answers the open caveat: how much would mean/std change if the giants were INCLUDED?
Output: outputs/zu_stats_100.npz (mean_u, std_u, layers), outputs/zu_stats_100.json
Run: RUN/.venv/bin/python -W ignore src/save_zu_stats.py
"""
import json
import numpy as np
import torch
from verify_centring import stream, PROJECT, SUBSET, LAYERS, GIANT_RATIO, GIANT_LAYERS

D = 5120
sub = json.loads(SUBSET.read_text())
paths = sub["paths"]; P = len(paths); N = sub["total_states"]
lens = np.array([p["response_length"] for p in paths])
bounds = np.concatenate([[0], np.cumsum(lens)])

norms = np.empty((N, 4), np.float32)
for i, off, a, b, x in stream(paths):
    norms[off + a:off + b] = x.norm(dim=2).numpy()
med = np.stack([np.median(norms[bounds[i]:bounds[i + 1]], axis=0) for i in range(P)])
ratio = norms / np.repeat(med, lens, axis=0)
gflag = np.zeros(N, bool)
for l in GIANT_LAYERS:
    gflag |= ratio[:, l] > GIANT_RATIO
assert gflag.sum() == 87

S1 = np.zeros((4, D)); S2 = np.zeros((4, D)); G1 = np.zeros((4, D)); G2 = np.zeros((4, D)); n = 0
for i, off, a, b, x in stream(paths):
    gf = torch.from_numpy(gflag[off + a:off + b])
    n += int((~gf).sum())
    for l in range(4):
        u = x[:, l, :].double(); u = u / u.norm(dim=1, keepdim=True)
        S1[l] += u[~gf].sum(0).numpy(); S2[l] += (u[~gf] ** 2).sum(0).numpy()
        if gf.any():
            G1[l] += u[gf].sum(0).numpy(); G2[l] += (u[gf] ** 2).sum(0).numpy()
mean = S1 / n; var = S2 / n - mean ** 2
assert (var > 0).all()
std = np.sqrt(var)
mean_g = (S1 + G1) / (n + 87); std_g = np.sqrt((S2 + G2) / (n + 87) - mean_g ** 2)
np.savez(PROJECT / "outputs/zu_stats_100.npz", mean_u=mean.astype(np.float32), std_u=std.astype(np.float32), layers=np.array(LAYERS))
res = {"n_states_used": n, "layers": {}}
for l, L in enumerate(LAYERS):
    rs = np.abs(std_g[l] / std[l] - 1)
    res["layers"][str(L)] = {
        "std_min/median/max": [float(std[l].min()), float(np.median(std[l])), float(std[l].max())],
        "if_giants_included: std relative change median/max": [float(np.median(rs)), float(rs.max())],
        "if_giants_included: mean shift in std units median/max": [float(np.median(np.abs(mean_g[l] - mean[l]) / std[l])), float((np.abs(mean_g[l] - mean[l]) / std[l]).max())],
    }
(PROJECT / "outputs/zu_stats_100.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
