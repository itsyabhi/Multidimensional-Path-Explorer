"""READ-ONLY: do the 87 giant states change the PCA directions under the chosen preparation zu?
zu: u = x/||x||; w = (u - mean_u)/std_u; result = w/||w||   (mean_u, std_u from outputs/zu_stats_100.npz, giants excluded).
Sample = <=300 non-giant states per path (seed 0, as before, ~29,928 states). Two PCA fits per layer:
  without = sample only;  with = sample + the 87 giants (this gives giants ~0.3% weight, far MORE than their true 0.02%,
  so it is a deliberately strict test).
Measures: overlap of top-k directions (k=2,5,50; 1 = identical, via ||V1' V2||_F^2 / k), cosine between matching
components 1-5, variance shares, and where the giants land on the 'without' PCA (top-2 coordinates in units of the
normal states' spread, and distance in the top-50 space vs normal states).
Output: outputs/test_giants_pca_100.json   Run: RUN/.venv/bin/python -W ignore src/test_giants_pca.py
"""
import json
import numpy as np
import torch
from verify_centring import stream, PROJECT, SUBSET, LAYERS, GIANT_RATIO, GIANT_LAYERS, PER_PATH

sub = json.loads(SUBSET.read_text())
paths = sub["paths"]; P = len(paths); N = sub["total_states"]
lens = np.array([p["response_length"] for p in paths])
bounds = np.concatenate([[0], np.cumsum(lens)])
z = np.load(PROJECT / "outputs/zu_stats_100.npz")
mean_u = torch.from_numpy(z["mean_u"]).float(); std_u = torch.from_numpy(z["std_u"]).float()
unit = lambda v: v / v.norm(dim=-1, keepdim=True)
zu = lambda x, l: unit((unit(x) - mean_u[l]) / std_u[l])

norms = np.empty((N, 4), np.float32)
for i, off, a, b, x in stream(paths):
    norms[off + a:off + b] = x.norm(dim=2).numpy()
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
samp, gi = [], []
for i, off, a, b, x in stream(paths):
    sf = sflag[off + a:off + b]; gf = gflag[off + a:off + b]
    if sf.any(): samp.append(x[torch.from_numpy(sf)].clone())
    if gf.any(): gi.append(x[torch.from_numpy(gf)].clone())
SX = torch.cat(samp); GX = torch.cat(gi); del samp
print("sample", tuple(SX.shape), "giants", tuple(GX.shape), flush=True)


def fit(M):
    X = M.double(); mu = X.mean(0, keepdim=True); X = X - mu
    w, v = torch.linalg.eigh((X.T @ X) / (X.shape[0] - 1))
    w = torch.flip(w, [0]).clamp_min(0); v = torch.flip(v, [1])
    return w, v, mu


res = {"sample": int(SX.shape[0]), "giant_weight_in_with_fit": float(87 / (SX.shape[0] + 87)), "layers": {}}
for l, L in enumerate(LAYERS):
    A = zu(SX[:, l, :], l); G = zu(GX[:, l, :], l)
    w0, v0, mu0 = fit(A)
    w1, v1, _ = fit(torch.cat([A, G]))
    r = {}
    for k in (2, 5, 50):
        r[f"top{k}_subspace_overlap (1=identical)"] = round(float((v0[:, :k].T @ v1[:, :k]).pow(2).sum() / k), 4)
    r["cos_matching_components_1to5"] = [round(float((v0[:, j] * v1[:, j]).sum().abs()), 4) for j in range(5)]
    r["variance_share_pc1_pc2 without"] = [round(float(w0[j] / w0.sum()), 4) for j in range(2)]
    r["variance_share_pc1_pc2 with"] = [round(float(w1[j] / w1.sum()), 4) for j in range(2)]
    # where do giants land on the 'without' PCA?
    ca = ((A.double() - mu0) @ v0[:, :50]); cg = ((G.double() - mu0) @ v0[:, :50])
    sd = ca[:, :2].std(0)
    zg = (cg[:, :2] / sd).abs(); za = (ca[:, :2] / sd).abs()
    r["giants_top2_coords_in_normal_std_units: median |PC1|,|PC2|"] = [round(float(zg[:, j].median()), 3) for j in range(2)]
    r["giants_top2: max |PC1|,|PC2|"] = [round(float(zg[:, j].max()), 3) for j in range(2)]
    r["normal_states_top2: p99 |PC1|,|PC2|"] = [round(float(np.percentile(za[:, j].numpy(), 99)), 3) for j in range(2)]
    dn = ca.norm(dim=1); dg = cg.norm(dim=1)
    r["dist_in_top50_space giants min/median/max"] = [round(float(dg.min()), 4), round(float(dg.median()), 4), round(float(dg.max()), 4)]
    r["dist_in_top50_space normal p50/p99/max"] = [round(float(v), 4) for v in np.percentile(dn.numpy(), [50, 99, 100])]
    r["giants_spread_in_top50_space (median dist to their own centroid)"] = round(float((cg - cg.mean(0)).norm(dim=1).median()), 4)
    res["layers"][str(L)] = r
    print(L, json.dumps(r), flush=True)
(PROJECT / "outputs/test_giants_pca_100.json").write_text(json.dumps(res, indent=1))
