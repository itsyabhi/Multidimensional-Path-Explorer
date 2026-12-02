"""READ-ONLY: how much does squeezing the zu-prepared vectors to k PCA numbers (k = 50, 100, 200) change who is
whose neighbour, compared with all 5,120 numbers?
zu: u = x/||x||; w = (u - mean_u)/std_u; result = w/||w||  (outputs/zu_stats_100.npz).
PCA is fitted per layer on the sample (<=300 non-giant states per path, seed 0, plus the 87 giants; giants are used
as decided). Then 2000 random questions (seed 2) are compared with ALL 438,161 states, k_nn = 10, question excluded:
  full = Euclidean distance on the 5,120 numbers;  pca-k = Euclidean distance on the first k PCA coordinates.
Reported per layer: share of the true (full) 10 neighbours that the pca-k search also finds; share of neighbours in the
same path / within 5 tokens (full vs pca-k); share of variance kept by k components (sample).
Output: outputs/test_pca_k_100.json   Run: RUN/.venv/bin/python -W ignore src/test_pca_k.py
"""
import json
import sys
import time
import numpy as np
import torch
from verify_centring import stream, PROJECT, SUBSET, LAYERS, GIANT_RATIO, GIANT_LAYERS, PER_PATH

T0 = time.time()
KS = [50, 100, 200]
NQ, KNN = 2000, 10
log = lambda *a: print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)

sub = json.loads(SUBSET.read_text())
paths = sub["paths"]; P = len(paths); N = sub["total_states"]
lens = np.array([p["response_length"] for p in paths])
bounds = np.concatenate([[0], np.cumsum(lens)])
z = np.load(PROJECT / "outputs/zu_stats_100.npz")
mean_u = torch.from_numpy(z["mean_u"]).float(); std_u = torch.from_numpy(z["std_u"]).float()
unit = lambda v: v / v.norm(dim=-1, keepdim=True)
VARIANT = sys.argv[1] if len(sys.argv) > 1 else "zu"
assert VARIANT in ("zu", "c")
mu_c = torch.from_numpy(np.load(PROJECT / "outputs/centres_100.npz")["m_unit"]).float()
if VARIANT == "zu":
    zu = lambda x, l: unit((unit(x) - mean_u[l]) / std_u[l])
else:   # option c: unit, subtract unit mean, renormalise
    zu = lambda x, l: unit(unit(x) - mu_c[l])

norms = np.empty((N, 4), np.float32)
for i, off, a, b, x in stream(paths):
    norms[off + a:off + b] = x.norm(dim=2).numpy()
med = np.stack([np.median(norms[bounds[i]:bounds[i + 1]], axis=0) for i in range(P)])
ratio = norms / np.repeat(med, lens, axis=0)
gflag = np.zeros(N, bool)
for l in GIANT_LAYERS:
    gflag |= ratio[:, l] > GIANT_RATIO
assert gflag.sum() == 87
log("giants", int(gflag.sum()))

rng = np.random.default_rng(0)
sflag = np.zeros(N, bool)
for i in range(P):
    idx = np.arange(bounds[i], bounds[i + 1]); idx = idx[~gflag[idx]]
    sflag[idx if len(idx) <= PER_PATH else rng.choice(idx, PER_PATH, replace=False)] = True
rows = []
for i, off, a, b, x in stream(paths):
    m = torch.from_numpy(sflag[off + a:off + b] | gflag[off + a:off + b])
    if m.any(): rows.append(x[m].clone())
SX = torch.cat(rows); del rows
log("fit set", tuple(SX.shape))

mu, V, kept = [], [], []
for l in range(4):
    A = zu(SX[:, l, :], l).double()
    m = A.mean(0, keepdim=True); A = A - m
    w, v = torch.linalg.eigh((A.T @ A) / (A.shape[0] - 1))
    w = torch.flip(w, [0]).clamp_min(0); v = torch.flip(v, [1])[:, :max(KS)]
    mu.append(m[0].float()); V.append(v.float().contiguous())
    kept.append({k: round(float(w[:k].sum() / w.sum()), 4) for k in KS})
    del A
log("PCA fitted", kept)
del SX

qidx = np.sort(np.random.default_rng(2).choice(N, NQ, replace=False))
rows = []
for i, off, a, b, x in stream(paths):
    sel = qidx[(qidx >= off + a) & (qidx < off + b)] - (off + a)
    if len(sel): rows.append(x[torch.from_numpy(sel)].clone())
Q = torch.cat(rows); assert Q.shape[0] == NQ
qg = torch.from_numpy(qidx)
SP = ["full"] + KS


def proj(M, l, k):
    return (M - mu[l]) @ V[l][:, :k]


Qm = {l: zu(Q[:, l, :], l) for l in range(4)}
Qs = {(l, s): (Qm[l] if s == "full" else proj(Qm[l], l, s)) for l in range(4) for s in SP}
Qn = {k: (m ** 2).sum(1) for k, m in Qs.items()}
bd = {k: torch.full((NQ, KNN), float("inf")) for k in Qs}
bi = {k: torch.full((NQ, KNN), -1, dtype=torch.long) for k in Qs}
for i, off, a, b, x in stream(paths):
    g0 = off + a
    gidx = torch.arange(g0, off + b)
    inr = ((qg >= g0) & (qg < off + b)).nonzero().flatten()
    for l in range(4):
        Pm = zu(x[:, l, :], l)
        for s in SP:
            Ps = Pm if s == "full" else proj(Pm, l, s)
            d = Qn[(l, s)].unsqueeze(1) + (Ps ** 2).sum(1).unsqueeze(0) - 2 * (Qs[(l, s)] @ Ps.T)
            if len(inr): d[inr, (qg[inr] - g0)] = float("inf")
            top = torch.cat([bd[(l, s)], d], 1).topk(KNN, 1, largest=False)
            bi[(l, s)] = torch.cat([bi[(l, s)], gidx.expand(NQ, -1)], 1).gather(1, top.indices)
            bd[(l, s)] = top.values
    if b == paths[i]["response_length"] and i % 10 == 9:
        log(f"path {i + 1}/{P}")

path_of = lambda g: np.searchsorted(bounds, g, side="right") - 1
qp = path_of(qidx)
res = {"variant": VARIANT, "fit_set_states": int(sflag.sum() + gflag.sum()), "layers": {}}
for l, L in enumerate(LAYERS):
    r = {"variance_kept_by_k_components": {str(k): kept[l][k] for k in KS}, "neighbours_found_vs_full": {}, "temporal": {}}
    F = bi[(l, "full")]
    for s in SP:
        B = bi[(l, s)]
        if s != "full":
            r["neighbours_found_vs_full"][str(s)] = round(float((F.unsqueeze(2) == B.unsqueeze(1)).any(2).float().mean()), 4)
        nb = B.numpy(); same = path_of(nb) == qp[:, None]; near = same & (np.abs(nb - qidx[:, None]) <= 5)
        r["temporal"][str(s)] = {"same_path": round(float(same.mean()), 4), "within_5_tokens": round(float(near.mean()), 4)}
    res["layers"][str(L)] = r
    log(L, json.dumps(r))
(PROJECT / ("outputs/test_pca_k_100.json" if VARIANT == "zu" else "outputs/test_pca_k_c_100.json")).write_text(json.dumps(res, indent=1))
log("wrote")
