"""PILOT (layer 20): is a CROSSING more informative than mere 2D PROXIMITY? (fair null for the crossing check) READ-ONLY. 4 paths (64, 80, 12, 82), smoothing windows 21 and 101 (both lines smoothed).
For sampled crossings (point on segment i at parameter a): distance in the real space to the point on segment j at the crossing (the crossing pair) versus to the nearest OTHER smoothed point of the picture (a near-miss: close in 2D, not crossing),
with positions near the crossing segments in the same path excluded. Shares below the typical true-neighbour distance at that smoothing. Output outputs/meaning_cross_fair_L20.json. Run: .venv-dr/bin/python -W ignore src/meaning_cross_fair.py"""
import json, time
import numpy as np
from scipy.spatial import cKDTree
T0 = time.time(); log = lambda *a: print(f"[{time.time()-T0:4.0f}s]", *a, flush=True)
D = 5120; P = json.load(open("outputs/subset_100.json"))["paths"]; lens = np.array([p["response_length"] for p in P]); off = np.concatenate([[0], np.cumsum(lens)]); N = int(off[-1]); chosen = [64, 80, 12, 82]
pool = np.memmap("outputs/work/ctx_zu_L20.f32", dtype=np.float32, mode="r", shape=(N, D)); knn = np.load("outputs/knn_zu_L20_idx.npy", mmap_mode="r"); rng = np.random.default_rng(0)
def smooth(a, w):
    h = (w - 1) // 2; c = np.vstack([np.zeros((1, a.shape[1])), np.cumsum(a, axis=0, dtype=np.float64)]); T = len(a); k = np.arange(T); lo = np.maximum(0, k - h); hi = np.minimum(T - 1, k + h); return (c[hi + 1] - c[lo]) / (hi - lo + 1)[:, None]
gid = np.concatenate([np.arange(off[p], off[p + 1]) for p in chosen]); pth = np.concatenate([np.full(lens[p], p) for p in chosen]); pos_in = np.concatenate([np.arange(lens[p]) for p in chosen]); res = {}
for w in (21, 101):
    Z = np.empty((len(gid), D), np.float32); Y = {m: np.empty((len(gid), 2)) for m in ("pca", "umap", "tsne")}; o = 0
    for p in chosen:
        T = lens[p]; Z[o:o + T] = smooth(np.asarray(pool[off[p]:off[p + 1]]), w)
        for m in Y: Y[m][o:o + T] = smooth(np.load(f"outputs/layout_L20_{m}.npy", mmap_mode="r")[off[p]:off[p + 1]].astype(np.float64), w)
        o += T
    is_last = np.r_[pth[1:] != pth[:-1], True]; sr = np.flatnonzero(~is_last); n = len(sr); sp = pth[sr]; sg = gid[sr]; seg_of = {int(g): k for k, g in enumerate(sg)}
    # true-neighbour baseline distance (typical real-space distance of true neighbours at this smoothing): states g and a true neighbour, same positions
    tn = []
    for k in rng.permutation(n)[:30000]:
        g = int(sg[k]); nb = int(knn[g, rng.integers(0, 5)]); r2 = seg_of.get(nb)
        if r2 is not None and not (sp[r2] == sp[k] and abs(nb - g) <= 1): tn.append(np.linalg.norm(Z[sr[k]] - Z[sr[r2]]))
        if len(tn) >= 10000: break
    thr = float(np.median(tn)); ent = {"true_neighbour_median_distance": round(thr, 3), "layouts": {}}
    for m, YY in Y.items():
        P0 = YY[sr]; P1 = YY[sr + 1]; R = P1 - P0; CI, CJ, CA, CB = [], [], [], []
        for s in range(0, n, 300):
            I = np.arange(s, min(s + 300, n)); r = R[I][:, None, :]; sv = R[None]; qp = P0[None] - P0[I][:, None, :]; den = r[..., 0] * sv[..., 1] - r[..., 1] * sv[..., 0]
            with np.errstate(divide="ignore", invalid="ignore"): t = (qp[..., 0] * sv[..., 1] - qp[..., 1] * sv[..., 0]) / den; u = (qp[..., 0] * r[..., 1] - qp[..., 1] * r[..., 0]) / den
            hit = (den != 0) & (t > 0) & (t < 1) & (u > 0) & (u < 1) & (np.arange(n)[None] > I[:, None]); hit &= ~((sp[I][:, None] == sp[None]) & (np.abs(sg[I][:, None] - sg[None]) <= 1)); ii, jj = np.nonzero(hit); CI.append(I[ii]); CJ.append(jj); CA.append(t[ii, jj]); CB.append(u[ii, jj])
        CI, CJ, CA, CB = map(np.concatenate, (CI, CJ, CA, CB)); pick = rng.permutation(len(CI))[:5000]; CI, CJ, CA, CB = CI[pick], CJ[pick], CA[pick], CB[pick]
        pa = Z[sr[CI]] * (1 - CA[:, None]) + Z[sr[CI] + 1] * CA[:, None]; pb = Z[sr[CJ]] * (1 - CB[:, None]) + Z[sr[CJ] + 1] * CB[:, None]; dc = np.linalg.norm(pa - pb, axis=1)
        loc = P0[CI] + (P1[CI] - P0[CI]) * CA[:, None]; tree = cKDTree(YY); _, nbr = tree.query(loc, k=40); dn = np.full(len(CI), np.nan)
        for q in range(len(CI)):
            gi, gj = sr[CI[q]], sr[CJ[q]]
            for c in nbr[q]:
                if (pth[c] == pth[gi] and abs(pos_in[c] - pos_in[gi]) <= 5) or (pth[c] == pth[gj] and abs(pos_in[c] - pos_in[gj]) <= 5): continue
                dn[q] = np.linalg.norm(pa[q] - Z[c]); break
        ok = np.isfinite(dn); ent["layouts"][m] = {"crossings_used": int(ok.sum()), "crossing_median_distance": round(float(np.median(dc[ok])), 3), "near_miss_median_distance": round(float(np.median(dn[ok])), 3), "crossing_share_below_true_neighbour_median": round(float((dc[ok] < thr).mean()), 3), "near_miss_share_below_true_neighbour_median": round(float((dn[ok] < thr).mean()), 3)}
        log("w", w, m, ent["layouts"][m])
    res[str(w)] = ent
json.dump(res, open("outputs/meaning_cross_fair_L20.json", "w"), indent=1); log("done")
