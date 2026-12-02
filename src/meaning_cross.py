"""PILOT (layer 20): do crossings of SMOOTHED lines mean anything? (the earlier pilot used raw lines.) READ-ONLY. 4 paths (64, 80, 12, 82; 14,708 segments), window w in {1, 21, 101}:
both the 2D line and the high-dimensional line are smoothed with the same moving average (as the app's smoothing slider does). For every crossing of two smoothed 2D segments the two points are rebuilt on the smoothed high-dimensional line
and their distance is measured. Baselines: random smoothed segments / true-neighbour segments (as before). Output outputs/meaning_cross_L20.json. Run: .venv-dr/bin/python -W ignore src/meaning_cross.py"""
import json, time
import numpy as np
T0 = time.time(); log = lambda *a: print(f"[{time.time()-T0:4.0f}s]", *a, flush=True)
D = 5120; P = json.load(open("outputs/subset_100.json"))["paths"]; lens = np.array([p["response_length"] for p in P]); off = np.concatenate([[0], np.cumsum(lens)]); N = int(off[-1]); chosen = [64, 80, 12, 82]
pool = np.memmap("outputs/work/ctx_zu_L20.f32", dtype=np.float32, mode="r", shape=(N, D)); knn = np.load("outputs/knn_zu_L20_idx.npy", mmap_mode="r"); rng = np.random.default_rng(0)
def smooth(a, w):   # centred moving average, window truncated at the ends (same as the app)
    if w <= 1: return a.astype(np.float64)
    h = (w - 1) // 2; c = np.vstack([np.zeros((1, a.shape[1])), np.cumsum(a, axis=0, dtype=np.float64)]); T = len(a); k = np.arange(T); lo = np.maximum(0, k - h); hi = np.minimum(T - 1, k + h)
    return (c[hi + 1] - c[lo]) / (hi - lo + 1)[:, None]
res = {"windows": {}}; pc = lambda v: [round(float(np.percentile(v, p)), 3) for p in (5, 25, 50, 75, 95)]
gid = np.concatenate([np.arange(off[p], off[p + 1]) for p in chosen]); pth = np.concatenate([np.full(lens[p], p) for p in chosen]); row = {int(g): k for k, g in enumerate(gid)}
for w in (1, 21, 101):
    Z = np.empty((len(gid), D), np.float32); Yall = {m: np.empty((len(gid), 2)) for m in ("pca", "umap", "tsne")}; o = 0
    for p in chosen:
        T = lens[p]; Z[o:o + T] = smooth(np.asarray(pool[off[p]:off[p + 1]]), w)
        for m in Yall: Yall[m][o:o + T] = smooth(np.load(f"outputs/layout_L20_{m}.npy", mmap_mode="r")[off[p]:off[p + 1]].astype(np.float64), w)
        o += T
    is_last = np.r_[pth[1:] != pth[:-1], True]; sr = np.flatnonzero(~is_last); n = len(sr); sp = pth[sr]; sg = gid[sr]; seg_of_gid = {int(g): k for k, g in enumerate(sg)}
    def hd(i, a, j, b):
        out = np.empty(len(i))
        for s in range(0, len(i), 2000):
            sl = slice(s, s + 2000); pa = Z[sr[i[sl]]] * (1 - a[sl, None]) + Z[sr[i[sl]] + 1] * a[sl, None]; pb = Z[sr[j[sl]]] * (1 - b[sl, None]) + Z[sr[j[sl]] + 1] * b[sl, None]; out[sl] = np.linalg.norm(pa - pb, axis=1)
        return out
    M = 20000; i = rng.integers(0, n, M); j = rng.integers(0, n, M); okp = (i != j) & ~((sp[i] == sp[j]) & (np.abs(sg[i] - sg[j]) <= 1)); d_rand = hd(i[okp], rng.random(okp.sum()), j[okp], rng.random(okp.sum()))
    pi, pj = [], []
    for k in rng.permutation(n)[:40000]:
        g = int(sg[k]); nbr = int(knn[g, rng.integers(0, 5)]); kk = seg_of_gid.get(nbr)
        if kk is not None and not (sp[kk] == sp[k] and abs(nbr - g) <= 1): pi.append(k); pj.append(kk)
        if len(pi) >= M: break
    d_nb = hd(np.array(pi), rng.random(len(pi)), np.array(pj), rng.random(len(pi))); thr_nb, thr_rand = np.median(d_nb), np.median(d_rand)
    ent = {"baseline_random_median": round(float(thr_rand), 3), "baseline_true_neighbour_median": round(float(thr_nb), 3), "random_pairs_below_true_neighbour_median": round(float((d_rand < thr_nb).mean()), 3), "true_neighbour_pairs_above_random_median": round(float((d_nb > thr_rand).mean()), 3), "layouts": {}}
    for m, Y in Yall.items():
        P0 = Y[sr]; P1 = Y[sr + 1]; R = P1 - P0; CI, CJ, CA, CB = [], [], [], []
        for s in range(0, n, 300):
            I = np.arange(s, min(s + 300, n)); r = R[I][:, None, :]; sv = R[None]; qp = P0[None] - P0[I][:, None, :]; den = r[..., 0] * sv[..., 1] - r[..., 1] * sv[..., 0]
            with np.errstate(divide="ignore", invalid="ignore"): t = (qp[..., 0] * sv[..., 1] - qp[..., 1] * sv[..., 0]) / den; u = (qp[..., 0] * r[..., 1] - qp[..., 1] * r[..., 0]) / den
            hit = (den != 0) & (t > 0) & (t < 1) & (u > 0) & (u < 1) & (np.arange(n)[None] > I[:, None]); hit &= ~((sp[I][:, None] == sp[None]) & (np.abs(sg[I][:, None] - sg[None]) <= 1)); ii, jj = np.nonzero(hit); CI.append(I[ii]); CJ.append(jj); CA.append(t[ii, jj]); CB.append(u[ii, jj])
        CI, CJ, CA, CB = map(np.concatenate, (CI, CJ, CA, CB)); nc = len(CI)
        if nc:
            sm_ = rng.permutation(nc)[:20000]; d = hd(CI[sm_], CA[sm_], CJ[sm_], CB[sm_]); ent["layouts"][m] = {"crossings": int(nc), "per_segment": round(2 * nc / n, 1), "segments_without_crossing": round(float(1 - np.unique(np.r_[CI, CJ]).size / n), 3), "distance_pct_5_25_50_75_95": pc(d),
                                                                                                                       "share_below_true_neighbour_median": round(float((d < thr_nb).mean()), 3), "share_above_random_median": round(float((d > thr_rand).mean()), 3)}
        else: ent["layouts"][m] = {"crossings": 0}
        log("w", w, m, ent["layouts"][m])
    res["windows"][str(w)] = ent
json.dump(res, open("outputs/meaning_cross_L20.json", "w"), indent=1); log("done")
