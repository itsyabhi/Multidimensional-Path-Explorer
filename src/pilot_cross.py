"""PILOT: crossings of path segments in the layer-20 pictures, among the 4 pilot paths (14,708 segments). READ-ONLY.
For every pair of segments (not adjacent in the same path) that cross in the picture: crossing parameters a, b along the two segments; the two points are rebuilt in the full 5,120-number
zu space by linear interpolation along the segments (as the paper does) and their distance is measured. Baselines for what such a distance looks like:
  random   = two random segments with random positions (what a crossing would look like if the crossing place carried no information)
  true-nb  = a segment and the segment of one of its 5 true neighbours (exact lists), random positions (what a real meeting looks like)
Output outputs/pilot_cross_L20.json
Run: .venv-dr/bin/python -W ignore src/pilot_cross.py"""
import json, time, numpy as np
T0 = time.time(); log = lambda *a: print(f"[{time.time()-T0:5.0f}s]", *a, flush=True)
Z = np.load("outputs/work/cross_pilot_Z_L20.npy"); gids = np.load("outputs/work/cross_pilot_gids.npy"); L = 20
sub = json.load(open("outputs/subset_100.json"))["paths"]; lens = np.array([p["response_length"] for p in sub]); bounds = np.concatenate([[0], np.cumsum(lens)])
pth = np.searchsorted(bounds, gids, side="right") - 1; is_last = np.r_[pth[1:] != pth[:-1], True]
seg_row = np.flatnonzero(~is_last); n = len(seg_row); seg_path = pth[seg_row]; seg_gid = gids[seg_row]   # segment k = row seg_row[k] -> row+1
assert np.allclose(np.linalg.norm(Z[:50], axis=1), 1, atol=1e-3)
knn = np.load(f"outputs/knn_zu_L{L}_idx.npy", mmap_mode="r"); rng = np.random.default_rng(0)
gid2seg = {int(g): k for k, g in enumerate(seg_gid)}
def hd_dist(i, a, j, b):
    out = np.empty(len(i))
    for s in range(0, len(i), 2000):
        sl = slice(s, s + 2000)
        pa = Z[seg_row[i[sl]]] * (1 - a[sl, None]) + Z[seg_row[i[sl]] + 1] * a[sl, None]; pb = Z[seg_row[j[sl]]] * (1 - b[sl, None]) + Z[seg_row[j[sl]] + 1] * b[sl, None]
        out[sl] = np.linalg.norm(pa - pb, axis=1)
    return out
pc = lambda v: [round(float(np.percentile(v, p)), 3) for p in (5, 25, 50, 75, 95)]
# baselines
M = 20000; i = rng.integers(0, n, M); j = rng.integers(0, n, M); ok = (i != j) & ~((seg_path[i] == seg_path[j]) & (np.abs(seg_gid[i] - seg_gid[j]) <= 1)); i, j = i[ok], j[ok]
d_rand = hd_dist(i, rng.random(len(i)), j, rng.random(len(i)))
pi, pj = [], []
for k in rng.permutation(n)[:40000]:
    g = int(seg_gid[k]); nb = int(knn[g, rng.integers(0, 5)]); kk = gid2seg.get(nb)
    if kk is not None and not (seg_path[kk] == seg_path[k] and abs(nb - g) <= 1): pi.append(k); pj.append(kk)
    if len(pi) >= M: break
pi, pj = np.array(pi), np.array(pj); d_nb = hd_dist(pi, rng.random(len(pi)), pj, rng.random(len(pi)))
res = {"n_segments": int(n), "baseline_random_distance_pct_5_25_50_75_95": pc(d_rand), "baseline_true_neighbour_distance_pct_5_25_50_75_95": pc(d_nb), "layouts": {}}
log("baselines", res["baseline_random_distance_pct_5_25_50_75_95"], res["baseline_true_neighbour_distance_pct_5_25_50_75_95"])
thr_nb, thr_rand = np.median(d_nb), np.median(d_rand)
for m in ("pca", "umap", "tsne"):
    Y = np.load(f"outputs/layout_L{L}_{m}.npy").astype(np.float64)[gids]; P0 = Y[seg_row]; P1 = Y[seg_row + 1]; R = P1 - P0
    seglen = np.linalg.norm(R, axis=1); span = np.median(np.linalg.norm(Y[rng.integers(0, len(Y), 5000)] - Y[rng.integers(0, len(Y), 5000)], axis=1))
    CI, CJ, CA, CB = [], [], [], []; cnt = np.zeros(n, np.int64)
    for s in range(0, n, 300):
        I = np.arange(s, min(s + 300, n)); r = R[I][:, None, :]; sv = R[None, :, :]; qp = P0[None, :, :] - P0[I][:, None, :]
        den = r[..., 0] * sv[..., 1] - r[..., 1] * sv[..., 0]; t = (qp[..., 0] * sv[..., 1] - qp[..., 1] * sv[..., 0]) / den; u = (qp[..., 0] * r[..., 1] - qp[..., 1] * r[..., 0]) / den
        hit = (den != 0) & (t > 0) & (t < 1) & (u > 0) & (u < 1) & (np.arange(n)[None, :] > I[:, None])
        same = (seg_path[I][:, None] == seg_path[None, :]) & (np.abs(seg_gid[I][:, None] - seg_gid[None, :]) <= 1); hit &= ~same
        ii, jj = np.nonzero(hit); CI.append(I[ii]); CJ.append(jj); CA.append(t[ii, jj]); CB.append(u[ii, jj])
    CI, CJ, CA, CB = map(np.concatenate, (CI, CJ, CA, CB)); nc = len(CI); np.add.at(cnt, CI, 1); np.add.at(cnt, CJ, 1)
    samp = rng.permutation(nc)[:20000]; d = hd_dist(CI[samp], CA[samp], CJ[samp], CB[samp])
    r = {"segment_length_median_over_median_random_pair_distance_in_picture": round(float(np.median(seglen) / span), 4), "n_crossings": int(nc), "crossings_per_segment": round(2 * nc / n, 2),
         "share_between_different_paths": round(float((seg_path[CI] != seg_path[CJ]).mean()), 3), "segments_with_0_crossings": round(float((cnt == 0).mean()), 3),
         "crossing_hd_distance_pct_5_25_50_75_95": pc(d), "share_crossings_below_true_neighbour_median": round(float((d < thr_nb).mean()), 3), "share_crossings_above_random_median": round(float((d > thr_rand).mean()), 3)}
    res["layouts"][m] = r; log(m, r)
json.dump(res, open("outputs/pilot_cross_L20.json", "w"), indent=1); log("done")
