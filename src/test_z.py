"""READ-ONLY test of the paper's preprocessing (per-dimension z-score) against option c, on the 100-path subset.

Variants (all computed per layer; giants = the 87 flagged states, EXCLUDED when measuring mean/std):
  a   u = x/||x||                                   (normalize only)
  c   unit(u - m_unit)                              (the chosen option; centre from centres_100.npz)
  z   unit((x - mean_d) / std_d)                    (paper's z-score on raw x, then length 1)
  zu  unit((u - mean_u,d) / std_u,d)                (length 1, then z-score on unit vectors, then length 1)
  zr  (x - mean_d) / std_d                          (paper-exact: z-score only, plain Euclidean, no length-1 step)
Checks:
  S  stability of mean/std (even-path half vs odd-path half) and effect of giants on std
  W  low-std dimensions: how much weight they get (paper's warning), BF16 rounding step relative to std
  P  PCA on the seeded sample (<=300 non-giant states per path, seed 0 as in verify_centring.py): PC1/top5/top50, loading on dim 731
  G  where the 87 giants fall: distance from sample centroid / normal-state distance
  K  full-pool kNN (2000 random questions, seed 2, k=10, all 438,161 states): overlap between variants, same-path share
  T  time structure: consecutive vs far-apart distance ratio; divisor (pre-normalisation length) stats
Output: outputs/test_z_100.json     Run: RUN/.venv/bin/python -W ignore src/test_z.py
"""
import json
import time

import numpy as np
import torch
from verify_centring import stream, pca_stats, PROJECT, SUBSET, LAYERS, DIM, GIANT_RATIO, GIANT_LAYERS, PER_PATH

D = 5120
NQ = 2000
K = 10
VARS = ["a", "c", "z", "zu", "zr"]
T0 = time.time()
OUT = PROJECT / "outputs/test_z_100.json"


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def unit(v):
    return v / v.norm(dim=-1, keepdim=True)


def main():
    sub = json.loads(SUBSET.read_text())
    paths = sub["paths"]
    P = len(paths)
    N = sub["total_states"]
    lens = np.array([p["response_length"] for p in paths])
    bounds = np.concatenate([[0], np.cumsum(lens)])
    cen = np.load(PROJECT / "outputs/centres_100.npz")
    mu_c = [torch.from_numpy(cen["m_unit"][l]).float() for l in range(4)]

    # ---- pass 1: norms -> giant flags (same rule as verify_centring.py)
    norms = np.empty((N, 4), np.float32)
    for i, off, a, b, x in stream(paths):
        norms[off + a:off + b] = x.norm(dim=2).numpy()
    med = np.stack([np.median(norms[bounds[i]:bounds[i + 1]], axis=0) for i in range(P)])
    ratio = norms / np.repeat(med, lens, axis=0)
    giant_flag = np.zeros(N, bool)
    for l in GIANT_LAYERS:
        giant_flag |= ratio[:, l] > GIANT_RATIO
    assert giant_flag.sum() == 87, giant_flag.sum()
    log("pass1 done; giants:", int(giant_flag.sum()))

    # ---- pass 2: per-dimension sums WITHOUT giants (even/odd path halves), plus sample + giant rows
    S1 = np.zeros((2, 4, D)); S2 = np.zeros((2, 4, D)); U1 = np.zeros((2, 4, D)); U2 = np.zeros((2, 4, D)); cnt = np.zeros(2)
    rng = np.random.default_rng(0)
    sample_flag = np.zeros(N, bool)
    for i in range(P):
        idx = np.arange(bounds[i], bounds[i + 1])
        idx = idx[~giant_flag[idx]]
        take = idx if len(idx) <= PER_PATH else rng.choice(idx, PER_PATH, replace=False)
        sample_flag[take] = True
    samp, giant_rows, giant_g = [], [], []
    for i, off, a, b, x in stream(paths):
        gf = giant_flag[off + a:off + b]; sf = sample_flag[off + a:off + b]
        par = i % 2
        xs = x[torch.from_numpy(~gf)]
        cnt[par] += xs.shape[0]
        for l in range(4):
            xl = xs[:, l, :].double()
            S1[par, l] += xl.sum(0).numpy(); S2[par, l] += (xl * xl).sum(0).numpy()
            ul = xl / xl.norm(dim=1, keepdim=True)
            U1[par, l] += ul.sum(0).numpy(); U2[par, l] += (ul * ul).sum(0).numpy()
        if sf.any():
            samp.append(x[torch.from_numpy(sf)].clone())
        if gf.any():
            giant_rows.append(x[torch.from_numpy(gf)].clone()); giant_g.append(np.nonzero(gf)[0] + off + a)
    SX = torch.cat(samp); del samp
    GX = torch.cat(giant_rows); giant_g = np.concatenate(giant_g)
    assert GX.shape[0] == 87
    log("pass2 done; sample", tuple(SX.shape))

    n_all = cnt.sum()
    def stats(A1, A2, n):
        m = A1 / n; v = A2 / n - m ** 2
        assert (v > 0).all(), "non-positive variance"
        return m, np.sqrt(v)
    mz, sz, mzu, szu = [], [], [], []
    res = {"n_states_used_for_stats": int(n_all), "layers": {}}
    for l, L in enumerate(LAYERS):
        m, s = stats(S1[:, l].sum(0), S2[:, l].sum(0), n_all)
        mu_, su_ = stats(U1[:, l].sum(0), U2[:, l].sum(0), n_all)
        mz.append(torch.from_numpy(m).float()); sz.append(torch.from_numpy(s).float())
        mzu.append(torch.from_numpy(mu_).float()); szu.append(torch.from_numpy(su_).float())
        r = {}
        # S: stability
        m0, s0 = stats(S1[0, l], S2[0, l], cnt[0]); m1, s1 = stats(S1[1, l], S2[1, l], cnt[1])
        rs = np.abs(s0 / s1 - 1)
        r["S_std_half_vs_half_relative_diff median/p99/max"] = [float(np.median(rs)), float(np.percentile(rs, 99)), float(rs.max())]
        r["S_corr_log_std_halves"] = float(np.corrcoef(np.log(s0), np.log(s1))[0, 1])
        sh = np.abs(m0 - m1) / s
        r["S_mean_shift_in_std_units median/p99/max"] = [float(np.median(sh)), float(np.percentile(sh, 99)), float(sh.max())]
        # S: giants' effect on std (add the 87 giant rows back)
        gl = GX[:, l, :].double().numpy()
        n2 = n_all + len(gl)
        m_g, s_g = stats(S1[:, l].sum(0) + gl.sum(0), S2[:, l].sum(0) + (gl ** 2).sum(0), n2)
        rg = s_g / s
        r["S_giants_std_inflation_factor dim731 / median over dims / max over dims"] = [float(rg[DIM]), float(np.median(rg)), float(rg.max())]
        # W: spread of per-dimension std, rounding
        r["W_std percentiles min/p1/p50/p99/max"] = [float(v) for v in np.percentile(s, [0, 1, 50, 99, 100])]
        r["W_std_dim731_and_its_rank_from_top"] = [float(s[DIM]), int((s > s[DIM]).sum()) + 1]
        q = np.abs(m) / s / 256.0     # BF16 rounding step ~ |value|*2^-8; relative to std (rough, uses the mean as the typical value)
        r["W_bf16_step_over_std percentiles p50/p99/max"] = [float(v) for v in np.percentile(q, [50, 99, 100])]
        r["W_dims_with_bf16_step_over_std>0.1 (diagnostic count)"] = int((q > 0.1).sum())
        r["W_|mean|/std percentiles p50/p99/max"] = [float(v) for v in np.percentile(np.abs(m) / s, [50, 99, 100])]
        res["layers"][str(L)] = r
    log("stats done")

    # prepare functions (float32 torch)
    def prep(name, xl, l, raw=False):
        if name == "a":
            return unit(xl)
        if name == "c":
            return unit(unit(xl) - mu_c[l])
        if name == "z":
            return unit((xl - mz[l]) / sz[l])
        if name == "zu":
            return unit((unit(xl) - mzu[l]) / szu[l])
        if name == "zr":
            return (xl - mz[l]) / sz[l]
    def divisor(name, xl, l):
        if name == "z":
            return ((xl - mz[l]) / sz[l]).norm(dim=1)
        if name == "zu":
            return ((unit(xl) - mzu[l]) / szu[l]).norm(dim=1)
        if name == "c":
            return (unit(xl) - mu_c[l]).norm(dim=1)

    # ---- P, G, W on the sample
    for l, L in enumerate(LAYERS):
        X = SX[:, l, :].contiguous()
        low = torch.from_numpy(np.argsort(sz[l].numpy())[:D // 10])   # lowest-std 10% of dimensions
        r = res["layers"][str(L)]
        r["P_G_W"] = {}
        for v in VARS:
            M = prep(v, X, l)
            st = pca_stats(M)
            out = {k: round(st[k], 4) for k in ("pc1", "top5", "top50", "pc1_abs_loading_dim731")}
            share = ((M[:, low] ** 2).sum(1) / (M ** 2).sum(1))
            out["W_share_of_squared_length_in_lowest_std_10pct_dims median"] = round(float(share.median()), 5)
            cen_ = M.mean(0)
            dn = (M - cen_).norm(dim=1)
            out["normal_dist_to_centroid p50/p99/max"] = [round(float(v), 3) for v in np.percentile(dn.numpy(), [50, 99, 100])]
            if L in (20, 30):
                js = torch.tensor([j for j, g in enumerate(giant_g) if ratio[g, l] > GIANT_RATIO])
                GM = prep(v, GX[js, l, :], l)
                dg = (GM - cen_).norm(dim=1)
                out["G_giants_n"] = int(len(js))
                out["G_giant_dist_to_centroid min/median/max"] = [round(float(dg.min()), 3), round(float(dg.median()), 3), round(float(dg.max()), 3)]
            r["P_G_W"][v] = out
        del X
        log(f"P/G/W layer {L} done")
    OUT.write_text(json.dumps(res, indent=1))
    del SX

    # ---- pass 3: full-pool kNN + time structure + divisors
    rngq = np.random.default_rng(2)
    qidx = np.sort(rngq.choice(N, NQ, replace=False))
    rows = []
    for i, off, a, b, x in stream(paths):
        sel = qidx[(qidx >= off + a) & (qidx < off + b)] - (off + a)
        if len(sel):
            rows.append(x[torch.from_numpy(sel)].clone())
    Q = torch.cat(rows); assert Q.shape[0] == NQ
    Qp = {(l, v): prep(v, Q[:, l, :], l) for l in range(4) for v in VARS}
    Qn2 = {k: (m ** 2).sum(1) for k, m in Qp.items()}
    qg = torch.from_numpy(qidx)
    best_d = {k: torch.full((NQ, K), float("inf")) for k in Qp}
    best_i = {k: torch.full((NQ, K), -1, dtype=torch.long) for k in Qp}
    div = {(l, v): [] for l in range(4) for v in ("c", "z", "zu")}
    cons = {(l, v): [] for l in range(4) for v in VARS}
    far = {(l, v): [] for l in range(4) for v in VARS}
    prev = {}; last_path = -1
    for i, off, a, b, x in stream(paths):
        if i != last_path:
            prev = {}; last_path = i
        g0 = off + a
        gidx = torch.arange(g0, off + b)
        inr = ((qg >= g0) & (qg < off + b)).nonzero().flatten()
        for l in range(4):
            xl = x[:, l, :]
            for v in VARS:
                Pm = prep(v, xl, l)
                if v in ("c", "z", "zu"):
                    div[(l, v)].append(divisor(v, xl, l).numpy())
                d = Qn2[(l, v)].unsqueeze(1) + (Pm ** 2).sum(1).unsqueeze(0) - 2 * (Qp[(l, v)] @ Pm.T)
                if len(inr):
                    d[inr, (qg[inr] - g0)] = float("inf")
                alld = torch.cat([best_d[(l, v)], d], dim=1)
                alli = torch.cat([best_i[(l, v)], gidx.expand(NQ, -1)], dim=1)
                top = alld.topk(K, dim=1, largest=False)
                best_d[(l, v)] = top.values
                best_i[(l, v)] = alli.gather(1, top.indices)
                # time structure
                if (l, v) in prev:
                    first = (Pm[0] - prev[(l, v)]).norm().unsqueeze(0)
                else:
                    first = torch.empty(0)
                cons[(l, v)].append(torch.cat([first, (Pm[1:] - Pm[:-1]).norm(dim=1)]).numpy())
                n = Pm.shape[0]
                if n >= 100:
                    far[(l, v)].append((Pm - torch.roll(Pm, n // 2, 0)).norm(dim=1).numpy())
                prev[(l, v)] = Pm[-1].clone()
        if b == paths[i]["response_length"] and i % 10 == 9:
            log(f"pass3 path {i + 1}/{P}")

    path_of = lambda g: np.searchsorted(bounds, g, side="right") - 1
    qpath = path_of(qidx)
    pairs = [(p, q) for ii, p in enumerate(VARS) for q in VARS[ii + 1:]]
    for l, L in enumerate(LAYERS):
        r = res["layers"][str(L)]
        r["K_knn_overlap"] = {}
        for p, q in pairs:
            A = best_i[(l, p)]; B = best_i[(l, q)]
            ov = (A.unsqueeze(2) == B.unsqueeze(1)).any(2).float().sum(1) / K
            r["K_knn_overlap"][f"{p}-{q}"] = round(float(ov.mean()), 4)
        r["K_variants"] = {}
        for v in VARS:
            nb = best_i[(l, v)].numpy()
            same = path_of(nb) == qpath[:, None]
            near = same & (np.abs(nb - qidx[:, None]) <= 5)
            r["K_variants"][v] = {"frac_same_path": round(float(same.mean()), 4), "frac_within_5_tokens": round(float(near.mean()), 4)}
        r["T"] = {}
        for v in VARS:
            cs = np.concatenate(cons[(l, v)]); fs = np.concatenate(far[(l, v)])
            r["T"][v] = {"consecutive_over_far_ratio": round(float(np.median(cs) / np.median(fs)), 4)}
        for v in ("c", "z", "zu"):
            dd = np.concatenate(div[(l, v)])
            r["T"][v]["divisor min/p0.1/p50/p99.9/max"] = [round(float(t), 3) for t in (dd.min(), np.percentile(dd, 0.1), np.median(dd), np.percentile(dd, 99.9), dd.max())]
            r["T"][v]["divisor_max_over_median"] = round(float(dd.max() / np.median(dd)), 3)
        log(f"layer {L} overlap", r["K_knn_overlap"])
    OUT.write_text(json.dumps(res, indent=1))
    log("wrote", OUT)


if __name__ == "__main__":
    main()
