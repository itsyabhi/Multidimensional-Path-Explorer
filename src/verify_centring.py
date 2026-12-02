"""READ-ONLY verification of the centring question and of the earlier 'matmul warning' / 'dim 731' doubts.

Two streaming passes over the 100 subset paths (never writes under pilot/).
PASS 1 (all 438,161 states): norms, x[731], per-dim sums -> centres, per-path means,
        per-dimension variance of unit vectors, share of dim 731, giant-state gap.
        Cosine-to-global-mean computed with 4 different methods to explain the numpy warning.
PASS 2: seeded sample (<=300 normal states per path) + the flagged giant states (layers 20,30 only).
        Four preprocessing variants, per layer:
          a  normalize only                      u = x/||x||
          b  centre raw by m_raw, then normalize
          c  normalize, subtract m_unit, renormalize
          e  zero dimension 731, then normalize  (tests the 'one huge dimension' worry)
        For each: PCA variance shares (exact eigh), |PC1 loading on dim 731|,
        and k-NN agreement between variants in the full 5120-D space (k=10, 4000 sampled states).
Outputs: outputs/verify_centring_100.json, outputs/centres_100.npz
Run: RUN/.venv/bin/python src/verify_centring.py
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

PROJECT = Path(__file__).resolve().parent.parent
RUN = PROJECT / "Data/.local/share/llmvis-experiment/runs/pilot-16384-445c2fa33aff"
SUBSET = PROJECT / "outputs/subset_100.json"
OUT_JSON = PROJECT / "outputs/verify_centring_100.json"
OUT_NPZ = PROJECT / "outputs/centres_100.npz"
CHUNK = 1024
D = 5120
LAYERS = [10, 20, 30, 40]
DIM = 731
PER_PATH = 300
KNN_N = 4000
K = 10
GIANT_RATIO = 3.0          # DIAGNOSTIC only: lies inside the audit's gap (L20 next-largest 1.9, L30 1.5, giants >= 4.5)
GIANT_LAYERS = [1, 2]      # layer indices 20 and 30 (audit: giants only there)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def stream(paths):
    """Yield (path_index, offset, a, b, x[float32, c x 4 x D]) for every chunk."""
    off = 0
    for i, p in enumerate(paths):
        with safe_open(str(RUN / p["tensor_path"]), framework="pt", device="cpu") as f:
            if f.get_tensor("layer_numbers").tolist() != LAYERS:
                sys.exit("unexpected layers")
            sl = f.get_slice("residual")
            T = sl.get_shape()[0]
            if T != p["response_length"]:
                sys.exit("length mismatch")
            for a in range(0, T, CHUNK):
                b = min(a + CHUNK, T)
                x = sl[a:b].float()
                if not torch.isfinite(x).all():
                    sys.exit(f"non-finite in {p['sample_id']}")
                yield i, off, a, b, x
        off += T


def pca_stats(M):
    """M: [S,D] float32. Returns variance shares of PC1, top5, top50 and |PC1 loading on dim 731|."""
    X = M.double()
    X -= X.mean(0, keepdim=True)
    C = (X.T @ X) / (X.shape[0] - 1)
    w, v = torch.linalg.eigh(C)
    w = torch.flip(w, [0]).clamp_min(0)
    tot = float(w.sum())
    v1 = v[:, -1]
    return {"pc1": float(w[0] / tot), "top5": float(w[:5].sum() / tot), "top50": float(w[:50].sum() / tot),
            "pc1_abs_loading_dim731": float(v1[DIM].abs()), "total_variance": tot}


def main():
    sub = json.loads(SUBSET.read_text())
    paths = sub["paths"]
    P = len(paths)
    N = sub["total_states"]
    lens = np.array([p["response_length"] for p in paths])

    # ---------------- PASS 1 ----------------
    norms = np.empty((N, 4), np.float32)
    x731 = np.empty((N, 4), np.float32)
    pos = np.empty(N, np.int32)
    s_raw = np.zeros((4, D)); s_unit = np.zeros((4, D)); s_u2 = np.zeros((4, D)); s_abs = np.zeros((4, D))
    ppath = np.zeros((P, 4, D))
    for i, off, a, b, x in stream(paths):
        nrm = x.norm(dim=2)
        u = (x / nrm.unsqueeze(2)).double()
        s_raw += x.double().sum(0).numpy()
        us = u.sum(0).numpy(); s_unit += us; ppath[i] += us
        s_u2 += (u ** 2).sum(0).numpy()
        s_abs += x.abs().double().sum(0).numpy()
        norms[off + a:off + b] = nrm.numpy()
        x731[off + a:off + b] = x[:, :, DIM].numpy()
        pos[off + a:off + b] = np.arange(a, b)
        if a == 0 and i % 10 == 9:
            log(f"pass1 path {i + 1}/{P}")
    m_raw = s_raw / N
    m_unit = s_unit / N
    pmean = ppath / lens[:, None, None]
    var_d = s_u2 / N - m_unit ** 2
    np.savez(OUT_NPZ, m_raw=m_raw, m_unit=m_unit, path_mean_unit=pmean.astype(np.float32), layers=np.array(LAYERS))

    res = {"n_states": int(N), "layers": {}}
    bounds = np.concatenate([[0], np.cumsum(lens)])
    med = np.empty((P, 4))
    for i in range(P):
        med[i] = np.median(norms[bounds[i]:bounds[i + 1]], axis=0)
    ratio = norms / np.repeat(med, lens, axis=0)

    for l, L in enumerate(LAYERS):
        r = {}
        mu = float(np.linalg.norm(m_unit[l])); mr = float(np.linalg.norm(m_raw[l]))
        r["B_unit_mean_norm"] = mu
        r["A_rawmean_over_median_norm"] = mr / float(np.median(norms[:, l]))
        r["cos(m_raw, m_unit)"] = float(m_raw[l] @ m_unit[l] / (mr * mu))
        r["sum_E[u^2]_over_dims (must be 1)"] = float(s_u2[l].sum() / N)
        r["total_variance_unit (=1-mu^2 check)"] = [float(var_d[l].sum()), 1 - mu ** 2]
        order = np.argsort(-var_d[l])
        r["top5_dims_by_unit_variance"] = [[int(d), float(var_d[l, d] / var_d[l].sum())] for d in order[:5]]
        r["dim731_rank_by_unit_variance"] = int(np.where(order == DIM)[0][0]) + 1
        r["dim731_share_of_unit_variance"] = float(var_d[l, DIM] / var_d[l].sum())
        ordabs = np.argsort(-s_abs[l])
        r["top5_dims_by_mean_abs_raw"] = [int(d) for d in ordabs[:5]]
        r["dim731_rank_by_mean_abs_raw"] = int(np.where(ordabs == DIM)[0][0]) + 1
        r["m_unit[731]"] = float(m_unit[l, DIM])
        r["dim731_share_of_mean_sq"] = float(m_unit[l, DIM] ** 2 / mu ** 2)
        frac = (x731[:, l].astype(np.float64) ** 2) / (norms[:, l].astype(np.float64) ** 2)
        r["x731^2/||x||^2 p1/p50/p99"] = [float(v) for v in np.percentile(frac, [1, 50, 99])]
        r["fraction_x731_positive"] = float((x731[:, l] > 0).mean())
        r["x731^2/||x||^2 mean first10 tokens vs rest"] = [float(frac[pos < 10].mean()), float(frac[pos >= 10].mean())]
        r["corr(||x||, |x731|)"] = float(np.corrcoef(norms[:, l], np.abs(x731[:, l]))[0, 1])
        r["corr(||x||, ||x without 731||)"] = float(np.corrcoef(norms[:, l], np.sqrt(np.maximum(norms[:, l].astype(np.float64) ** 2 - x731[:, l].astype(np.float64) ** 2, 0)))[0, 1])
        # per-path mean cosine, four ways (explains the matmul warning)
        pm = pmean[:, l, :]; mm = m_unit[l]
        methods = {}
        with warnings.catch_warnings(record=True) as w1:
            warnings.simplefilter("always")
            d1 = pm @ mm
        methods["numpy_matmul"] = (d1, len(w1))
        with warnings.catch_warnings(record=True) as w2:
            warnings.simplefilter("always")
            d2 = np.einsum("pd,d->p", pm, mm)
        methods["einsum"] = (d2, len(w2))
        d3 = (torch.from_numpy(pm) @ torch.from_numpy(mm)).numpy()
        methods["torch_f64"] = (d3, 0)
        d4 = (pm * mm).sum(1)
        methods["manual_sum"] = (d4, 0)
        ref = d4
        r["matmul_check"] = {k: {"warnings_raised": nw, "max_abs_diff_vs_manual": float(np.max(np.abs(v - ref))),
                                 "all_finite": bool(np.isfinite(v).all())} for k, (v, nw) in methods.items()}
        r["inputs_finite_and_max_abs"] = [bool(np.isfinite(pm).all() and np.isfinite(mm).all()), float(max(np.abs(pm).max(), np.abs(mm).max()))]
        cosv = ref / (np.linalg.norm(pm, axis=1) * mu)
        r["D_cos_path_mean_to_global_min/median/max"] = [float(cosv.min()), float(np.median(cosv)), float(cosv.max())]
        r["D_which_path_is_min"] = paths[int(cosv.argmin())]["sample_id"]
        res["layers"][str(L)] = r
        log(f"pass1 stats L{L} done")

    # giants (diagnostic)
    giant_flag = np.zeros(N, bool)
    gap = {}
    for l in GIANT_LAYERS:
        rl = ratio[:, l]
        hi = rl > GIANT_RATIO
        giant_flag |= hi
        gap[str(LAYERS[l])] = {"n_above": int(hi.sum()), "largest_below": float(rl[~hi].max()),
                               "smallest_above": float(rl[hi].min()) if hi.any() else None}
    res["giant_gap_all_100_paths"] = gap
    res["giant_union_states"] = int(giant_flag.sum())
    res["giant_paths"] = sorted({paths[int(np.searchsorted(bounds, g, side='right') - 1)]["sample_id"] for g in np.where(giant_flag)[0]})
    res["layer40_ratio_max_and_p99.9"] = [float(ratio[:, 3].max()), float(np.percentile(ratio[:, 3], 99.9))]
    res["giant_positions_min_and_pathlen_min"] = [int(pos[giant_flag].min()),
                                                  int(min(lens[int(np.searchsorted(bounds, g, side='right') - 1)] for g in np.where(giant_flag)[0]))]

    # ---------------- PASS 2 ----------------
    rng = np.random.default_rng(0)
    sample_flag = np.zeros(N, bool)
    for i in range(P):
        idx = np.arange(bounds[i], bounds[i + 1])
        idx = idx[~giant_flag[idx]]
        take = idx if len(idx) <= PER_PATH else rng.choice(idx, PER_PATH, replace=False)
        sample_flag[take] = True
    S = int(sample_flag.sum())
    res["sample_states"] = S
    samp, samp_path, giant_rows, giant_g = [], [], [], []
    for i, off, a, b, x in stream(paths):
        sf = sample_flag[off + a:off + b]; gf = giant_flag[off + a:off + b]
        if sf.any():
            samp.append(x[torch.from_numpy(sf)].clone()); samp_path.append(np.full(int(sf.sum()), i))
        if gf.any():
            giant_rows.append(x[torch.from_numpy(gf)].clone()); giant_g.append(np.nonzero(gf)[0] + off + a)
    SX = torch.cat(samp); sp = np.concatenate(samp_path)
    del samp
    log(f"pass2 gathered sample {tuple(SX.shape)}")
    GX = torch.cat(giant_rows) if giant_rows else None
    giant_g = np.concatenate(giant_g) if giant_g else np.array([], dtype=np.int64)
    assert GX is None or GX.shape[0] == len(giant_g)

    knn_idx = torch.from_numpy(np.sort(rng.choice(S, KNN_N, replace=False)))
    res["variants"] = {}
    for l, L in enumerate(LAYERS):
        X = SX[:, l, :].contiguous()
        mr_t = torch.from_numpy(m_raw[l]).float(); mu_t = torch.from_numpy(m_unit[l]).float()
        variants = {}

        def make(name):
            if name == "a":
                return X / X.norm(dim=1, keepdim=True)
            if name == "b":
                C = X - mr_t
                return C / C.norm(dim=1, keepdim=True)
            if name == "c":
                U = X / X.norm(dim=1, keepdim=True)
                W = U - mu_t
                return W / W.norm(dim=1, keepdim=True)
            if name == "e":
                Y = X.clone(); Y[:, DIM] = 0
                return Y / Y.norm(dim=1, keepdim=True)

        nbrs = {}
        out = {}
        for name in ["a", "b", "c", "e"]:
            M = make(name)
            out[name] = pca_stats(M)
            Msub = M[knn_idx]
            dist = torch.cdist(Msub, Msub); dist.fill_diagonal_(float("inf"))
            nb = dist.topk(K, largest=False).indices
            nbrs[name] = nb
            same = (torch.from_numpy(sp)[knn_idx][nb] == torch.from_numpy(sp)[knn_idx].unsqueeze(1)).float().mean()
            out[name]["knn_fraction_same_path"] = float(same)
            del M, Msub, dist
        ov = {}
        for p, q in [("a", "b"), ("a", "c"), ("b", "c"), ("a", "e"), ("c", "e")]:
            eq = (nbrs[p].unsqueeze(2) == nbrs[q].unsqueeze(1)).any(2).float().sum(1) / K
            ov[f"{p}-{q}"] = float(eq.mean())
        out["knn_overlap_k10"] = ov
        # giants: where do they sit?
        if GX is not None and L in (20, 30):
            gl = [(j, g) for j, g in enumerate(giant_g) if ratio[g, l] > GIANT_RATIO]
            if gl:
                js = torch.tensor([j for j, _ in gl])
                gx = GX[js, l, :]
                gu = gx / gx.norm(dim=1, keepdim=True)
                nu = X / X.norm(dim=1, keepdim=True)
                cg = (gu @ mu_t) / mu_t.norm()
                cn = (nu @ mu_t) / mu_t.norm()
                share = (gx[:, DIM] ** 2) / (gx.norm(dim=1) ** 2)
                shn = (X[:, DIM] ** 2) / (X.norm(dim=1) ** 2)
                out["giants"] = {
                    "n": len(gl),
                    "cos_to_m_unit giants min/median/max": [float(cg.min()), float(cg.median()), float(cg.max())],
                    "cos_to_m_unit normal p1/p50/p99": [float(v) for v in np.percentile(cn.numpy(), [1, 50, 99])],
                    "x731_sq_share giants min/median/max": [float(share.min()), float(share.median()), float(share.max())],
                    "x731_sq_share normal p1/p50/p99": [float(v) for v in np.percentile(shn.numpy(), [1, 50, 99])],
                    "giant_norm_over_path_median min/max": [float(min(ratio[g, l] for _, g in gl)), float(max(ratio[g, l] for _, g in gl))],
                }
        res["variants"][str(L)] = out
        log(f"pass2 layer {L} done")
        OUT_JSON.write_text(json.dumps(res, indent=1))
    OUT_JSON.write_text(json.dumps(res, indent=1))
    log("wrote", OUT_JSON)


if __name__ == "__main__":
    main()
