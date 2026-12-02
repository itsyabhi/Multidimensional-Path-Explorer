"""PILOT (layer 20): what structure is left among trajectories once the effect of WHICH TOKEN it is has been removed? READ-ONLY.
residual = zu vector minus the average zu vector of its token (leave-one-out, tokens with >= 20 uses = 95.8% of states), then unit length.
(1) share of the variance of the zu vectors that is token identity (eta^2 in the full 5,120 space)
(2) exact 10 nearest neighbours (and the first 10 from OTHER paths) of 3,000 random states among all those states, in the zu space and in the residual space: same path / same category (math, physics) /
    same outcome (correct, incorrect, truncated) / same token / how close in normalised time-in-path (chance 1/3) -- with chance levels
(3) PCA of the residual: variance shares; how much of the first 10 PCA directions is explained by category, outcome, token kind, token id, and how well they follow time-in-path; same for the first 10 raw PCA directions
Output outputs/meaning_context_L20.json and outputs/ctx_pca100_L20.npy (residual PCA coordinates, NaN for rare tokens). Run: RUN/.venv/bin/python -I -W ignore src/meaning_context.py"""
import json, time
from pathlib import Path
import numpy as np, torch
T0 = time.time(); log = lambda *a: print(f"[{time.time()-T0:4.0f}s]", *a, flush=True)
PROJECT = Path(__file__).resolve().parent.parent; D = 5120
paths = json.loads((PROJECT / "outputs/subset_100.json").read_text())["paths"]; lens = np.array([p["response_length"] for p in paths]); off = np.concatenate([[0], np.cumsum(lens)]); N = int(off[-1]); P = len(paths)
pid = np.repeat(np.arange(P), lens); tf = np.concatenate([np.arange(l) / max(1, l - 1) for l in lens]).astype(np.float64)
cat = np.array([0 if p["category"] == "math" else 1 for p in paths])[pid]; outc = np.array([2 if p["stratum"].endswith("truncated") else (1 if p["stratum"].endswith("incorrect") else 0) for p in paths])[pid]
kind = np.fromfile(PROJECT / "app/data/kind.u8", np.uint8); tid = np.fromfile(PROJECT / "app/data/token_id.u32", np.uint32)
z = np.load(PROJECT / "outputs/work/ctx_token_sums_L20.npz"); sums, counts, uniq = z["sums"], z["counts"], z["uniq"]; _, inv = np.unique(tid, return_inverse=True)
S20 = counts[inv] >= 20; pool = np.memmap(PROJECT / "outputs/work/ctx_zu_L20.f32", dtype=np.float32, mode="r", shape=(N, D))
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu"); Sdev = torch.from_numpy(sums).float().to(dev); cnt_dev = torch.from_numpy(counts).float().to(dev); inv_t = torch.from_numpy(inv).long().to(dev)
res = {"states_with_token_count_ge_20": int(S20.sum())}
# (1) eta^2 of token identity in the full space (vectors have length 1)
mu = sums.sum(0) / N; total = 1.0 - float(mu @ mu); between = float((counts * ((sums / counts[:, None] - mu) ** 2).sum(1)).sum() / N); res["token_identity_share_of_variance_L20"] = round(between / total, 4); log("token identity explains", res["token_identity_share_of_variance_L20"], "of the variance")
def resid_unit(X, idx):   # X [m,5120] float32 tensor on dev, idx numpy global ids
    t = inv_t[torch.from_numpy(idx).to(dev)]; n = cnt_dev[t].clamp_min(2)[:, None]; loo = (Sdev[t] - X) / (n - 1); r = X - loo; return r / r.norm(dim=1, keepdim=True).clamp_min(1e-9)
rng = np.random.default_rng(5); q = np.sort(rng.choice(np.flatnonzero(S20), 3000, replace=False)); K = 400
Xq = torch.from_numpy(np.ascontiguousarray(pool[q])).to(dev); Rq = resid_unit(Xq, q)
best = {m: (torch.full((len(q), K), -9.0, device=dev), torch.full((len(q), K), -1, dtype=torch.long, device=dev)) for m in ("z", "r")}; qt = torch.from_numpy(q).long().to(dev); S20t = torch.from_numpy(S20).to(dev)
CP = 8192
for cs in range(0, N, CP):
    ce = min(cs + CP, N); idx = np.arange(cs, ce); X = torch.from_numpy(np.ascontiguousarray(pool[cs:ce])).to(dev); R = resid_unit(X, idx)
    for m, A, B in (("z", Xq, X), ("r", Rq, R)):
        s = A @ B.T; s[:, ~S20t[cs:ce]] = -9.0; hit = (qt >= cs) & (qt < ce); s[hit.nonzero().flatten(), (qt[hit] - cs)] = -9.0
        v, i = s.topk(K, dim=1); cv = torch.cat([best[m][0], v], 1); ci = torch.cat([best[m][1], i + cs], 1); t2 = cv.topk(K, dim=1); best[m] = (t2.values, ci.gather(1, t2.indices))
log("neighbours done"); nb = {m: best[m][1].cpu().numpy() for m in best}
def chance(lab): p = np.bincount(lab[S20]) / S20.sum(); return float((p ** 2).sum())
rd = np.random.default_rng(9); a = rd.choice(np.flatnonzero(S20), 200000); b = rd.choice(np.flatnonzero(S20), 200000); chance_dt = float(np.abs(tf[a] - tf[b]).mean())
out = {}
for m in ("z", "r"):
    I = nb[m]; first = I[:, :10]; cross = np.array([row[pid[row] != pid[qi]][:10] for row, qi in zip(I, q)], dtype=object)
    f = lambda lab, sel: float(np.nanmean([(lab[s] == lab[qi]).mean() if len(s) else np.nan for s, qi in zip(sel, q)])); dtf = lambda sel: float(np.nanmean([np.abs(tf[s] - tf[qi]).mean() if len(s) else np.nan for s, qi in zip(sel, q)]))
    out[m] = {"same_path_first10": round(float((pid[first] == pid[q][:, None]).mean()), 4), "same_token_first10": round(float((tid[first] == tid[q][:, None]).mean()), 4),
              "same_category_first10": round(f(cat, first), 4), "same_outcome_first10": round(f(outc, first), 4), "mean_abs_time_difference_first10": round(dtf(first), 4),
              "same_category_cross_path10": round(f(cat, cross), 4), "same_outcome_cross_path10": round(f(outc, cross), 4), "same_token_cross_path10": round(float(np.nanmean([(tid[s] == tid[qi]).mean() if len(s) else np.nan for s, qi in zip(cross, q)])), 4),
              "mean_abs_time_difference_cross_path10": round(dtf(cross), 4), "queries_with_at_least_10_cross_path_neighbours_of_400": round(float(np.mean([len(c) >= 10 for c in cross])), 3)}
res["neighbours"] = {"zu_space": out["z"], "residual_space": out["r"], "chance": {"same_path": round(float(((lens / N) ** 2).sum()), 4), "same_token": round(float(((counts / N) ** 2).sum()), 4), "same_category": round(chance(cat), 4), "same_outcome": round(chance(outc), 4), "mean_abs_time_difference": round(chance_dt, 4)}}
log("zu space", out["z"]); log("residual space", out["r"])
# (3) residual PCA
rs = np.random.default_rng(0); samp = np.concatenate([rs.choice(np.flatnonzero(S20[off[i]:off[i + 1]]) + off[i], min(300, int(S20[off[i]:off[i + 1]].sum())), replace=False) for i in range(P)])
SR = torch.cat([resid_unit(torch.from_numpy(np.ascontiguousarray(pool[samp[s:s + 4000]])).to(dev), samp[s:s + 4000]).cpu() for s in range(0, len(samp), 4000)]).double()
m0 = SR.mean(0, keepdim=True); A = SR - m0; w, v = torch.linalg.eigh((A.T @ A) / (A.shape[0] - 1)); w = torch.flip(w, [0]).clamp_min(0); v = torch.flip(v, [1])[:, :100]
res["residual_pca_variance_share_first10"] = [round(float(w[k] / w.sum()), 4) for k in range(10)]; res["residual_pca_variance_first100"] = round(float(w[:100].sum() / w.sum()), 4); log("residual PCA done", res["residual_pca_variance_share_first10"][:5])
V = v.float().to(dev); m0f = m0.float().to(dev); coords = np.full((N, 100), np.nan, np.float32)
for cs in range(0, N, 16384):
    ce = min(cs + 16384, N); idx = np.arange(cs, ce); X = torch.from_numpy(np.ascontiguousarray(pool[cs:ce])).to(dev); c = ((resid_unit(X, idx) - m0f) @ V).cpu().numpy(); c[~S20[cs:ce]] = np.nan; coords[cs:ce] = c
np.save(PROJECT / "outputs/ctx_pca100_L20.npy", coords); log("projected")
def eta2(v, g, mask):
    v = v[mask]; g = g[mask]; cn = np.bincount(g).astype(np.float64); m = np.bincount(g, v) / np.maximum(cn, 1); return float((cn * (m - v.mean()) ** 2).sum() / ((v - v.mean()) ** 2).sum())
raw = np.load(PROJECT / "outputs/pca200_zu_L20.npy", mmap_mode="r")[:, :10].astype(np.float64)
def table(C, name):
    t = {"eta2_by_category": [], "eta2_by_outcome": [], "eta2_by_token_kind": [], "eta2_by_token_id": [], "abs_corr_with_time_in_path": []}
    for k in range(10):
        c = C[:, k]; t["eta2_by_category"].append(round(eta2(c, cat, S20), 3)); t["eta2_by_outcome"].append(round(eta2(c, outc, S20), 3)); t["eta2_by_token_kind"].append(round(eta2(c, kind.astype(np.int64), S20), 3))
        t["eta2_by_token_id"].append(round(eta2(c, inv, S20), 3)); t["abs_corr_with_time_in_path"].append(round(abs(float(np.corrcoef(c[S20], tf[S20])[0, 1])), 3))
    res[name] = t; log(name, {k: v[:5] for k, v in t.items()})
table(raw, "raw_pca_first10"); table(coords.astype(np.float64)[:, :10], "residual_pca_first10")
json.dump(res, open(PROJECT / "outputs/meaning_context_L20.json", "w"), indent=1); log("done")
