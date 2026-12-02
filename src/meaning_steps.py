"""PILOT (layer 20): is the real step length / turning angle structured, and do the pictures follow it? READ-ONLY. Uses outputs/work/ctx_zu_L20.f32 (zu vectors).
step[t] = |z_t - z_{t-1}| (the step ARRIVING at token t), turn[t] = cosine between (z_t - z_{t-1}) and (z_{t-1} - z_{t-2}).
Reports: distribution, dependence on token kind / region / token id / outcome / position / repetition (8-token repeats), tokens with the biggest and smallest steps, and Spearman correlation with the step length / turning cosine measured in each 2D picture.
Output outputs/meaning_steps_L20.json and outputs/meaning_steps_L20.npz. Run: .venv-dr/bin/python -W ignore src/meaning_steps.py"""
import json, collections, time
import numpy as np
from scipy.stats import spearmanr
T0 = time.time(); log = lambda *a: print(f"[{time.time()-T0:4.0f}s]", *a, flush=True)
D = 5120; P = json.load(open("outputs/subset_100.json"))["paths"]; lens = np.array([p["response_length"] for p in P]); off = np.concatenate([[0], np.cumsum(lens)]); N = int(off[-1]); pid = np.repeat(np.arange(100), lens)
pool = np.memmap("outputs/work/ctx_zu_L20.f32", dtype=np.float32, mode="r", shape=(N, D)); step = np.full(N, np.nan, np.float32); turn = np.full(N, np.nan, np.float32)
for p in range(100):
    X = np.asarray(pool[off[p]:off[p + 1]]); d = np.diff(X, axis=0); L = np.linalg.norm(d, axis=1); step[off[p] + 1:off[p + 1]] = L
    if len(L) > 1: turn[off[p] + 2:off[p + 1]] = ((d[1:] * d[:-1]).sum(1) / (L[1:] * L[:-1])).astype(np.float32)
log("steps computed")
tid = np.fromfile("app/data/token_id.u32", np.uint32); kind = np.fromfile("app/data/kind.u8", np.uint8); region = np.fromfile("app/data/region.u8", np.uint8); tok = json.load(open("app/data/tokens.json")); _, inv = np.unique(tid, return_inverse=True)
tf = np.concatenate([np.arange(l) / max(1, l - 1) for l in lens]); outc = np.array([2 if p["stratum"].endswith("truncated") else (1 if p["stratum"].endswith("incorrect") else 0) for p in P])[pid]; cat = np.array([0 if p["category"] == "math" else 1 for p in P])[pid]
G = 8; rep = np.zeros(N, bool)
for p in range(100):
    ids = tid[off[p]:off[p + 1]].tolist(); dd = collections.defaultdict(list)
    for t in range(len(ids) - G + 1): dd[tuple(ids[t:t + G])].append(t)
    for pos in dd.values():
        if len(pos) >= 2 and pos[-1] - pos[0] >= G:
            for s in pos: rep[off[p] + s:off[p] + s + G] = True
ok = np.isfinite(step); okt = np.isfinite(turn); res = {}
pc = lambda v: [round(float(np.percentile(v, q)), 3) for q in (5, 25, 50, 75, 95)]
res["step_length"] = {"mean": round(float(step[ok].mean()), 3), "sd": round(float(step[ok].std()), 3), "cv": round(float(step[ok].std() / step[ok].mean()), 3), "percentiles_5_25_50_75_95": pc(step[ok])}
res["turn_cosine"] = {"mean": round(float(turn[okt].mean()), 3), "percentiles_5_25_50_75_95": pc(turn[okt])}
def eta2(v, g, m):
    v = v[m]; g = g[m]; cn = np.bincount(g).astype(np.float64); mm = np.bincount(g, v) / np.maximum(cn, 1); return round(float((cn * (mm - v.mean()) ** 2).sum() / ((v - v.mean()) ** 2).sum()), 3)
S20 = np.bincount(inv)[inv] >= 20
for name, arr, m in (("step", step, ok), ("turn", turn, okt)):
    mm = m & S20; res[name + "_explained_by"] = {"token_kind": eta2(arr, kind.astype(np.int64), m), "region": eta2(arr, region.astype(np.int64), m), "token_id(count>=20)": eta2(arr, inv, mm), "outcome_class": eta2(arr, outc, m), "category": eta2(arr, cat, m),
                                                  "abs_corr_with_time_in_path": round(abs(float(np.corrcoef(arr[m], tf[m])[0, 1])), 3), "mean_in_repeated_8grams": round(float(arr[m & rep].mean()), 3), "mean_elsewhere": round(float(arr[m & ~rep].mean()), 3)}
res["step_mean_by_outcome_class (correct, incorrect, truncated)"] = [round(float(step[ok & (outc == k)].mean()), 3) for k in range(3)]
# tokens with the biggest / smallest steps
cn = np.bincount(inv, minlength=inv.max() + 1); sm = np.bincount(inv[ok], step[ok], minlength=len(cn)) / np.maximum(np.bincount(inv[ok], minlength=len(cn)), 1); u = np.unique(tid); good = np.flatnonzero(np.bincount(inv[ok], minlength=len(cn)) >= 200)
order = good[np.argsort(sm[good])]; show = lambda ii: [[repr(tok[str(int(u[i]))]), round(float(sm[i]), 3), int(cn[i])] for i in ii]; res["tokens_with_smallest_mean_step_(>=200 uses)"] = show(order[:8]); res["tokens_with_largest_mean_step_(>=200 uses)"] = show(order[::-1][:8])
# correspondence with the pictures
rng = np.random.default_rng(1); cand = np.flatnonzero(okt); samp = rng.choice(cand, 200000, replace=False); res["picture_correspondence_spearman"] = {}
for m in ("pca", "umap", "tsne"):
    Y = np.load(f"outputs/layout_L20_{m}.npy").astype(np.float64); d1 = np.linalg.norm(Y[samp] - Y[samp - 1], axis=1); d0 = np.linalg.norm(Y[samp - 1] - Y[samp - 2], axis=1); a = Y[samp] - Y[samp - 1]; b = Y[samp - 1] - Y[samp - 2]
    c2 = (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-12)
    res["picture_correspondence_spearman"][m] = {"step_length_real_vs_picture": round(float(spearmanr(step[samp], d1).correlation), 3), "turning_cosine_real_vs_picture": round(float(spearmanr(turn[samp], c2).correlation), 3), "median_picture_turning_cosine": round(float(np.median(c2)), 3)}
json.dump(res, open("outputs/meaning_steps_L20.json", "w"), indent=1, ensure_ascii=False); np.savez("outputs/meaning_steps_L20.npz", step=step, turn=turn); print(json.dumps(res, indent=1, ensure_ascii=False))
