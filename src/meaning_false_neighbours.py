"""PILOT (layer 20): FALSE neighbours = dots that look close in a picture but are not close in the real 5,120-number space (the direction our rank measure does not cover). READ-ONLY, real unsmoothed data.
For 3,000 random states and each picture: the 5 nearest dots (2D); for each, its rank in the REAL space (number of all states closer to the query in the real space than that dot; 1 = it is also the nearest real neighbour). Chance level = N/2.
Also compared with the old direction (true neighbours kept close, from outputs/ql_*): Spearman between the two per-state numbers. Output outputs/meaning_false_neighbours_L20.json
Run: RUN/.venv/bin/python -I -W ignore src/meaning_false_neighbours.py"""
import json
from pathlib import Path
import numpy as np, torch
P = Path(__file__).resolve().parent.parent; N = 438161; D = 5120; pool = np.memmap(P / "outputs/work/ctx_zu_L20.f32", dtype=np.float32, mode="r", shape=(N, D)); z = np.load(P / "outputs/work/fn_nb2d_L20.npz"); q = z["q"]
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu"); Q = torch.from_numpy(np.ascontiguousarray(pool[q])).to(dev); res = {}
dn = {}
for m in ("pca", "umap", "tsne"):
    nb = z[m]; B = torch.from_numpy(np.ascontiguousarray(pool[nb.reshape(-1)])).to(dev).reshape(len(q), 5, D); dn[m] = (2 - 2 * (Q[:, None, :] * B).sum(2))   # squared real distance to each of the 5 nearest dots [3000,5]
cnt = {m: torch.zeros(len(q), 5, device=dev) for m in dn}
for cs in range(0, N, 8192):
    X = torch.from_numpy(np.ascontiguousarray(pool[cs:cs + 8192])).to(dev); d2 = 2 - 2 * (Q @ X.T)
    for m in dn: cnt[m] += (d2[:, None, :] < dn[m][:, :, None]).sum(2)
for m in dn:
    rank = np.maximum(cnt[m].cpu().numpy() - 0, 1)   # states strictly closer in the real space (the query itself has distance 0 and is counted once; the dot itself is not)
    lr = np.log10(rank); old = np.load(P / f"outputs/ql_L20_{m}.npz")["log10rank"][q].mean(1); from_scipy = None
    ra = lambda x: np.argsort(np.argsort(x)); sp = float(np.corrcoef(ra(lr.mean(1)), ra(old))[0, 1])
    res[m] = {"median_real_rank_of_the_5_nearest_dots": round(float(10 ** np.median(lr)), 1), "share_within_real_rank_10": round(float((rank <= 10).mean()), 3), "share_within_real_rank_100": round(float((rank <= 100).mean()), 3), "mean_log10_rank": round(float(lr.mean()), 3),
              "spearman_with_the_old_direction_per_state": round(sp, 3), "old_direction_median_rank_of_true_neighbours": round(float(10 ** np.median(old)), 1)}
np.savez(P / "outputs/meaning_false_neighbours_L20_perstate.npz", q=q, **{m: np.log10(np.maximum(cnt[m].cpu().numpy(), 1)) for m in dn}); res["chance_median_real_rank"] = N // 2; json.dump(res, open(P / "outputs/meaning_false_neighbours_L20.json", "w"), indent=1); print(json.dumps(res, indent=1))
