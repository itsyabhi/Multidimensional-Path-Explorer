"""Export the false-closeness results to the app + summary statistics (for every layer whose job has finished). READ-ONLY on the counts.
For each layer: outputs/fc_counts_L{L}.npy [N,15] -> per picture the mean log10 real rank of the 5 nearest dots (0..6 -> 0..255) in app/data/L{L}/fc_{pca,umap,tsne}.u8 and app/data/fc_meta.json (median real rank, share within 10 / 100);
outputs/false_closeness_summary.json: all-states statistics, how often a dot that is green in the 'true neighbours kept close' colouring has strangers close, Spearman between the two directions, and (layer 20) the convention check against the pilot.
Run: .venv-dr/bin/python -W ignore src/export_fc.py"""
import json, os
import numpy as np
from scipy.stats import spearmanr
M = ("pca", "umap", "tsne"); meta = {}; summ = {}
for L in (10, 20, 30, 40):
    if not os.path.exists(f"outputs/fc_L{L}_meta.json"): continue
    C = np.load(f"outputs/fc_counts_L{L}.npy"); N = len(C); lr = np.log10(np.maximum(C, 1)); meta[str(L)] = {}; summ[str(L)] = {"n_states": int(N), "job_checks": json.load(open(f"outputs/fc_L{L}_meta.json"))["checks"]}
    for k, m in enumerate(M):
        s = slice(5 * k, 5 * k + 5); mean = lr[:, s].mean(1); np.clip(mean / 6 * 255, 0, 255).astype(np.uint8).tofile(f"app/data/L{L}/fc_{m}.u8")
        rec = np.load(f"outputs/ql_L{L}_{m}.npz")["log10rank"].mean(1); green = rec <= 1.25; strangers = np.median(lr[:, s], axis=1) >= 2.0; rng = np.random.default_rng(0); ix = rng.choice(N, 60000, replace=False)
        meta[str(L)][m] = {"median_rank": round(float(10 ** np.median(lr[:, s])), 1), "share_le10": round(float((C[:, s] <= 10).mean()), 3), "share_le100": round(float((C[:, s] <= 100).mean()), 3)}
        summ[str(L)][m] = {**meta[str(L)][m], "mean_log10_rank": round(float(lr[:, s].mean()), 3), "share_of_dots_green_in_the_kept_close_colouring": round(float(green.mean()), 3),
                           "green_dots_that_have_strangers_close (median real rank of the 5 nearest dots >= 100)": round(float(strangers[green].mean()), 4) if green.any() else None,
                           "green_dots_with_strangers_at_real_rank_>=1000": round(float((np.median(lr[:, s], axis=1) >= 3)[green].mean()), 4) if green.any() else None,
                           "non_green_dots_that_have_strangers_close": round(float(strangers[~green].mean()), 4), "spearman_with_kept_close_measure": round(float(spearmanr(rec[ix], mean[ix]).correlation), 3), "median_real_rank_of_the_true_neighbours_(old_direction)": round(float(10 ** np.median(np.load(f'outputs/ql_L{L}_{m}.npz')['log10rank'])), 1)}
    if L == 20 and os.path.exists("outputs/meaning_false_neighbours_L20_perstate.npz"):
        p = np.load("outputs/meaning_false_neighbours_L20_perstate.npz"); q = p["q"]; ref = np.concatenate([p[m] for m in M], axis=1); got = lr[q]; d = (10 ** ref) - np.maximum(C[q], 1)
        summ["20"]["pilot_convention_check (pilot counts minus new counts, 3,000 states x 15 slots)"] = {"share_difference_0": round(float((np.abs(d) < 0.5).mean()), 4), "share_difference_1": round(float((np.abs(d - 1) < 0.5).mean()), 4), "share_other": round(float(((np.abs(d) >= 0.5) & (np.abs(d - 1) >= 0.5)).mean()), 4)}
json.dump(meta, open("app/data/fc_meta.json", "w")); json.dump(summ, open("outputs/false_closeness_summary.json", "w"), indent=1); print(json.dumps(summ, indent=1)[:3500])
