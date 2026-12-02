"""Path-level overview: how related are two PATHS? READ-ONLY. From the stored exact 10-nearest-neighbour lists (full 5,120 numbers, independent of any picture):
count[a,b] = neighbour slots of states of path a that point into path b. Outside-path profile Pb[a,b] = count[a,b] / (neighbour slots of a outside a); chance[a,b] = len_b / (N - len_a);
enrichment = log2((Pb+1e-3)/(chance+1e-3)). Distance between two paths = mean of the two ranks (b among a's partners, a among b's partners) / 99 (parameter-free). 2D layout of the 100 paths: metric MDS (SMACOF, seed 0, 8 starts).
Checks: share of a path's 5 closest partners that are also among its 5 nearest in the 2D layout (chance 5/99), Spearman of distances. Output app/data/overview.json + outputs/path_overview_summary.json
Run: .venv-dr/bin/python -W ignore src/path_overview.py"""
import json, numpy as np
from scipy.stats import spearmanr, rankdata
from sklearn.manifold import MDS
P = json.load(open("outputs/subset_100.json"))["paths"]; lens = np.array([p["response_length"] for p in P]); N = int(lens.sum()); pid = np.repeat(np.arange(100), lens)
out = {"layers": {}}; summ = {}
for L in (10, 20, 30, 40):
    I = np.load(f"outputs/knn_zu_L{L}_idx.npy"); C = np.zeros((100, 100)); np.add.at(C, (np.repeat(pid, 10), pid[I].ravel()), 1)
    own = np.diag(C) / (10 * lens); O = C.copy(); np.fill_diagonal(O, 0); Pb = O / np.maximum(O.sum(1, keepdims=True), 1)
    chance = lens[None, :] / (N - lens[:, None]); np.fill_diagonal(chance, 0); enr = np.log2((Pb + 1e-3) / (chance + 1e-3)); np.fill_diagonal(enr, -np.inf)
    rk = np.zeros((100, 100))   # rk[a,b] = rank of b among a's partners (1 = most enriched)
    for a in range(100):
        o = np.argsort(-enr[a]); rk[a, o] = np.arange(1, 101); rk[a, a] = 0
    D = (rk + rk.T) / 2 / 99; np.fill_diagonal(D, 0)
    Y = MDS(n_components=2, dissimilarity="precomputed", random_state=0, n_init=8, max_iter=600, normalized_stress="auto").fit_transform(D)
    Y = (Y - Y.min(0)) / (Y.max(0) - Y.min(0)).max()
    de = np.linalg.norm(Y[:, None] - Y[None], axis=2); iu = np.triu_indices(100, 1)
    sp = spearmanr(D[iu], de[iu]).correlation
    top5 = np.argsort(D + np.eye(100) * 9, axis=1)[:, :5]; near5 = np.argsort(de + np.eye(100) * 9, axis=1)[:, :5]
    ov = np.mean([len(set(top5[a]) & set(near5[a])) / 5 for a in range(100)])
    partners = np.argsort(-enr, axis=1)[:, :3]
    out["layers"][str(L)] = {"x": [round(float(v), 4) for v in Y[:, 0]], "y": [round(float(v), 4) for v in Y[:, 1]], "own_share": [round(float(v), 3) for v in own],
                             "partners": partners.tolist(), "partner_enrichment": [[round(float(enr[a, b]), 2) for b in partners[a]] for a in range(100)]}
    summ[str(L)] = {"spearman_path_distance_vs_layout_distance": round(float(sp), 3), "share_of_5_closest_partners_kept_in_5_nearest_in_layout": round(float(ov), 3), "chance": round(5 / 99, 3)}
    print(L, summ[str(L)], flush=True)
json.dump(out, open("app/data/overview.json", "w")); json.dump(summ, open("outputs/path_overview_summary.json", "w"), indent=1)
