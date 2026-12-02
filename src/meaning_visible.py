"""PILOT (layer 20): WHAT do the pictures organise ACROSS different paths? READ-ONLY. For 20,000 random states and each picture, the 10 nearest dots that belong to OTHER paths (so same-path neighbours cannot inflate anything):
share that agree with the state in: token kind, same token, category (math/physics), outcome (correct/incorrect/truncated), repeated 8-token sequence yes/no, region, time quarter in the path; compared with chance (sum of squared label shares).
Also: the lone outlier path(s) of the path clustering. Output outputs/meaning_visible_L20.json. Run: .venv-dr/bin/python -W ignore src/meaning_visible.py"""
import json, collections, numpy as np
from sklearn.neighbors import KDTree
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
RUN = "Data/.local/share/llmvis-experiment/runs/pilot-16384-445c2fa33aff"; P = json.load(open("outputs/subset_100.json"))["paths"]; lens = np.array([p["response_length"] for p in P]); off = np.concatenate([[0], np.cumsum(lens)]); N = int(off[-1]); pid = np.repeat(np.arange(100), lens)
cat = np.array([0 if p["category"] == "math" else 1 for p in P])[pid]; outc = np.array([2 if p["stratum"].endswith("truncated") else (1 if p["stratum"].endswith("incorrect") else 0) for p in P])[pid]
tid = np.fromfile("app/data/token_id.u32", np.uint32); kind = np.fromfile("app/data/kind.u8", np.uint8).astype(int); region = np.fromfile("app/data/region.u8", np.uint8).astype(int); tf = np.concatenate([np.arange(l) / max(1, l - 1) for l in lens]); tq = np.minimum((tf * 4).astype(int), 3)
G = 8; rep = np.zeros(N, bool)
for p in range(100):
    ids = tid[off[p]:off[p + 1]].tolist(); dd = collections.defaultdict(list)
    for t in range(len(ids) - G + 1): dd[tuple(ids[t:t + G])].append(t)
    for pos in dd.values():
        if len(pos) >= 2 and pos[-1] - pos[0] >= G:
            for s in pos: rep[off[p] + s:off[p] + s + G] = True
labs = {"token_kind": kind, "same_token": tid.astype(np.int64), "category": cat, "outcome": outc, "repeated_8gram": rep.astype(int), "region": region, "time_quarter": tq}
chance = {k: round(float(((np.bincount(np.unique(v, return_inverse=True)[1]) / N) ** 2).sum()), 4) for k, v in labs.items()}
rng = np.random.default_rng(3); q = np.sort(rng.choice(N, 20000, replace=False)); res = {"chance": chance, "cross_path_agreement_of_10_nearest_dots": {}}
for m in ("pca", "umap", "tsne"):
    Y = np.load(f"outputs/layout_L20_{m}.npy").astype(np.float64); _, I = KDTree(Y).query(Y[q], k=200); agree = {k: [] for k in labs}; nfound = []
    for row, s in zip(I, q):
        c = row[pid[row] != pid[s]][:10]; nfound.append(len(c))
        if len(c) < 5: continue
        for k, v in labs.items(): agree[k].append((v[c] == v[s]).mean())
    res["cross_path_agreement_of_10_nearest_dots"][m] = {k: round(float(np.mean(v)), 3) for k, v in agree.items()}; res["cross_path_agreement_of_10_nearest_dots"][m]["queries_used"] = int(len(agree["category"]))
# lone outliers of the path clustering
C = np.zeros((100, 100)); I10 = np.load("outputs/knn_zu_L20_idx.npy"); np.add.at(C, (np.repeat(pid, 10), pid[I10].ravel()), 1); O = C.copy(); np.fill_diagonal(O, 0); Pb = O / np.maximum(O.sum(1, keepdims=True), 1)
ch = lens[None, :] / (N - lens[:, None]); np.fill_diagonal(ch, 0); enr = np.log2((Pb + 1e-3) / (ch + 1e-3)); np.fill_diagonal(enr, -np.inf); rk = np.zeros((100, 100))
for a in range(100): o = np.argsort(-enr[a]); rk[a, o] = np.arange(1, 101); rk[a, a] = 0
Dm = (rk + rk.T) / 2 / 99; np.fill_diagonal(Dm, 0); Z = linkage(squareform(Dm, checks=False), "average"); out = {}
for k in (2, 3, 4, 5):
    lab = fcluster(Z, k, "maxclust"); cs = np.bincount(lab); out[k] = {int(c): [int(i) for i in np.flatnonzero(lab == c)] for c in range(1, k + 1) if cs[c] <= 4}
res["small_clusters_(<=4 paths)_by_k"] = {str(k): v for k, v in out.items()}; res["small_cluster_paths_described"] = {str(i): {"stratum": P[i]["stratum"], "length": int(lens[i])} for i in sorted({i for v in out.values() for g in v.values() for i in g})}
json.dump(res, open("outputs/meaning_visible_L20.json", "w"), indent=1); print(json.dumps(res, indent=1))
