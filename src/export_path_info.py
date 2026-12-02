"""Extra per-path information for the app (READ-ONLY on the data). Writes app/data/rep.u8 (1 = the token lies in an 8-token sequence that occurs at least twice in its path, occurrences >= 8 tokens apart; same definition as src/loops.py),
app/data/pathinfo.json (per path: question text, gold and parsed answer, repetition share), and adds per layer to app/data/overview.json: 'isolation' (mean path distance to the 5 closest partner paths, 0 = very related, 1 = unrelated)
and 'outliers' (paths separated from all others at the TOP split of the average-linkage tree of path distances when the smaller side has at most 4 paths; a data-driven rule, no tuned threshold).
Run: .venv-dr/bin/python -W ignore src/export_path_info.py"""
import json, collections, numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
RUN = "Data/.local/share/llmvis-experiment/runs/pilot-16384-445c2fa33aff"; P = json.load(open("outputs/subset_100.json"))["paths"]; lens = np.array([p["response_length"] for p in P]); off = np.concatenate([[0], np.cumsum(lens)]); N = int(off[-1]); pid = np.repeat(np.arange(100), lens)
tid = np.fromfile("app/data/token_id.u32", np.uint32); G = 8; rep = np.zeros(N, bool)
for p in range(100):
    ids = tid[off[p]:off[p + 1]].tolist(); dd = collections.defaultdict(list)
    for t in range(len(ids) - G + 1): dd[tuple(ids[t:t + G])].append(t)
    for pos in dd.values():
        if len(pos) >= 2 and pos[-1] - pos[0] >= G:
            for s in pos: rep[off[p] + s:off[p] + s + G] = True
rep.astype(np.uint8).tofile("app/data/rep.u8"); share = [float(rep[off[p]:off[p + 1]].mean()) for p in range(100)]
info = []
for p in range(100):
    m = json.load(open(f"{RUN}/{P[p]['metadata_path']}")); q = m["question"]
    info.append({"question": q["question"][:1500], "gold": str(q.get("gold_answer", "")), "parsed": str(m.get("parsed_answer", "")), "rep_share": round(share[p], 4)})
json.dump(info, open("app/data/pathinfo.json", "w"), ensure_ascii=False)
ov = json.load(open("app/data/overview.json")); summ = {}
for L in (10, 20, 30, 40):
    I = np.load(f"outputs/knn_zu_L{L}_idx.npy"); C = np.zeros((100, 100)); np.add.at(C, (np.repeat(pid, 10), pid[I].ravel()), 1); O = C.copy(); np.fill_diagonal(O, 0); Pb = O / np.maximum(O.sum(1, keepdims=True), 1)
    ch = lens[None, :] / (N - lens[:, None]); np.fill_diagonal(ch, 0); enr = np.log2((Pb + 1e-3) / (ch + 1e-3)); np.fill_diagonal(enr, -np.inf); rk = np.zeros((100, 100))
    for a in range(100): o = np.argsort(-enr[a]); rk[a, o] = np.arange(1, 101); rk[a, a] = 0
    D = (rk + rk.T) / 2 / 99; np.fill_diagonal(D, 0)
    iso = np.sort(D + np.eye(100) * 9, axis=1)[:, :5].mean(1); lab = fcluster(linkage(squareform(D, checks=False), "average"), 2, "maxclust"); sz = np.bincount(lab)[1:]; small = int(np.argmin(sz)) + 1
    outl = [int(i) for i in np.flatnonzero(lab == small)] if sz.min() <= 4 else []
    ov["layers"][str(L)]["isolation"] = [round(float(v), 4) for v in iso]; ov["layers"][str(L)]["outliers"] = outl; summ[L] = {"top_split_sizes": [int(s) for s in sz], "outliers": outl, "isolation_min_median_max": [round(float(iso.min()), 3), round(float(np.median(iso)), 3), round(float(iso.max()), 3)]}
json.dump(ov, open("app/data/overview.json", "w")); json.dump(summ, open("outputs/path_outliers_summary.json", "w"), indent=1)
print("repeated tokens share", round(float(rep.mean()), 3)); print(json.dumps(summ)); print("question text lengths max", max(len(i['question']) for i in info))
