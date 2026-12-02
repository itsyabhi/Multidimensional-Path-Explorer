"""PILOT (layer 20): do the 100 paths form groups that mean something, and do simple path-level features say anything about the outcome? READ-ONLY.
(1) path distance (rank of neighbour sharing, as in the overview) -> average-linkage clustering, k = 2..10: agreement (adjusted Rand index) with category, outcome, silhouette; do clusters differ in length?
(2) topic: TF-IDF similarity of the QUESTION TEXTS versus path distance (Spearman over all 4,950 pairs); overlap of a path's 5 closest partners with the 5 most text-similar questions vs chance
(3) path features (log length, repeated-8-gram share, mean real step, mean turning cosine, own-neighbour share, mean t-SNE trust, share final answer, share digits, share whitespace) and the outcome: AUC correct vs incorrect, raw and after removing log-length and category
Output outputs/meaning_paths_L20.json. Run: .venv-dr/bin/python -W ignore src/meaning_paths.py"""
import json, collections, numpy as np
from scipy.stats import spearmanr, rankdata
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.feature_extraction.text import TfidfVectorizer
RUN = "Data/.local/share/llmvis-experiment/runs/pilot-16384-445c2fa33aff"; P = json.load(open("outputs/subset_100.json"))["paths"]; lens = np.array([p["response_length"] for p in P]); off = np.concatenate([[0], np.cumsum(lens)]); N = int(off[-1]); pid = np.repeat(np.arange(100), lens)
meta = [json.load(open(f"{RUN}/{p['metadata_path']}")) for p in P]; qtext = [m["question"]["question"] for m in meta]
cat = np.array([0 if p["category"] == "math" else 1 for p in P]); outc = np.array([2 if p["stratum"].endswith("truncated") else (1 if p["stratum"].endswith("incorrect") else 0) for p in P])
res = {}
# path distance as in the overview (layer 20)
I = np.load("outputs/knn_zu_L20_idx.npy"); C = np.zeros((100, 100)); np.add.at(C, (np.repeat(pid, 10), pid[I].ravel()), 1); own = np.diag(C) / (10 * lens); O = C.copy(); np.fill_diagonal(O, 0); Pb = O / np.maximum(O.sum(1, keepdims=True), 1)
ch = lens[None, :] / (N - lens[:, None]); np.fill_diagonal(ch, 0); enr = np.log2((Pb + 1e-3) / (ch + 1e-3)); np.fill_diagonal(enr, -np.inf); rk = np.zeros((100, 100))
for a in range(100): o = np.argsort(-enr[a]); rk[a, o] = np.arange(1, 101); rk[a, a] = 0
D = (rk + rk.T) / 2 / 99; np.fill_diagonal(D, 0); iu = np.triu_indices(100, 1)
Z = linkage(squareform(D, checks=False), "average"); cl = {}
for k in range(2, 11):
    lab = fcluster(Z, k, "maxclust"); sizes = sorted(np.bincount(lab)[1:], reverse=True)
    cl[k] = {"sizes": [int(s) for s in sizes[:6]], "ARI_category": round(adjusted_rand_score(cat, lab), 3), "ARI_outcome": round(adjusted_rand_score(outc, lab), 3), "silhouette": round(float(silhouette_score(D, lab, metric="precomputed")), 3)}
res["clustering_by_k"] = cl
# topic from the question text
tf = TfidfVectorizer(stop_words="english", min_df=2, sublinear_tf=True).fit_transform(qtext); S = (tf @ tf.T).toarray(); Dt = 1 - S; np.fill_diagonal(Dt, 0)
res["question_text_vs_path_distance_spearman_all_pairs"] = round(float(spearmanr(D[iu], Dt[iu]).correlation), 3)
top_p = np.argsort(D + np.eye(100) * 9, axis=1)[:, :5]; top_t = np.argsort(Dt + np.eye(100) * 9, axis=1)[:, :5]; res["closest_5_partners_that_are_also_among_5_most_similar_questions"] = {"observed": round(float(np.mean([len(set(top_p[a]) & set(top_t[a])) / 5 for a in range(100)])), 3), "chance": round(5 / 99, 3)}
# same, inside one category
for c, nm in ((0, "math"), (1, "physics")):
    ix = np.flatnonzero(cat == c); Dm = D[np.ix_(ix, ix)]; Dtt = Dt[np.ix_(ix, ix)]; j = np.triu_indices(len(ix), 1); res[f"question_text_vs_path_distance_spearman_inside_{nm}"] = round(float(spearmanr(Dm[j], Dtt[j]).correlation), 3)
# path features
st = np.load("outputs/meaning_steps_L20.npz"); step, turn = st["step"], st["turn"]; tid = np.fromfile("app/data/token_id.u32", np.uint32); kind = np.fromfile("app/data/kind.u8", np.uint8); region = np.fromfile("app/data/region.u8", np.uint8)
G = 8; rep = np.zeros(N, bool)
for p in range(100):
    ids = tid[off[p]:off[p + 1]].tolist(); dd = collections.defaultdict(list)
    for t in range(len(ids) - G + 1): dd[tuple(ids[t:t + G])].append(t)
    for pos in dd.values():
        if len(pos) >= 2 and pos[-1] - pos[0] >= G:
            for s in pos: rep[off[p] + s:off[p] + s + G] = True
trust = np.fromfile("app/data/L20/trust_tsne.u8", np.uint8).astype(float) / 255 * 6
feat = {"log_length": np.log(lens), "repeated_8gram_share": np.array([rep[off[p]:off[p + 1]].mean() for p in range(100)]), "mean_real_step": np.array([np.nanmean(step[off[p]:off[p + 1]]) for p in range(100)]),
        "mean_turning_cosine": np.array([np.nanmean(turn[off[p]:off[p + 1]]) for p in range(100)]), "own_path_neighbour_share": own, "mean_tsne_log10_rank": np.array([trust[off[p]:off[p + 1]].mean() for p in range(100)]),
        "share_final_answer": np.array([(region[off[p]:off[p + 1]] == 2).mean() for p in range(100)]), "share_digit_tokens": np.array([(kind[off[p]:off[p + 1]] == 1).mean() for p in range(100)]), "share_whitespace_tokens": np.array([(kind[off[p]:off[p + 1]] == 3).mean() for p in range(100)])}
def auc(x, y):   # P(x of class 1 > x of class 0)
    r = rankdata(x); n1 = y.sum(); n0 = len(y) - n1; return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
comp = outc < 2; y = (outc[comp] == 1).astype(int); Xc = np.column_stack([np.ones(comp.sum()), np.log(lens)[comp], cat[comp]]); tab = {}
for k, v in feat.items():
    raw = auc(v[comp], y); beta = np.linalg.lstsq(Xc, v[comp], rcond=None)[0]; resid = v[comp] - Xc @ beta; tab[k] = {"AUC_incorrect_vs_correct": round(float(raw), 3), "AUC_after_removing_length_and_category": round(float(auc(resid, y)), 3)}
res["features_vs_outcome (24 incorrect vs 72 correct paths; 0.5 = no information)"] = tab
res["truncated_paths_feature_values"] = {k: [round(float(v[p]), 3) for p in np.flatnonzero(outc == 2)] for k, v in feat.items() if k in ("repeated_8gram_share", "log_length")}
json.dump(res, open("outputs/meaning_paths_L20.json", "w"), indent=1); print(json.dumps(res, indent=1)[:6000])
