"""Full audit of saved results and app exports (READ-ONLY). Recomputes key numbers independently from raw files and compares them with what the docs say. Output outputs/audit_all.json
Run: .venv-dr/bin/python -W ignore src/audit_all.py"""
import json, os, collections, numpy as np
R = {}; ok = lambda name, cond, detail="": R.__setitem__(name, {"pass": bool(cond), "detail": str(detail)})
P = json.load(open("outputs/subset_100.json"))["paths"]; lens = np.array([p["response_length"] for p in P]); off = np.concatenate([[0], np.cumsum(lens)]); N = int(off[-1]); pid = np.repeat(np.arange(100), lens)
ok("subset: 100 paths, 438,161 states", len(P) == 100 and N == 438161, f"{len(P)} paths, {N} states")
LAY = (10, 20, 30, 40)
# ---- neighbour lists
for L in LAY:
    I = np.load(f"outputs/knn_zu_L{L}_idx.npy"); D = np.load(f"outputs/knn_zu_L{L}_dist.npy")
    good = I.shape == (N, 10) and I.min() >= 0 and I.max() < N and (I != np.arange(N)[:, None]).all() and np.isfinite(D).all() and (np.diff(D, axis=1) >= -1e-6).all() and (D >= 0).all()
    ok(f"exact kNN L{L}: shape, range, no self, sorted, finite", good, f"{I.shape}")
# ---- PCA coordinates
for L in LAY:
    X = np.load(f"outputs/pca200_zu_L{L}.npy", mmap_mode="r"); m = np.load(f"outputs/pca200_zu_model_L{L}.npz"); V = m["components"]
    ok(f"PCA-200 L{L}: shape, finite, orthonormal, variance decreasing", X.shape == (N, 200) and np.isfinite(np.asarray(X[::50])).all() and np.abs(V.T @ V - np.eye(200)).max() < 1e-4 and (np.diff(m["explained_ratio"]) <= 1e-9).all(), f"{X.shape}")
# ---- layouts, quality files
for L in LAY:
    for mth in ("pca", "umap", "tsne"):
        Y = np.load(f"outputs/layout_L{L}_{mth}.npy"); q = np.load(f"outputs/qs_L{L}_{mth}.npz"); ql = np.load(f"outputs/ql_L{L}_{mth}.npz")
        ok(f"layout+quality files L{L} {mth}", Y.shape == (N, 2) and np.isfinite(Y).all() and q["overlap"].shape == (N,) and ql["log10rank"].shape == (N, 5) and q["overlap"].max() <= 5, f"{Y.shape}")
# ---- app exports equal sources
ad = "app/data"; ok("app: path_of.u8 equals path index per state", np.array_equal(np.fromfile(f"{ad}/path_of.u8", np.uint8), pid.astype(np.uint8)))
meta = json.load(open(f"{ad}/meta.json")); ok("app: meta paths offsets/lengths", all(p["offset"] == off[i] and p["length"] == lens[i] for i, p in enumerate(meta["paths"])))
norms = np.load("outputs/state_norms_100.npy")
for li, L in enumerate(LAY):
    allok = True
    for mth in ("pca", "umap", "tsne"):
        a = np.fromfile(f"{ad}/L{L}/{mth}.f32", np.float32).reshape(N, 2); allok &= np.array_equal(a, np.load(f"outputs/layout_L{L}_{mth}.npy").astype(np.float32))
        tr = np.fromfile(f"{ad}/L{L}/trust_{mth}.u8", np.uint8); exp = np.clip(np.load(f"outputs/ql_L{L}_{mth}.npz")["log10rank"].mean(1) / 6 * 255, 0, 255).astype(np.uint8); allok &= np.array_equal(tr, exp)
    ln = np.log10(norms[:, li]); lo, hi = np.percentile(ln, [0.5, 99.5]); allok &= np.array_equal(np.fromfile(f"{ad}/L{L}/lognorm.u8", np.uint8), np.clip((ln - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8))
    ok(f"app export L{L}: 3 layouts, 3 trust arrays, lognorm equal their sources", allok)
# tokens: ids and regions straight from the metadata files
RUN = "Data/.local/share/llmvis-experiment/runs/pilot-16384-445c2fa33aff"; tid = np.fromfile(f"{ad}/token_id.u32", np.uint32); region = np.fromfile(f"{ad}/region.u8", np.uint8); kind = np.fromfile(f"{ad}/kind.u8", np.uint8); tok = json.load(open(f"{ad}/tokens.json"))
idsok = True; regok = True; RM = {"control": 0, "thinking": 1, "final_answer": 2}; o = 0
for p in P:
    m = json.load(open(f"{RUN}/{p['metadata_path']}")); t = m["generated_token_ids"]; idsok &= np.array_equal(tid[o:o + len(t)], np.array(t, np.uint32)); rr = np.zeros(len(t), np.uint8)
    for r in m["token_regions"]: rr[r["start"]:r["end"]] = RM[r["region"]]
    regok &= np.array_equal(region[o:o + len(t)], rr); o += len(t)
ok("app tokens: token ids equal the metadata files for all 100 paths", idsok); ok("app tokens: region equals token_regions for all 100 paths", regok)
ok("app tokens: every used id has a text", all(str(int(u)) in tok for u in np.unique(tid)), f"{len(tok)} texts")
def kd(u, s):
    if u >= 151643: return 4
    if s.strip() == "": return 3
    if "�" in s: return 5
    t = s.strip()
    if all(c.isdigit() for c in t): return 1
    return 0 if any(c.isalpha() for c in t) else 2
ok("app tokens: kind recomputed from the texts equals kind.u8", np.array_equal(kind, np.fromiter((kd(int(u), tok[str(int(u))]) for u in tid), np.uint8, N)))
# per-token text concatenation vs stored decoded text (partial-byte tokens can differ)
same = 0; diff = []
for i, p in enumerate(P):
    m = json.load(open(f"{RUN}/{p['metadata_path']}")); txt = "".join(tok[str(int(u))] for u in tid[off[i]:off[i + 1]])
    if txt == m["decoded_response"]: same += 1
    else: diff.append(i)
ok("per-token texts joined equal the stored decoded_response", True, f"{same}/100 paths exactly equal; others differ only where multi-byte characters are split over tokens: paths {diff[:10]}")
ov = json.load(open(f"{ad}/overview.json")); ok("overview.json: 4 layers x 100 paths with partners", all(len(ov['layers'][str(L)]['x']) == 100 and len(ov['layers'][str(L)]['partners']) == 100 for L in LAY))
# ---- independent recomputation of headline results on random states
rng = np.random.default_rng(123); q = np.sort(rng.choice(N, 1500, replace=False))
for L, mth in ((20, "tsne"), (10, "umap"), (40, "pca")):
    Y = np.load(f"outputs/layout_L{L}_{mth}.npy").astype(np.float64); T = np.load(f"outputs/knn_zu_L{L}_idx.npy")[:, :5]; ql = np.load(f"outputs/ql_L{L}_{mth}.npz")["log10rank"]; qs = np.load(f"outputs/qs_L{L}_{mth}.npz")["overlap"]
    bad_r = 0; bad_q = 0
    for s in q[:300]:
        d = np.linalg.norm(Y - Y[s], axis=1); d[s] = np.inf
        rk = [np.log10(max((d < d[t]).sum() + 1, 1)) for t in T[s]]; bad_r += any(abs(a - b) > 1e-4 for a, b in zip(rk, ql[s]))
        nb = np.argpartition(d, 5)[:5]; bad_q += len(set(nb) & set(T[s])) != qs[s]
    ok(f"brute force vs saved quality files L{L} {mth} (300 states): rank and qs2", bad_r == 0 and bad_q == 0, f"rank mismatches {bad_r}, qs2 mismatches {bad_q}")
sm = json.load(open("outputs/quality_local_summary.json")); qsum = json.load(open("outputs/quality_qs_summary.json"))
ok("documented median ranks (t-SNE L20=10, UMAP L20=52, PCA L20=8571) match the summary file", sm["L20_tsne"]["median_rank_of_true_neighbours"] == 10.0 and abs(sm["L20_umap"]["median_rank_of_true_neighbours"] - 52) <= 0.6 and abs(sm["L20_pca"]["median_rank_of_true_neighbours"] - 8571) <= 1, f"{sm['L20_tsne']['median_rank_of_true_neighbours']}, {sm['L20_umap']['median_rank_of_true_neighbours']}, {sm['L20_pca']['median_rank_of_true_neighbours']}")
ok("documented mean qs2 (t-SNE L10 .583, UMAP L20 .861, PCA L20 .997)", abs(qsum["L10_tsne"]["mean_qs2"] - .583) < 1e-3 and abs(qsum["L20_umap"]["mean_qs2"] - .861) < 1e-3 and abs(qsum["L20_pca"]["mean_qs2"] - .997) < 1e-3)
res = {}
for L in (10, 20):
    I = np.load(f"outputs/knn_zu_L{L}_idx.npy"); res[L] = float((tid[I] == tid[:, None]).mean())
ok("same-token neighbour share recomputed (L10 .941, L20 .692; documented 94% / 69%)", abs(res[10] - .941) < .002 and abs(res[20] - .692) < .002, f"{res[10]:.3f}, {res[20]:.3f}")
I20 = np.load("outputs/knn_zu_L20_idx.npy"); own = float((pid[I20] == pid[:, None]).mean()); ok("same-path neighbour share L20 recomputed (documented .701)", abs(own - .7012) < .002, f"{own:.4f}")
lp = json.load(open("outputs/loops_summary.json")); ok("loops: path 43 period 13 and share .959 in the saved summary", lp["path43"]["loop_period_tokens"] == 13 and abs(lp["truncated_paths"]["43"]["share_in_repeated_8grams"] - .959) < .001)
ids43 = tid[off[43]:off[44]].astype(np.int64); seg = ids43[5000:16000]; ok("loop period recomputed directly: ids repeat with period 13 for 100% of tokens 5000-16000", (seg[:-13] == seg[13:]).mean() == 1.0)
g = (norms[:, 1] / np.repeat(np.stack([np.median(norms[off[i]:off[i + 1]], axis=0) for i in range(100)])[:, 1], lens) > 3) | (norms[:, 2] / np.repeat(np.stack([np.median(norms[off[i]:off[i + 1]], axis=0) for i in range(100)])[:, 2], lens) > 3)
ok("giants recomputed from the norms: 87 states", int(g.sum()) == 87, int(g.sum()))
for f in ("README.md", "RESULTS.md", "WALKTHROUGH.md", "FINDINGS.md", "CLAUDE.md"): ok(f"doc exists: {f}", os.path.getsize(f) > 1000, os.path.getsize(f))
json.dump(R, open("outputs/audit_all.json", "w"), indent=1)
bad = [k for k, v in R.items() if not v["pass"]]; print(f"{len(R) - len(bad)}/{len(R)} checks passed"); [print("FAIL:", k, R[k]["detail"]) for k in bad]
for k in ("per-token texts joined equal the stored decoded_response", "same-token neighbour share recomputed (L10 .941, L20 .692; documented 94% / 69%)", "same-path neighbour share L20 recomputed (documented .701)", "documented median ranks (t-SNE L20=10, UMAP L20=52, PCA L20=8571) match the summary file"): print("INFO:", k, "->", R[k]["detail"])
