"""How much of the picture/neighbour structure is explained by WHAT the current token is? READ-ONLY. Uses app/data/{kind.u8,token_id.u32,region.u8}.
(1) eta^2 = share of the variance of a PCA coordinate (first 2 columns of outputs/pca200_zu_L*.npy) explained by token kind / region.
(2) share of the 10 true neighbours (exact lists) with the SAME token kind / SAME token id as the state, versus chance (sum of squared shares). Output outputs/token_structure_summary.json
Run: .venv-dr/bin/python -W ignore src/token_structure.py"""
import json, numpy as np
kind = np.fromfile("app/data/kind.u8", np.uint8); tid = np.fromfile("app/data/token_id.u32", np.uint32); region = np.fromfile("app/data/region.u8", np.uint8); N = len(kind)
def eta2(v, g):
    cnt = np.bincount(g).astype(np.float64); m = np.bincount(g, v) / np.maximum(cnt, 1); return float((cnt * (m - v.mean()) ** 2).sum() / ((v - v.mean()) ** 2).sum())
sh = np.bincount(kind) / N; chance_kind = float((sh ** 2).sum()); u, inv = np.unique(tid, return_inverse=True); shid = np.bincount(inv) / N; chance_id = float((shid ** 2).sum())
out = {"chance_same_kind": round(chance_kind, 3), "chance_same_token_id": round(chance_id, 4), "layers": {}}
top = np.argsort(-np.bincount(inv))[:20]; rare = ~np.isin(inv, top)
for L in (10, 20, 30, 40):
    P = np.load(f"outputs/pca200_zu_L{L}.npy", mmap_mode="r")[:, :2].astype(np.float64); I = np.load(f"outputs/knn_zu_L{L}_idx.npy")
    r = {"eta2_PC1_by_kind": round(eta2(P[:, 0], kind), 3), "eta2_PC2_by_kind": round(eta2(P[:, 1], kind), 3), "eta2_PC1_by_region": round(eta2(P[:, 0], region), 3), "eta2_PC2_by_region": round(eta2(P[:, 1], region), 3),
         "neighbours_same_kind": round(float((kind[I] == kind[:, None]).mean()), 3), "neighbours_same_token_id": round(float((tid[I] == tid[:, None]).mean()), 3),
         "neighbours_same_token_id_rare_tokens": round(float((tid[I][rare] == tid[rare][:, None]).mean()), 3)}
    out["layers"][str(L)] = r; print(L, r, flush=True)
out["share_of_states_with_rare_token (not among the 20 most frequent)"] = round(float(rare.mean()), 3)
print("chance same kind", out["chance_same_kind"], "same token id", out["chance_same_token_id"], "| rare-token states", out["share_of_states_with_rare_token (not among the 20 most frequent)"])
json.dump(out, open("outputs/token_structure_summary.json", "w"), indent=1)
