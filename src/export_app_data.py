"""Export the saved results into compact binary files for the browser app (app/data/). READ-ONLY on everything else.
Per layer L: app/data/L{L}/{pca,umap,tsne}.f32 (x,y float32 interleaved), trust_{m}.u8 (mean log10 rank of the 5 true neighbours in that picture, 0..6 -> 0..255),
lognorm.u8 (log10 of the original vector length, between the 0.5 and 99.5 percentile -> 0..255). Shared: app/data/path_of.u8 (path index per state) and app/data/meta.json.
Run: .venv-dr/bin/python -W ignore src/export_app_data.py"""
import json, os, numpy as np
sub = json.load(open("outputs/subset_100.json"))["paths"]; lens = np.array([p["response_length"] for p in sub]); off = np.concatenate([[0], np.cumsum(lens)]); N = int(off[-1])
os.makedirs("app/data", exist_ok=True)
np.repeat(np.arange(100), lens).astype(np.uint8).tofile("app/data/path_of.u8")
norms = np.load("outputs/state_norms_100.npy"); assert norms.shape == (N, 4) and np.isfinite(norms).all()
meta = {"n_states": N, "layers": {}, "paths": [{"id": i, "sample_id": p["sample_id"], "category": p["category"], "stratum": p["stratum"], "outcome": p["outcome"], "correct": p["correct"], "length": int(lens[i]), "offset": int(off[i])} for i, p in enumerate(sub)]}
for li, L in enumerate((10, 20, 30, 40)):
    d = f"app/data/L{L}"; os.makedirs(d, exist_ok=True); ln = np.log10(norms[:, li]); lo, hi = np.percentile(ln, [0.5, 99.5])
    np.clip((ln - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8).tofile(f"{d}/lognorm.u8"); lay = {"lognorm_range": [float(lo), float(hi)], "views": {}}
    for m in ("pca", "umap", "tsne"):
        Y = np.load(f"outputs/layout_L{L}_{m}.npy").astype(np.float32); assert Y.shape == (N, 2) and np.isfinite(Y).all(); Y.tofile(f"{d}/{m}.f32")
        rk = np.load(f"outputs/ql_L{L}_{m}.npz")["log10rank"]; assert rk.shape == (N, 5); mr = rk.mean(1)
        np.clip(mr / 6 * 255, 0, 255).astype(np.uint8).tofile(f"{d}/trust_{m}.u8")
        b = [float(np.percentile(Y[:, 0], 0.5)), float(np.percentile(Y[:, 0], 99.5)), float(np.percentile(Y[:, 1], 0.5)), float(np.percentile(Y[:, 1], 99.5))]
        lay["views"][m] = {"bounds": b, "median_rank": round(float(10 ** np.median(rk)), 1), "share_rank_le10": round(float((rk <= 1).mean()), 3)}
    meta["layers"][str(L)] = lay
json.dump(meta, open("app/data/meta.json", "w"))
print("exported", N, "states; app/data size:", sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk("app/data") for f in fs) // 1000000, "MB")
