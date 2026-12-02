"""READ-ONLY: does fitting PCA on ALL 438,161 states (every state counts equally, giants at true weight) give different
directions than the sample fit we used (<=300 non-giant states per path + 87 giants; outputs/pca200_zu_model_L*.npz)?
Full fit = exact covariance of the zu-prepared states, accumulated while streaming (data shifted by the sample mean for
numerical safety, float32 matmul on the GPU, sums kept in float64), then exact eigen-decomposition.
Reported per layer: top-k subspace overlap (k=2,5,50,100,200; 1 = identical), cosines of matching components 1-5,
variance of the FULL data captured by the first k directions of each fit (sample-fit vs full-fit; closer = better agreement),
variance shares. Output: outputs/test_pca_full_fit_100.json   Run: RUN/.venv/bin/python -W ignore src/test_pca_full_fit.py
"""
import json, time
import numpy as np, torch
from verify_centring import stream, PROJECT, SUBSET, LAYERS
T0 = time.time(); log = lambda *a: print(f"[{time.time()-T0:5.0f}s]", *a, flush=True)
sub = json.loads(SUBSET.read_text()); paths = sub["paths"]; N = sub["total_states"]; D = 5120
z = np.load(PROJECT / "outputs/zu_stats_100.npz")
mean_u = torch.from_numpy(z["mean_u"]).float(); std_u = torch.from_numpy(z["std_u"]).float()
unit = lambda v: v / v.norm(dim=-1, keepdim=True)
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
M = [np.load(PROJECT / f"outputs/pca200_zu_model_L{L}.npz") for L in LAYERS]
shift = [torch.from_numpy(m["mean"]).float() for m in M]
G = [torch.zeros(D, D, dtype=torch.float64) for _ in LAYERS]; S = [torch.zeros(D, dtype=torch.float64) for _ in LAYERS]; n = 0
for i, off, a, b, x in stream(paths):
    n += b - a
    for l in range(4):
        X = (unit((unit(x[:, l, :]) - mean_u[l]) / std_u[l]) - shift[l]).to(dev)
        S[l] += X.double().sum(0).cpu() if dev.type == "cpu" else X.sum(0).cpu().double()
        g = torch.zeros(D, D, device=dev)
        for c in range(0, X.shape[0], 4096):
            g += X[c:c + 4096].T @ X[c:c + 4096]
        G[l] += g.cpu().double()
    if a == 0 and i % 10 == 9: log(f"path {i+1}/{len(paths)}")
assert n == N
res = {"n_states": n, "layers": {}}
for l, L in enumerate(LAYERS):
    C = (G[l] - torch.outer(S[l], S[l]) / n) / (n - 1)
    w, v = torch.linalg.eigh(C); w = torch.flip(w, [0]).clamp_min(0); v = torch.flip(v, [1])
    Vf = v[:, :200]; Vs = torch.from_numpy(M[l]["components"]).double(); tot = float(w.sum())
    r = {"overlap_top_k (1=identical)": {}, "cos_matching_components_1to5": [round(float((Vf[:, j] * Vs[:, j]).sum().abs()), 4) for j in range(5)],
         "full_data_variance_captured_by_first_k: sample_fit / full_fit": {}, "variance_share_pc1_pc2_full_fit": [round(float(w[j] / tot), 4) for j in range(2)]}
    for k in (2, 5, 50, 100, 200):
        r["overlap_top_k (1=identical)"][str(k)] = round(float((Vf[:, :k].T @ Vs[:, :k]).pow(2).sum() / k), 4)
        cs = float(torch.einsum("dk,de,ek->", Vs[:, :k], C, Vs[:, :k])) / tot; cf = float(w[:k].sum()) / tot
        r["full_data_variance_captured_by_first_k: sample_fit / full_fit"][str(k)] = [round(cs, 4), round(cf, 4)]
    res["layers"][str(L)] = r; log(L, json.dumps(r))
    np.savez(PROJECT / f"outputs/pca_fullfit_model_L{L}.npz", components=Vf.float().numpy(), eigenvalues=w[:200].numpy(), total_variance=tot)
(PROJECT / "outputs/test_pca_full_fit_100.json").write_text(json.dumps(res, indent=1)); log("wrote")
