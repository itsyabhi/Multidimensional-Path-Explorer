"""READ-ONLY. High-D distance scales for qs1: distances between RANDOM pairs of zu states (20,000 random states, seed 4, all pairs), per layer.
Saves outputs/scale_hd_100.json (median, percentiles 1/50/99/99.9, max of random-pair distances; same for stored 5-NN distances) and the sampled state ids.
Run: RUN/.venv/bin/python -W ignore src/scale_hd.py"""
import json, numpy as np, torch
from verify_centring import stream, PROJECT, SUBSET, LAYERS
sub = json.loads(SUBSET.read_text()); paths = sub["paths"]; N = sub["total_states"]
z = np.load(PROJECT / "outputs/zu_stats_100.npz"); mean_u = torch.from_numpy(z["mean_u"]).float(); std_u = torch.from_numpy(z["std_u"]).float()
unit = lambda v: v / v.norm(dim=-1, keepdim=True)
q = np.sort(np.random.default_rng(4).choice(N, 20000, replace=False)); rows = []
for i, off, a, b, x in stream(paths):
    sel = q[(q >= off + a) & (q < off + b)] - (off + a)
    if len(sel): rows.append(x[torch.from_numpy(sel)].clone())
X = torch.cat(rows); assert X.shape[0] == 20000
out = {"sample_ids_file": "outputs/scale_hd_sample_ids.npy", "layers": {}}
np.save(PROJECT / "outputs/scale_hd_sample_ids.npy", q)
iu = torch.triu_indices(20000, 20000, 1)
for l, L in enumerate(LAYERS):
    A = unit((unit(X[:, l, :]) - mean_u[l]) / std_u[l])
    D = (2 - 2 * (A @ A.T)).clamp_min(0).sqrt()
    v = D[iu[0], iu[1]].numpy(); pr = [1, 50, 99, 99.9]
    nn = np.load(PROJECT / f"outputs/knn_zu_L{L}_dist.npy")[:, :5]
    out["layers"][str(L)] = {"random_pair": {"percentiles_1_50_99_99.9": [float(np.percentile(v, p)) for p in pr], "max": float(v.max())},
                             "true_5nn_distance_all_states": {"percentiles_1_50_99_99.9": [float(np.percentile(nn, p)) for p in pr], "max": float(nn.max())}}
    print(L, json.dumps(out["layers"][str(L)]), flush=True)
json.dump(out, open(PROJECT / "outputs/scale_hd_100.json", "w"), indent=1)
