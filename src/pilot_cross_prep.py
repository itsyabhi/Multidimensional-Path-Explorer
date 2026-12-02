"""PILOT prep (layer 20): zu vectors of ALL states of the 4 pilot paths (64, 80, 12, 82 = the paths of pilot_step2). READ-ONLY on data.
Saves outputs/work/cross_pilot_Z_L20.npy (float32 [n,5120]) and outputs/work/cross_pilot_gids.npy (global state ids, same order).
Run: RUN/.venv/bin/python -W ignore src/pilot_cross_prep.py"""
import json, numpy as np, torch
from verify_centring import stream, PROJECT, SUBSET, LAYERS
l = LAYERS.index(20); chosen = [64, 80, 12, 82]
sub = json.loads(SUBSET.read_text()); paths = sub["paths"]; lens = np.array([p["response_length"] for p in paths]); bounds = np.concatenate([[0], np.cumsum(lens)])
z = np.load(PROJECT / "outputs/zu_stats_100.npz"); mean_u = torch.from_numpy(z["mean_u"][l]).float(); std_u = torch.from_numpy(z["std_u"][l]).float()
unit = lambda v: v / v.norm(dim=-1, keepdim=True)
gids = np.concatenate([np.arange(bounds[i], bounds[i + 1]) for i in chosen]); Z = np.empty((len(gids), 5120), np.float32); pos = {g: k for k, g in enumerate(gids)}
for i, off, a, b, x in stream(paths):
    if i in chosen:
        r0 = pos[off + a]; Z[r0:r0 + (b - a)] = unit((unit(x[:, l, :]) - mean_u) / std_u).numpy()
(PROJECT / "outputs/work").mkdir(exist_ok=True)
np.save(PROJECT / "outputs/work/cross_pilot_Z_L20.npy", Z); np.save(PROJECT / "outputs/work/cross_pilot_gids.npy", gids); print("saved", Z.shape)
