"""Prepare for the 'is it meaningful' pilots (layer 20). READ-ONLY on the data.
Writes outputs/work/ctx_zu_L20.f32 (zu-prepared vectors, float32 [N,5120], temporary ~9 GB) and outputs/work/ctx_token_sums_L20.npz (sum of the vectors of every token id, counts, unique ids).
Run: RUN/.venv/bin/python -I -W ignore src/meaning_prep.py   (run from src/)"""
import json, time, sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import numpy as np, torch
from verify_centring import stream, PROJECT, SUBSET, LAYERS
T0 = time.time(); L = 20; l = LAYERS.index(L); D = 5120
sub = json.loads(SUBSET.read_text()); paths = sub["paths"]; N = sub["total_states"]
z = np.load(PROJECT / "outputs/zu_stats_100.npz"); mean_u = torch.from_numpy(z["mean_u"][l]).float(); std_u = torch.from_numpy(z["std_u"][l]).float()
unit = lambda v: v / v.norm(dim=-1, keepdim=True)
tid = np.fromfile(PROJECT / "app/data/token_id.u32", np.uint32); uniq, inv = np.unique(tid, return_inverse=True)
sums = torch.zeros(len(uniq), D, dtype=torch.float64); counts = np.bincount(inv)
mm = np.memmap(PROJECT / "outputs/work/ctx_zu_L20.f32", dtype=np.float32, mode="w+", shape=(N, D))
for i, off, a, b, x in stream(paths):
    v = unit((unit(x[:, l, :]) - mean_u) / std_u); mm[off + a:off + b] = v.numpy()
    sums.index_add_(0, torch.from_numpy(inv[off + a:off + b]).long(), v.double())
mm.flush(); np.savez(PROJECT / "outputs/work/ctx_token_sums_L20.npz", sums=sums.numpy(), counts=counts, uniq=uniq)
print("done", round(time.time() - T0), "s; unique tokens", len(uniq), "; states with token count >= 20:", int((counts[inv] >= 20).sum()), "of", N)
