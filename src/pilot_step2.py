"""PILOT 2 (layer 20): true rank of the next state for EVERY step of 4 chosen paths (one per stratum type), exact on GPU. Saves outputs/pilot_step2_L20.npz.
Run: RUN/.venv/bin/python -W ignore src/pilot_step2.py"""
import json, time, numpy as np, torch
from verify_centring import stream, PROJECT, SUBSET, LAYERS
T0 = time.time(); log = lambda *a: print(f"[{time.time()-T0:5.0f}s]", *a, flush=True)
L = 20; l = LAYERS.index(L); D = 5120
sub = json.loads(SUBSET.read_text()); paths = sub["paths"]; N = sub["total_states"]
lens = np.array([p["response_length"] for p in paths]); bounds = np.concatenate([[0], np.cumsum(lens)])
rng = np.random.default_rng(5); chosen = []
for st in ("math-correct", "physics-correct", "math-incorrect", "physics-incorrect"):
    c = [i for i, p in enumerate(paths) if p["stratum"].startswith(st.split("-")[0]) and p["stratum"].endswith(st.split("-")[1]) and 1500 < p["response_length"] < 9000]
    chosen.append(int(rng.choice(c)))
log("paths", chosen, [paths[i]["stratum"] for i in chosen], [int(lens[i]) for i in chosen])
z = np.load(PROJECT / "outputs/zu_stats_100.npz"); mean_u = torch.from_numpy(z["mean_u"][l]).float(); std_u = torch.from_numpy(z["std_u"][l]).float()
unit = lambda v: v / v.norm(dim=-1, keepdim=True)
POOL = PROJECT / "outputs/work/pilot_zu_L20.f32"
mm = np.memmap(POOL, dtype=np.float32, mode="w+", shape=(N, D))
for i, off, a, b, x in stream(paths):
    mm[off + a:off + b] = unit((unit(x[:, l, :]) - mean_u) / std_u).numpy()
mm.flush(); pool = np.memmap(POOL, dtype=np.float32, mode="r", shape=(N, D)); log("pool")
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
ids = np.concatenate([np.arange(bounds[i], bounds[i + 1] - 1) for i in chosen]); pid = np.concatenate([np.full(lens[i] - 1, i) for i in chosen])
rt = np.empty(len(ids))
for s in range(0, len(ids), 8000):
    sl = slice(s, s + 8000); qi = ids[sl]
    Q = torch.from_numpy(np.ascontiguousarray(pool[qi])).to(dev); Nx = torch.from_numpy(np.ascontiguousarray(pool[qi + 1])).to(dev)
    t1 = ((Q - Nx).pow(2).sum(1))[:, None]; c = torch.zeros(len(qi), device=dev)
    for cs in range(0, N, 8192):
        P = torch.from_numpy(np.ascontiguousarray(pool[cs:cs + 8192])).to(dev)
        c += ((2 - 2 * (Q @ P.T)) < t1).sum(1)
    rt[sl] = (c - 1).clamp_min(0).cpu().numpy() + 1; log("block", s)
np.savez(PROJECT / "outputs/pilot_step2_L20.npz", ids=ids, path=pid, true_rank=rt); POOL.unlink(); log("done", len(ids))
