"""PILOT (layer 20, 30,000 random steps t -> t+1 inside a path). READ-ONLY on data. Question: is a rank-based step score informative?
For each sampled step: d_step = distance between zu(t) and zu(t+1); true_rank = number of ALL 438,161 states closer to t than t+1 is (exact, GPU);
random_pair_rank_ref = same count for a random state instead of t+1. Saves outputs/pilot_step_L20.npz (ids, d_step, true_rank, random_rank).
Run: RUN/.venv/bin/python -W ignore src/pilot_step.py"""
import json, time, numpy as np, torch
from verify_centring import stream, PROJECT, SUBSET, LAYERS
T0 = time.time(); log = lambda *a: print(f"[{time.time()-T0:5.0f}s]", *a, flush=True)
L = 20; l = LAYERS.index(L); D = 5120
sub = json.loads(SUBSET.read_text()); paths = sub["paths"]; N = sub["total_states"]
lens = np.array([p["response_length"] for p in paths]); bounds = np.concatenate([[0], np.cumsum(lens)])
z = np.load(PROJECT / "outputs/zu_stats_100.npz"); mean_u = torch.from_numpy(z["mean_u"][l]).float(); std_u = torch.from_numpy(z["std_u"][l]).float()
unit = lambda v: v / v.norm(dim=-1, keepdim=True)
WORK = PROJECT / "outputs/work"; WORK.mkdir(exist_ok=True); POOL = WORK / "pilot_zu_L20.f32"
mm = np.memmap(POOL, dtype=np.float32, mode="w+", shape=(N, D))
for i, off, a, b, x in stream(paths):
    mm[off + a:off + b] = unit((unit(x[:, l, :]) - mean_u) / std_u).numpy()
mm.flush(); log("pool written")
pool = np.memmap(POOL, dtype=np.float32, mode="r", shape=(N, D))
rng = np.random.default_rng(11); is_last = np.zeros(N, bool); is_last[bounds[1:] - 1] = True
cand = np.flatnonzero(~is_last); ids = np.sort(rng.choice(cand, 30000, replace=False))
other = rng.choice(N, 30000, replace=False)
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
Q = torch.from_numpy(np.ascontiguousarray(pool[ids])).to(dev); Nx = torch.from_numpy(np.ascontiguousarray(pool[ids + 1])).to(dev); Rn = torch.from_numpy(np.ascontiguousarray(pool[other])).to(dev)
d_step = (Q - Nx).pow(2).sum(1).sqrt(); d_rand = (Q - Rn).pow(2).sum(1).sqrt()
c1 = torch.zeros(len(ids), device=dev); c2 = torch.zeros(len(ids), device=dev)
t1 = (d_step ** 2)[:, None]; t2 = (d_rand ** 2)[:, None]
for cs in range(0, N, 8192):
    P = torch.from_numpy(np.ascontiguousarray(pool[cs:cs + 8192])).to(dev)
    d2 = 2 - 2 * (Q @ P.T)
    c1 += (d2 < t1).sum(1); c2 += (d2 < t2).sum(1)
# ranks: states strictly closer than the step partner, excluding t itself (distance 0 < d_step counts once) -> subtract 1
r_true = (c1 - 1).clamp_min(0).cpu().numpy() + 1; r_rand = (c2 - 1).clamp_min(0).cpu().numpy() + 1
np.savez(PROJECT / "outputs/pilot_step_L20.npz", ids=ids, d_step=d_step.cpu().numpy(), d_rand=d_rand.cpu().numpy(), true_rank=r_true, random_rank=r_rand)
q = lambda v: [float(np.percentile(v, p)) for p in (5, 25, 50, 75, 95)]
log("d_step pct 5/25/50/75/95", q(d_step.cpu().numpy())); log("d_random pct", q(d_rand.cpu().numpy()))
log("true rank of t+1 pct", q(r_true)); log("rank of a RANDOM state pct", q(r_rand))
POOL.unlink(); log("done")
