"""EXACT 'false closeness' of every state (one layer): for each state and each picture (PCA, UMAP, t-SNE), its 5 nearest dots in the picture (outputs/fc_nb2d_L{L}_*.npy) and the RANK of each of those dots in the REAL 5,120-number zu space
(rank = number of states, the state itself included, whose real distance to the state is smaller than the real distance to that dot; 1 = the dot is also the nearest real neighbour). READ-ONLY on the data.
A tolerance of 1e-5 (squared distance) keeps the dot itself from counting as 'closer' because of rounding. Resumable. Output outputs/fc_counts_L{L}.npy int32 [N,15] (columns: PCA slots 1-5, UMAP 1-5, t-SNE 1-5) and outputs/fc_L{L}_meta.json
Run (from src/): caffeinate -i RUN/.venv/bin/python -I -W ignore false_closeness.py <layer>"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import numpy as np, torch
from verify_centring import stream, PROJECT, SUBSET, LAYERS
T0 = time.time(); log = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)
L = int(sys.argv[1]); l = LAYERS.index(L); D = 5120; BQ = BP = 8192; TOL = 1e-5
sub = json.loads(SUBSET.read_text()); paths = sub["paths"]; N = sub["total_states"]; WORK = PROJECT / "outputs/work"; WORK.mkdir(exist_ok=True)
POOL = WORK / f"fc_zu_L{L}.f32"; READY = WORK / f"fc_zu_L{L}.ready"; PROG = WORK / f"fc_L{L}_progress.json"; COUNTS = PROJECT / f"outputs/fc_counts_L{L}.npy"
z = np.load(PROJECT / "outputs/zu_stats_100.npz"); mean_u = torch.from_numpy(z["mean_u"][l]).float(); std_u = torch.from_numpy(z["std_u"][l]).float(); unit = lambda v: v / v.norm(dim=-1, keepdim=True)
if not READY.exists():
    mm = np.memmap(POOL, dtype=np.float32, mode="w+", shape=(N, D))
    for i, off, a, b, x in stream(paths): mm[off + a:off + b] = unit((unit(x[:, l, :]) - mean_u) / std_u).numpy()
    mm.flush(); del mm; READY.write_text("ok"); log("pool prepared")
pool = np.memmap(POOL, dtype=np.float32, mode="r", shape=(N, D)); METHODS = ("pca", "umap", "tsne")
NB = np.concatenate([np.load(PROJECT / f"outputs/fc_nb2d_L{L}_{m}.npy") for m in METHODS], axis=1).astype(np.int64); assert NB.shape == (N, 15)
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu"); log("device", dev)
nblocks = (N + BQ - 1) // BQ
if PROG.exists(): nxt = json.loads(PROG.read_text())["next_block"]; counts = np.lib.format.open_memmap(COUNTS, mode="r+"); log("resuming at block", nxt)
else: nxt = 0; counts = np.lib.format.open_memmap(COUNTS, mode="w+", dtype=np.int32, shape=(N, 15))
pilot = None
if L == 20 and (PROJECT / "outputs/meaning_false_neighbours_L20_perstate.npz").exists(): pilot = np.load(PROJECT / "outputs/meaning_false_neighbours_L20_perstate.npz")
def pilot_check(lo, hi):
    if pilot is None: return None
    q = pilot["q"]; sel = np.flatnonzero((q >= lo) & (q < hi))
    if len(sel) == 0: return None
    got = np.log10(np.maximum(counts[q[sel]], 1)); ref = np.concatenate([pilot[m][sel] for m in METHODS], axis=1)
    return {"states": int(len(sel)), "share_slots_equal": round(float((got == ref).mean()), 4), "max_abs_diff_in_log10": round(float(np.abs(got - ref).max()), 4), "mean_abs_diff_in_log10": round(float(np.abs(got - ref).mean()), 5)}
tb = time.time()
for b in range(nxt, nblocks):
    qs, qe = b * BQ, min((b + 1) * BQ, N); m = qe - qs; Q = torch.from_numpy(np.ascontiguousarray(pool[qs:qe])).to(dev); idx = NB[qs:qe]
    thr = torch.empty(m, 15, device=dev)
    for j in range(15):
        Pn = torch.from_numpy(pool[idx[:, j]]).to(dev); thr[:, j] = 2 - 2 * (Q * Pn).sum(1); del Pn
    thr = thr - TOL; cnt = torch.zeros(m, 15, dtype=torch.int64, device=dev)
    for cs in range(0, N, BP):
        P = torch.from_numpy(np.ascontiguousarray(pool[cs:min(cs + BP, N)])).to(dev); d2 = 2 - 2 * (Q @ P.T)
        for j in range(15): cnt[:, j] += (d2 < thr[:, j:j + 1]).sum(1)
        del P, d2
    counts[qs:qe] = cnt.cpu().numpy().astype(np.int32); counts.flush(); PROG.write_text(json.dumps({"next_block": b + 1})); el = time.time() - tb; done = b + 1 - nxt
    log(f"block {b + 1}/{nblocks}; elapsed {el / 60:.1f} min; ETA {(nblocks - b - 1) * el / done / 60:.1f} min")
    if b == nxt:
        pc = pilot_check(qs, qe); log("pilot check after first block:", pc)
        if pc and (pc["mean_abs_diff_in_log10"] > 0.02): sys.exit("mismatch with the pilot: stopping")
# ---- final checks
checks = {"pilot_all_states": pilot_check(0, N)}; rng = np.random.default_rng(3); bad = 0; maxd = 0; tot = 0
for s in rng.choice(N, 8, replace=False):
    q = torch.from_numpy(np.ascontiguousarray(pool[s])).double(); thr = []
    for j in range(15): thr.append(float(((torch.from_numpy(np.ascontiguousarray(pool[NB[s, j]])).double() - q) ** 2).sum()) - TOL)
    cnt = np.zeros(15, np.int64)
    for cs in range(0, N, 32768):
        d = ((torch.from_numpy(np.ascontiguousarray(pool[cs:cs + 32768])).double() - q) ** 2).sum(1)
        for j in range(15): cnt[j] += int((d < thr[j]).sum())
    diff = np.abs(cnt - counts[s].astype(np.int64)); bad += int((diff > 0).sum()); maxd = max(maxd, int(diff.max())); tot += 15
checks["float64_brute_force_8_states_x_15_slots"] = {"slots_that_differ": bad, "of": tot, "max_difference_in_rank": maxd}
checks["all_counts_at_least_1"] = bool((counts[:] >= 1).all()); log("checks", json.dumps(checks))
(PROJECT / f"outputs/fc_L{L}_meta.json").write_text(json.dumps({"layer": L, "n_states": N, "minutes": (time.time() - tb) / 60, "tolerance": TOL, "checks": checks}, indent=1))
POOL.unlink(); READY.unlink(); log("done; pool deleted")
