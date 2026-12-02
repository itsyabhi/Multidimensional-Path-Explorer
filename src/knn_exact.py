"""EXACT 10 nearest neighbours of EVERY state, on all 5,120 numbers of the chosen preparation zu, for ONE layer.
READ-ONLY on the data (only writes under outputs/).

  zu:  u = x/||x||;  w = (u - mean_u)/std_u;  result = w/||w||   (mean_u, std_u from outputs/zu_stats_100.npz)
  All results have length 1, so squared distance = 2 - 2*cos. Neighbours exclude the state itself.
  State order = the 100 paths of outputs/subset_100.json in file order, tokens in time order (global state id =
  path offset + token index). Neighbours come from ALL 438,161 states (same path and other paths).

Steps (resumable: if stopped, run the same command again and it continues):
  1. one streaming pass writes the prepared vectors of this layer to outputs/work/zu_L{L}.f32 (float32, ~9 GB, deleted at the end)
     and, once, the original lengths of every state, all 4 layers -> outputs/state_norms_100.npy [N,4]
  2. query blocks of 8192 states are compared with the whole pool (streamed in chunks of 8192) on the fastest device
  3. after every block the result is flushed and progress saved (outputs/work/knn_L{L}_progress.json)
  4. checks: first block and the end are verified against a float64 CPU brute force on random states
Outputs: outputs/knn_zu_L{L}_idx.npy (int32 [N,10]), outputs/knn_zu_L{L}_dist.npy (float32 [N,10], Euclidean distance on
unit vectors, nearest first), outputs/knn_zu_L{L}_meta.json
Run: caffeinate -i RUN/.venv/bin/python -W ignore src/knn_exact.py 20
"""
import json
import sys
import time

import numpy as np
import torch
from verify_centring import stream, PROJECT, SUBSET, LAYERS

D = 5120
K = 10
BQ = 8192
CP = 8192
T0 = time.time()
log = lambda *a: print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)

L = int(sys.argv[1])
l = LAYERS.index(L)
sub = json.loads(SUBSET.read_text())
paths = sub["paths"]
N = sub["total_states"]
WORK = PROJECT / "outputs/work"
WORK.mkdir(exist_ok=True)
POOL = WORK / f"zu_L{L}.f32"
PREP_OK = WORK / f"zu_L{L}.ready"
PROG = WORK / f"knn_L{L}_progress.json"
IDX = PROJECT / f"outputs/knn_zu_L{L}_idx.npy"
DST = PROJECT / f"outputs/knn_zu_L{L}_dist.npy"
META = PROJECT / f"outputs/knn_zu_L{L}_meta.json"
NORMS = PROJECT / "outputs/state_norms_100.npy"

z = np.load(PROJECT / "outputs/zu_stats_100.npz")
mean_u = torch.from_numpy(z["mean_u"][l]).float(); std_u = torch.from_numpy(z["std_u"][l]).float()
unit = lambda v: v / v.norm(dim=-1, keepdim=True)

# ---- 1. prepare
if not PREP_OK.exists():
    mm = np.memmap(POOL, dtype=np.float32, mode="w+", shape=(N, D))
    norms = np.empty((N, 4), np.float32)
    for i, off, a, b, x in stream(paths):
        norms[off + a:off + b] = x.norm(dim=2).numpy()
        mm[off + a:off + b] = unit((unit(x[:, l, :]) - mean_u) / std_u).numpy()
        if a == 0 and i % 10 == 9:
            log(f"prepare path {i + 1}/{len(paths)}")
    mm.flush(); del mm
    if not NORMS.exists():
        np.save(NORMS, norms)
    PREP_OK.write_text("ok")
    log("prepared", POOL)
pool = np.memmap(POOL, dtype=np.float32, mode="r", shape=(N, D))

# ---- device: use the GPU if it exists, and verify it against float64 CPU below
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
log("device", dev)


def verify(qids, tag):
    """exact top-K by float64 CPU brute force for the given states; compare distances with the stored result."""
    idx = np.load(IDX, mmap_mode="r"); dst = np.load(DST, mmap_mode="r")
    worst = 0.0; set_mismatch = 0
    for q in qids:
        qv = torch.from_numpy(np.ascontiguousarray(pool[q])).double()
        best = torch.full((K,), float("inf"), dtype=torch.float64); bi = torch.full((K,), -1, dtype=torch.long)
        for cs in range(0, N, 32768):
            P = torch.from_numpy(np.ascontiguousarray(pool[cs:cs + 32768])).double()
            d = (P - qv).pow(2).sum(1).sqrt()
            if cs <= q < cs + len(d):
                d[q - cs] = float("inf")
            top = torch.cat([best, d]).topk(K, largest=False)
            cand = torch.cat([bi, torch.arange(cs, cs + len(d))])
            best, bi = top.values, cand[top.indices]
        diff = float((best.float() - torch.from_numpy(np.array(dst[q]))).abs().max())
        worst = max(worst, diff)
        if set(bi.tolist()) != set(np.array(idx[q]).tolist()):
            set_mismatch += 1
    log(f"verify {tag}: {len(qids)} states, worst |distance diff| = {worst:.2e}, neighbour-set differences (ties allowed) = {set_mismatch}")
    return {"n": len(qids), "worst_abs_distance_diff": worst, "neighbour_set_differences": set_mismatch}


# ---- 2. blocks
nblocks = (N + BQ - 1) // BQ
if PROG.exists():
    nxt = json.loads(PROG.read_text())["next_block"]
    idx_mm = np.lib.format.open_memmap(IDX, mode="r+"); dst_mm = np.lib.format.open_memmap(DST, mode="r+")
    log("resuming at block", nxt, "of", nblocks)
else:
    nxt = 0
    idx_mm = np.lib.format.open_memmap(IDX, mode="w+", dtype=np.int32, shape=(N, K))
    dst_mm = np.lib.format.open_memmap(DST, mode="w+", dtype=np.float32, shape=(N, K))
checks = {}
tb = time.time()
for b in range(nxt, nblocks):
    bs, be = b * BQ, min((b + 1) * BQ, N)
    Q = torch.from_numpy(np.ascontiguousarray(pool[bs:be])).to(dev)
    nq = be - bs
    best_d = torch.full((nq, K), float("inf"), device=dev)
    best_i = torch.full((nq, K), -1, dtype=torch.long, device=dev)
    for cs in range(0, N, CP):
        ce = min(cs + CP, N)
        P = torch.from_numpy(np.ascontiguousarray(pool[cs:ce])).to(dev)
        d = 2 - 2 * (Q @ P.T)
        lo, hi = max(bs, cs), min(be, ce)
        if lo < hi:
            r = torch.arange(lo, hi, device=dev)
            d[r - bs, r - cs] = float("inf")
        top = d.topk(K, dim=1, largest=False)
        cd = torch.cat([best_d, top.values], 1)
        ci = torch.cat([best_i, top.indices + cs], 1)
        t2 = cd.topk(K, dim=1, largest=False)
        best_d, best_i = t2.values, ci.gather(1, t2.indices)
    idx_mm[bs:be] = best_i.cpu().numpy().astype(np.int32)
    dst_mm[bs:be] = best_d.clamp_min(0).sqrt().cpu().numpy()
    idx_mm.flush(); dst_mm.flush()
    PROG.write_text(json.dumps({"next_block": b + 1}))
    done = b + 1 - nxt
    el = time.time() - tb
    log(f"block {b + 1}/{nblocks} done; elapsed {el / 60:.1f} min; ETA {(nblocks - b - 1) * el / done / 60:.1f} min")
    if b == nxt:   # first block of this run: check the GPU result against exact float64 CPU
        rs = np.random.default_rng(100 + b).choice(np.arange(bs, be), 16, replace=False)
        checks["first_block"] = verify(sorted(rs.tolist()), "first block")
        if checks["first_block"]["worst_abs_distance_diff"] > 1e-3:
            sys.exit("GPU/CPU mismatch: stopping")

# ---- 3. final checks and meta
rs = np.random.default_rng(7).choice(N, 48, replace=False)
checks["final_random_states"] = verify(sorted(rs.tolist()), "end")
idx_all = np.load(IDX, mmap_mode="r")
checks["no_self_neighbour"] = bool(all((np.array(idx_all[s:s + 50000]) != np.arange(s, min(s + 50000, N))[:, None]).all() for s in range(0, N, 50000)))
checks["no_unfilled_slots"] = bool(all((np.array(idx_all[s:s + 50000]) >= 0).all() for s in range(0, N, 50000)))
META.write_text(json.dumps({"layer": L, "n_states": N, "k": K, "device": str(dev), "preparation": "zu", "minutes_this_run": (time.time() - tb) / 60,
                            "checks": checks, "note": "global state id = path offset (file order of subset_100.json) + token index"}, indent=1))
log("checks", json.dumps(checks))
POOL.unlink(); PREP_OK.unlink()
log("done; pool file deleted")
