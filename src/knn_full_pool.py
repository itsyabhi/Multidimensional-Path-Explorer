"""READ-ONLY: do the preparation variants (a, b, c, e) give the same nearest neighbours?
Exact search over the FULL pool of 438,161 states (not a thinned sample).

  Q = 2000 random states (seed 2) are the 'questions'. One streaming pass over all 100 files; for every
  layer and variant, each chunk of pool states is prepared the same way as the questions and compared
  with all questions; the 10 closest states found anywhere (excluding the question itself) are kept.
  All four variants end with unit-length vectors, so squared distance = 2 - 2*cos.
Variants: a normalize | b subtract raw mean then normalize | c normalize, subtract unit mean, renormalize
          | e zero dimension 731 then normalize.
Centres come from outputs/centres_100.npz (verify_centring.py).
Extra: how many neighbours are in the same path / within 5 tokens of the question (temporal neighbours).
Output: outputs/knn_full_pool_100.json.  Run: RUN/.venv/bin/python -W ignore src/knn_full_pool.py
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
from verify_centring import stream, PROJECT, SUBSET, LAYERS, DIM

NQ = 2000
K = 10
VARS = ["a", "b", "c", "e"]
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def unit(v):
    return v / v.norm(dim=-1, keepdim=True)


def prepare(x, l, name, mr, mu):
    """x: [c, D] float32 raw states at layer index l -> [c, D] prepared unit vectors."""
    if name == "a":
        return unit(x)
    if name == "b":
        return unit(x - mr[l])
    if name == "c":
        return unit(unit(x) - mu[l])
    y = x.clone(); y[:, DIM] = 0
    return unit(y)


def main():
    sub = json.loads(SUBSET.read_text())
    paths = sub["paths"]
    N = sub["total_states"]
    lens = np.array([p["response_length"] for p in paths])
    bounds = np.concatenate([[0], np.cumsum(lens)])
    c = np.load(PROJECT / "outputs/centres_100.npz")
    mr = torch.from_numpy(c["m_raw"]).float(); mu = torch.from_numpy(c["m_unit"]).float()

    rng = np.random.default_rng(2)
    qidx = np.sort(rng.choice(N, NQ, replace=False))
    # pass 0: gather the question states
    rows = []
    for i, off, a, b, x in stream(paths):
        sel = qidx[(qidx >= off + a) & (qidx < off + b)] - (off + a)
        if len(sel):
            rows.append(x[torch.from_numpy(sel)].clone())
    Q = torch.cat(rows)
    assert Q.shape[0] == NQ
    log("questions gathered", tuple(Q.shape))
    Qp = {(l, v): prepare(Q[:, l, :], l, v, mr, mu) for l in range(4) for v in VARS}
    qg = torch.from_numpy(qidx)

    INF = float("inf")
    best_d = {k: torch.full((NQ, K), INF) for k in Qp}
    best_i = {k: torch.full((NQ, K), -1, dtype=torch.long) for k in Qp}
    nchunk = 0
    for i, off, a, b, x in stream(paths):
        g0 = off + a
        gidx = torch.arange(g0, off + b)
        inr = ((qg >= g0) & (qg < off + b)).nonzero().flatten()
        for l in range(4):
            xl = x[:, l, :]
            for v in VARS:
                P = prepare(xl, l, v, mr, mu)                      # [c, D]
                d = 2 - 2 * (Qp[(l, v)] @ P.T)                      # [NQ, c]
                if len(inr):
                    d[inr, (qg[inr] - g0)] = INF                    # exclude the question itself
                alld = torch.cat([best_d[(l, v)], d], dim=1)
                alli = torch.cat([best_i[(l, v)], gidx.expand(NQ, -1)], dim=1)
                top = alld.topk(K, dim=1, largest=False)
                best_d[(l, v)] = top.values
                best_i[(l, v)] = alli.gather(1, top.indices)
        nchunk += 1
        if (b == paths[i]["response_length"]) and i % 10 == 9:
            log(f"path {i + 1}/100")

    path_of = lambda g: np.searchsorted(bounds, g, side="right") - 1
    qpath = path_of(qidx)
    res = {"n_questions": NQ, "k": K, "pool": int(N), "layers": {}}
    pairs = [("a", "b"), ("a", "c"), ("b", "c"), ("a", "e"), ("b", "e"), ("c", "e")]
    for l, L in enumerate(LAYERS):
        out = {"knn_overlap": {}, "variants": {}}
        for p, q in pairs:
            A = best_i[(l, p)]; B = best_i[(l, q)]
            ov = (A.unsqueeze(2) == B.unsqueeze(1)).any(2).float().sum(1) / K
            out["knn_overlap"][f"{p}-{q}"] = round(float(ov.mean()), 4)
        for v in VARS:
            nb = best_i[(l, v)].numpy()
            npth = path_of(nb)
            same = (npth == qpath[:, None])
            near = same & (np.abs(nb - qidx[:, None]) <= 5)
            out["variants"][v] = {
                "frac_neighbours_same_path": round(float(same.mean()), 4),
                "frac_neighbours_within_5_tokens": round(float(near.mean()), 4),
                "mean_dist_to_10th_neighbour": round(float(best_d[(l, v)][:, -1].mean()), 4),
            }
        res["layers"][str(L)] = out
        log(f"layer {L}", out["knn_overlap"])
    (PROJECT / "outputs/knn_full_pool_100.json").write_text(json.dumps(res, indent=1))
    log("wrote outputs/knn_full_pool_100.json")


if __name__ == "__main__":
    main()
