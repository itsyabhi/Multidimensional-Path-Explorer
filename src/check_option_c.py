"""READ-ONLY risk checks for option c (normalize, subtract unit mean, renormalize) vs option a (normalize only).
One streaming pass over all 438,161 states (100 paths). Per layer:
  R1  divisor ||u - m_unit|| in option c: min / p0.1 / p1 / median / max, count below 0.1 and 0.2
      (a tiny divisor would blow a state up).
  R3  time structure: median distance between CONSECUTIVE states vs median distance between two states of the SAME path
      far apart in time (row i vs row i+c//2 in the chunk), for a and for c; their ratio says how 'smooth' the path
      looks in each preparation (lower = smoother). Also median consecutive cosine in each preparation.
Output: outputs/check_option_c_100.json
Run: RUN/.venv/bin/python -W ignore src/check_option_c.py
"""
import json
import numpy as np
import torch
from verify_centring import stream, PROJECT, SUBSET, LAYERS

sub = json.loads(SUBSET.read_text())
paths = sub["paths"]
N = sub["total_states"]
c = np.load(PROJECT / "outputs/centres_100.npz")
mu = torch.from_numpy(c["m_unit"]).float()
unit = lambda v: v / v.norm(dim=-1, keepdim=True)

div = [[] for _ in range(4)]
cons = {(l, v): [] for l in range(4) for v in "ac"}
far = {(l, v): [] for l in range(4) for v in "ac"}
prev = {}
last_path = -1
for i, off, a, b, x in stream(paths):
    if i != last_path:
        prev = {}
        last_path = i
    for l in range(4):
        u = unit(x[:, l, :])
        w = u - mu[l]
        dn = w.norm(dim=1)
        div[l].append(dn.numpy())
        cc = w / dn.unsqueeze(1)
        for v, M in (("a", u), ("c", cc)):
            if (l, v) in prev:
                first = (M[0] - prev[(l, v)]).norm().unsqueeze(0)
            else:
                first = torch.empty(0)
            d = (M[1:] - M[:-1]).norm(dim=1)
            cons[(l, v)].append(torch.cat([first, d]).numpy())
            n = M.shape[0]
            if n >= 100:
                far[(l, v)].append((M - torch.roll(M, n // 2, 0)).norm(dim=1).numpy())
            prev[(l, v)] = M[-1].clone()

res = {}
for l, L in enumerate(LAYERS):
    d = np.concatenate(div[l])
    r = {"divisor_stats": {"min": float(d.min()), "p0.1": float(np.percentile(d, 0.1)), "p1": float(np.percentile(d, 1)),
                           "median": float(np.median(d)), "max": float(d.max()),
                           "count_below_0.1": int((d < 0.1).sum()), "count_below_0.2": int((d < 0.2).sum()), "n": int(len(d))}}
    for v in "ac":
        cs = np.concatenate(cons[(l, v)]); fs = np.concatenate(far[(l, v)])
        r[v] = {"median_consecutive_dist": float(np.median(cs)), "median_far_same_path_dist": float(np.median(fs)),
                "ratio_consecutive_over_far": float(np.median(cs) / np.median(fs)),
                "median_consecutive_cosine": float(1 - np.median(cs) ** 2 / 2)}
    res[str(L)] = r
(PROJECT / "outputs/check_option_c_100.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
