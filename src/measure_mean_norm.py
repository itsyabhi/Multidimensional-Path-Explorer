"""READ-ONLY measurement: does centring before L2-normalizing matter?  (Decision 6 in CLAUDE.md)

Streams the 100 subset paths one file at a time, in row chunks (never the whole file), and
for each layer accumulates, over all states of all paths:
  - sum of raw vectors               -> raw mean m_raw
  - sum of unit vectors x/||x||      -> unit mean m_unit
  - every state's norm               -> median / percentiles
Reports per layer:
  A. ||m_raw|| / median ||x||        (the number the plan asked for; polluted by giant states)
  B. ||m_unit||                      (in [0,1]; exact share of the unit vectors' second moment
                                      that is a COMMON offset: variance left after centring = 1-||m_unit||^2)
  C. share of ||m_unit||^2 carried by dimension 731 (the unexplained top-variance dim)
  D. per-path spread: mean over paths of ||m_unit_path - m_unit||  and  mean cosine(m_unit_path, m_unit)
     (is the offset shared by all paths, or does each path have its own?)
Never writes under pilot/. Output: outputs/mean_norm_100.json
Run:  RUN/.venv/bin/python src/measure_mean_norm.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

PROJECT = Path(__file__).resolve().parent.parent
RUN = PROJECT / "Data/.local/share/llmvis-experiment/runs/pilot-16384-445c2fa33aff"
SUBSET = PROJECT / "outputs/subset_100.json"
OUT = PROJECT / "outputs/mean_norm_100.json"
CHUNK = 1024          # rows per read: 1024 x 4 x 5120 x 2 B = 42 MB BF16
DIM_TOP = 731         # top-variance dimension from the audit
LAYERS = [10, 20, 30, 40]


def main():
    sub = json.loads(SUBSET.read_text())
    paths = sub["paths"]
    n_paths = len(paths)
    D = 5120

    sum_raw = np.zeros((4, D))
    sum_unit = np.zeros((4, D))
    path_unit_sum = np.zeros((n_paths, 4, D))
    path_len = np.zeros(n_paths, dtype=np.int64)
    norms = [np.empty(sub["total_states"], dtype=np.float32) for _ in range(4)]
    off = 0
    t0 = time.time()

    for i, p in enumerate(paths):
        with safe_open(str(RUN / p["tensor_path"]), framework="pt", device="cpu") as f:
            if f.get_tensor("layer_numbers").tolist() != LAYERS:
                sys.exit(f"unexpected layers in {p['sample_id']}")
            sl = f.get_slice("residual")
            T = sl.get_shape()[0]
            if T != p["response_length"]:
                sys.exit(f"length mismatch in {p['sample_id']}")
            for a in range(0, T, CHUNK):
                b = min(a + CHUNK, T)
                x = sl[a:b].float()                       # [c, 4, 5120] float32
                if not torch.isfinite(x).all():
                    sys.exit(f"non-finite values in {p['sample_id']} rows {a}:{b}")
                nrm = x.norm(dim=2)                       # [c, 4]
                u = x / nrm.unsqueeze(2)
                sum_raw += x.sum(0).double().numpy()
                us = u.sum(0).double().numpy()
                sum_unit += us
                path_unit_sum[i] += us
                for l in range(4):
                    norms[l][off + a: off + b] = nrm[:, l].numpy()
        path_len[i] = T
        off += T
        if (i + 1) % 5 == 0 or i == n_paths - 1:
            print(f"[{time.time() - t0:7.0f}s] path {i + 1}/{n_paths}  states {off}", flush=True)

    assert off == sub["total_states"], (off, sub["total_states"])
    N = off
    m_raw = sum_raw / N
    m_unit = sum_unit / N
    path_mean = path_unit_sum / path_len[:, None, None]   # per-path mean of unit vectors

    res = {"n_paths": n_paths, "n_states": int(N), "layers": {}}
    for l, L in enumerate(LAYERS):
        nl = norms[l]
        med = float(np.median(nl))
        mr = float(np.linalg.norm(m_raw[l]))
        mu = float(np.linalg.norm(m_unit[l]))
        share731 = float(m_unit[l, DIM_TOP] ** 2 / mu ** 2)
        pm = path_mean[:, l, :]
        spread = np.linalg.norm(pm - m_unit[l], axis=1)
        cos = (pm @ m_unit[l]) / (np.linalg.norm(pm, axis=1) * mu)
        res["layers"][str(L)] = {
            "median_norm": med,
            "norm_p1_p99_max": [float(np.percentile(nl, 1)), float(np.percentile(nl, 99)), float(nl.max())],
            "A_raw_mean_norm": mr,
            "A_ratio_rawmean_over_median_norm": mr / med,
            "B_unit_mean_norm": mu,
            "B_variance_left_after_centring": 1.0 - mu ** 2,
            "C_dim731_share_of_unit_mean_sq": share731,
            "D_path_mean_vs_global_mean_dist_mean_median_max": [float(spread.mean()), float(np.median(spread)), float(spread.max())],
            "D_path_mean_cosine_to_global_min_median_max": [float(cos.min()), float(np.median(cos)), float(cos.max())],
        }
    OUT.write_text(json.dumps(res, indent=1))

    print(f"\nstates {N}")
    for L in LAYERS:
        r = res["layers"][str(L)]
        print(f"\nLayer {L}")
        print(f"  median ||x||                       {r['median_norm']:.1f}   (p1/p99/max {', '.join(f'{v:.1f}' for v in r['norm_p1_p99_max'])})")
        print(f"  A ||mean raw|| / median ||x||       {r['A_ratio_rawmean_over_median_norm']:.3f}")
        print(f"  B ||mean of unit vectors||          {r['B_unit_mean_norm']:.3f}   -> variance left after centring {r['B_variance_left_after_centring']:.3f}")
        print(f"  C dim 731 share of ||m_unit||^2     {r['C_dim731_share_of_unit_mean_sq']:.3f}")
        print(f"  D per-path mean vs global: dist mean/median/max {[round(v, 3) for v in r['D_path_mean_vs_global_mean_dist_mean_median_max']]}")
        print(f"  D per-path mean cosine to global min/median/max {[round(v, 3) for v in r['D_path_mean_cosine_to_global_min_median_max']]}")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
