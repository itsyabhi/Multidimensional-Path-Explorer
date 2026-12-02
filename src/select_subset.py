"""Pick the development subset of paths (scheme B: oversample rare strata).

Reads ONLY index.parquet (no tensors). Writes outputs/subset_<N>.json.
Run with the run directory's venv python:
    RUN/.venv/bin/python src/select_subset.py

Quotas (user decision, 7 Nov 2026): math-correct 36, physics-correct 36,
math-incorrect 12, physics-incorrect 12, math-truncated 2, physics-truncated 2 (= 100).
Selection is random WITHIN each stratum with a fixed seed, so it is reproducible.
Each path keeps its stratum label so counts can be re-weighted later.
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

PROJECT = Path(__file__).resolve().parent.parent
RUN = PROJECT / "Data/.local/share/llmvis-experiment/runs/pilot-16384-445c2fa33aff"
SEED = 0

# (category, outcome, correct) -> how many to draw
QUOTAS = {
    ("math", "complete_valid", True): 36,
    ("physics", "complete_valid", True): 36,
    ("math", "complete_valid", False): 12,
    ("physics", "complete_valid", False): 12,
    ("math", "truncated", None): 2,
    ("physics", "truncated", None): 2,
}


def stratum_name(key):
    cat, outcome, correct = key
    return f"{cat}-{'truncated' if outcome == 'truncated' else ('correct' if correct else 'incorrect')}"


def main():
    cols = ["sample_id", "question_id", "category", "outcome", "correct",
            "response_length", "tensor_path", "metadata_path"]
    rows = pq.read_table(RUN / "index.parquet", columns=cols).to_pylist()

    pools = defaultdict(list)
    for r in rows:
        pools[(r["category"], r["outcome"], r["correct"])].append(r)

    # Fail loudly if the index has a stratum we did not plan for (a silent miss would skew the subset).
    unknown = set(pools) - set(QUOTAS)
    if unknown:
        sys.exit(f"Unplanned strata in index: {unknown}")

    rng = random.Random(SEED)
    chosen = []
    for key, quota in QUOTAS.items():
        pool = sorted(pools[key], key=lambda r: r["sample_id"])  # fixed order before sampling
        if len(pool) < quota:
            sys.exit(f"Stratum {key} has only {len(pool)} paths, need {quota}")
        for r in rng.sample(pool, quota):
            chosen.append({**r, "stratum": stratum_name(key), "stratum_pool_size": len(pool)})

    chosen.sort(key=lambda r: r["sample_id"])
    n = len(chosen)
    total = sum(r["response_length"] for r in chosen)

    print(f"paths chosen: {n}")
    print(f"{'stratum':20s} {'drawn':>5s} {'pool':>5s} {'states':>9s} {'mean len':>9s}")
    for name in sorted({r["stratum"] for r in chosen}):
        g = [r for r in chosen if r["stratum"] == name]
        s = sum(r["response_length"] for r in g)
        print(f"{name:20s} {len(g):5d} {g[0]['stratum_pool_size']:5d} {s:9d} {s / len(g):9.0f}")
    print(f"TOTAL states (sum of response_length): {total}")
    print(f"length min/median/max: {min(r['response_length'] for r in chosen)} / "
          f"{sorted(r['response_length'] for r in chosen)[n // 2]} / {max(r['response_length'] for r in chosen)}")

    out = PROJECT / "outputs" / f"subset_{n}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"seed": SEED, "n_paths": n, "total_states": total,
                               "quotas": {stratum_name(k): v for k, v in QUOTAS.items()},
                               "paths": chosen}, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
