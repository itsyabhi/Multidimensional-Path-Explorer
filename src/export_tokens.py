"""Export token data for the app (+ small token statistics). READ-ONLY on the data. Needs the verified tokenizer (src/token_check.py).
Writes app/data/token_id.u32 (token id per state), region.u8 (0 control, 1 thinking, 2 final_answer), kind.u8 (0 word, 1 digit, 2 punctuation/symbol, 3 whitespace, 4 special, 5 partial bytes),
app/data/tokens.json (id -> text, unique ids of the 100 paths) and outputs/token_summary.json.
Run: RUN/.venv/bin/python -I -W ignore src/export_tokens.py"""
import json, collections
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
PROJECT = Path(__file__).resolve().parent.parent; RUN = PROJECT / "Data/.local/share/llmvis-experiment/runs/pilot-16384-445c2fa33aff"
tok = Tokenizer.from_file(str(PROJECT / "Data/tokenizer/tokenizer.json"))
paths = json.loads((PROJECT / "outputs/subset_100.json").read_text())["paths"]; N = sum(p["response_length"] for p in paths)
ids = np.empty(N, np.uint32); region = np.zeros(N, np.uint8); o = 0; RMAP = {"control": 0, "thinking": 1, "final_answer": 2}
for p in paths:
    m = json.loads((RUN / p["metadata_path"]).read_text()); t = m["generated_token_ids"]; n = len(t); assert n == p["response_length"]
    ids[o:o + n] = t; covered = np.zeros(n, bool)
    for r in m["token_regions"]:
        region[o + r["start"]:o + r["end"]] = RMAP[r["region"]]; covered[r["start"]:r["end"]] = True
    assert covered.all(); o += n
assert o == N
uniq = np.unique(ids); text = {int(u): tok.decode([int(u)], skip_special_tokens=False) for u in uniq}
def kind(u, s):
    if u >= 151643: return 4
    if s.strip() == "": return 3
    if "�" in s: return 5
    t = s.strip()
    if all(c.isdigit() for c in t): return 1
    if any(c.isalpha() for c in t): return 0
    return 2
kmap = {u: kind(u, s) for u, s in text.items()}; kind_arr = np.fromiter((kmap[int(x)] for x in ids), np.uint8, N)
ids.tofile(PROJECT / "app/data/token_id.u32"); region.tofile(PROJECT / "app/data/region.u8"); kind_arr.tofile(PROJECT / "app/data/kind.u8")
json.dump({str(k): v for k, v in text.items()}, open(PROJECT / "app/data/tokens.json", "w"), ensure_ascii=False)
KN = ["word", "digit", "punctuation/symbol", "whitespace", "special", "partial bytes"]; RN = ["control", "thinking", "final_answer"]
summ = {"n_states": int(N), "unique_tokens": int(len(uniq)), "region_share": {RN[r]: round(float((region == r).mean()), 4) for r in range(3)}, "kind_share": {KN[k]: round(float((kind_arr == k).mean()), 4) for k in range(6)}}
cnt = collections.Counter(ids.tolist()); summ["top_tokens"] = [[repr(text[u]), c, round(c / N, 4)] for u, c in cnt.most_common(15)]
# giants (rule from the earlier analysis: norm / path-median norm > 3 at layer 20 or 30) and what token they sit on
norms = np.load(PROJECT / "outputs/state_norms_100.npy"); lens = np.array([p["response_length"] for p in paths]); b = np.concatenate([[0], np.cumsum(lens)])
med = np.stack([np.median(norms[b[i]:b[i + 1]], axis=0) for i in range(100)]); ratio = norms / np.repeat(med, lens, axis=0); g = (ratio[:, 1] > 3) | (ratio[:, 2] > 3); assert g.sum() == 87
gc = collections.Counter(ids[g].tolist()); summ["giants"] = {"n": int(g.sum()), "tokens": [[repr(text[u]), c, "share of all uses of this token that are giants: %.4f" % (c / cnt[u])] for u, c in gc.most_common(12)],
                                                              "kind_share": {KN[k]: round(float((kind_arr[g] == k).mean()), 3) for k in range(6)}, "region_share": {RN[r]: round(float((region[g] == r).mean()), 3) for r in range(3)}}
# trust by region/kind (layer 20 t-SNE and UMAP; mean log10 rank of the 5 true neighbours; lower = better)
for m in ("tsne", "umap"):
    lr = np.load(PROJECT / f"outputs/ql_L20_{m}.npz")["log10rank"].mean(1)
    summ[f"mean_log10_rank_L20_{m}_by_region"] = {RN[r]: round(float(lr[region == r].mean()), 3) for r in range(3)}
    summ[f"mean_log10_rank_L20_{m}_by_kind"] = {KN[k]: round(float(lr[kind_arr == k].mean()), 3) for k in range(6) if (kind_arr == k).any()}
json.dump(summ, open(PROJECT / "outputs/token_summary.json", "w"), indent=1, ensure_ascii=False); print(json.dumps(summ, indent=1, ensure_ascii=False))
