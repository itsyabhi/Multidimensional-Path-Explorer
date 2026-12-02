"""Display text for tokens that are only PARTS of a multi-byte character (about 1% of tokens): the character is shown on the last token of its group, earlier byte-tokens show a small placeholder.
Verifies that, with the placeholders removed, the joined display texts equal the stored decoded_response for ALL 100 paths. Writes app/data/token_display.json {state index: text} and outputs/token_display_summary.json.
Run: RUN/.venv/bin/python -I -W ignore src/export_token_display.py"""
import json, collections
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
PROJECT = Path(__file__).resolve().parent.parent; RUN = PROJECT / "Data/.local/share/llmvis-experiment/runs/pilot-16384-445c2fa33aff"
tok = Tokenizer.from_file(str(PROJECT / "Data/tokenizer/tokenizer.json")); paths = json.loads((PROJECT / "outputs/subset_100.json").read_text())["paths"]
PH = "▫"; over = {}; o = 0; exact = 0; chars = collections.Counter(); nplace = 0; bad = []
single = {}
def one(u):
    if u not in single: single[u] = tok.decode([u], skip_special_tokens=False)
    return single[u]
for pi, p in enumerate(paths):
    m = json.loads((RUN / p["metadata_path"]).read_text()); ids = m["generated_token_ids"]; n = len(ids); i = 0; joined = []
    while i < n:
        s = one(ids[i])
        if "�" not in s: joined.append(s); i += 1; continue
        j = i + 1
        while j < min(i + 10, n) and "�" in tok.decode(ids[i:j], skip_special_tokens=False): j += 1
        grp = tok.decode(ids[i:j], skip_special_tokens=False)
        if "�" in grp: over[o + i] = "�"; joined.append(""); i += 1; bad.append(pi); continue   # undecodable byte run (kept as the replacement character)
        for k in range(i, j - 1): over[o + k] = PH; nplace += 1
        over[o + j - 1] = grp; chars[grp] += 1; joined.append(grp); i = j
    if "".join(joined) == m["decoded_response"]: exact += 1
    else: bad.append(pi)
    o += n
json.dump({str(k): v for k, v in over.items()}, open(PROJECT / "app/data/token_display.json", "w"), ensure_ascii=False)
summ = {"paths_with_exact_text_match": exact, "of": len(paths), "states_with_override": len(over), "placeholder_states": nplace, "undecodable_or_mismatching_paths": sorted(set(bad)), "most_common_completed_characters": [[c, k] for c, k in chars.most_common(15)]}
json.dump(summ, open(PROJECT / "outputs/token_display_summary.json", "w"), indent=1, ensure_ascii=False); print(json.dumps(summ, indent=1, ensure_ascii=False))
