"""Verify the downloaded Qwen3-14B tokenizer (Data/tokenizer/tokenizer.json, revision 40c06982...) against the stored data. READ-ONLY.
For each of the 100 subset paths: decode generated_token_ids (metadata.json) with the tokenizer and compare with the stored decoded_response; also check len(ids) == response_length.
Run: RUN/.venv/bin/python -I -W ignore src/token_check.py   (-I: isolated mode, the downloaded files are only parsed as data)"""
import json, sys
from pathlib import Path
from tokenizers import Tokenizer
PROJECT = Path(__file__).resolve().parent.parent; RUN = PROJECT / "Data/.local/share/llmvis-experiment/runs/pilot-16384-445c2fa33aff"
tok = Tokenizer.from_file(str(PROJECT / "Data/tokenizer/tokenizer.json"))
paths = json.loads((PROJECT / "outputs/subset_100.json").read_text())["paths"]; ok = 0; bad = []; ntok = 0
for i, p in enumerate(paths):
    m = json.loads((RUN / p["metadata_path"]).read_text()); ids = m["generated_token_ids"]; ntok += len(ids)
    same_len = len(ids) == p["response_length"]; txt = tok.decode(ids, skip_special_tokens=False)
    if same_len and txt == m["decoded_response"]: ok += 1
    else: bad.append((i, same_len, len(txt), len(m["decoded_response"])))
print(f"paths whose decoded text equals the stored decoded_response exactly: {ok}/100; tokens checked {ntok:,}; mismatches {bad[:5]}")
print("vocab size", tok.get_vocab_size(True), "| id 151667 ->", repr(tok.id_to_token(151667)), "| id 198 ->", repr(tok.decode([198])), "| id 13 ->", repr(tok.decode([13])))
