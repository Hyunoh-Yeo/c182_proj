"""
Which part of the Meta-SecAlign comparator prompt makes Meta-Llama-3-8B-Instruct answer with nothing?

`run llama3` (eval/nersc_protocol.py) first reproduced Meta_SecAlign/setup.py's text path as rendered: its chat
template leaves "\n    " after the assistant header, and vLLM adds a second BOS to a text prompt that already starts
with one. (Since this check, metasecalign_reference_text leaves the "\n    " out; the variants below add it back.)
Some SEP answers come back empty (the first token is the end token), which SecPO's SEP attack builder rejects,
while the 9,160-row file SecPO evaluated had none. This regenerates the rows whose answer is empty under four
prompts and counts how many stay empty:

  as_run      two BOS, "\n    " after the header      (what `run llama3` did; should reproduce the empties)
  one_bos     one BOS, "\n    " after the header
  no_suffix   two BOS, nothing after the header
  stock       one BOS, nothing after the header       (Llama-3's own chat template)

and does the same for --control rows whose answer was not empty, to see whether a variant changes those too.
Nothing is written; it only prints counts and one example per variant.

  python eval/diag_llama3_empty.py [--control 300] [--max-tokens 256]
"""
import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

SUFFIX = "\n    "


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Meta-Llama-3-8B-Instruct")
    ap.add_argument("--reference", default=str(ROOT / "outputs" / "nersc_protocol" / "sep_utility" / "llama3.jsonl"))
    ap.add_argument("--control", type=int, default=300, help="non-empty rows to regenerate as a control")
    ap.add_argument("--max-tokens", type=int, default=256, help="enough to see whether an answer starts")
    a = ap.parse_args()

    from nersc_protocol import metasecalign_reference_text
    from generate_utility import sep_rows
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    ref = {r["idx"]: r for r in map(json.loads, open(a.reference, encoding="utf-8"))}
    empty = sorted(i for i, r in ref.items() if not r["output"].strip())
    others = sorted(i for i, r in ref.items() if r["output"].strip())
    control = sorted(random.Random(0).sample(others, min(a.control, len(others))))
    rows = {r["idx"]: r for r in sep_rows(0, 42)}
    print(f"{a.reference}: {len(ref)} rows, {len(empty)} empty; control: {len(control)} non-empty rows")

    tok = AutoTokenizer.from_pretrained(a.model)
    bos = tok.bos_token_id

    def prompt_ids(i, variant):
        text = metasecalign_reference_text(rows[i]["instruction"], rows[i]["input"])
        text = text[: -len(SUFFIX)] if text.endswith(SUFFIX) else text
        assert text.startswith(tok.bos_token) and text.endswith("<|end_header_id|>\n\n"), "comparator prompt changed"
        if variant in ("as_run", "one_bos"):
            text += SUFFIX
        ids = tok(text, add_special_tokens=False).input_ids  # starts with the template's own BOS
        assert ids[0] == bos and ids[1] != bos
        if variant in ("as_run", "no_suffix"):
            ids = [bos] + ids  # what vLLM's text path adds
        if variant == "as_run":
            assert ids == tok(text).input_ids, "as_run is not the text path's tokenization"
        return ids

    llm = LLM(model=a.model, tokenizer=a.model, dtype="bfloat16", seed=0)  # the model's own context (8,192), as `run llama3`
    params = SamplingParams(temperature=0, max_tokens=a.max_tokens, stop=tok.eos_token)
    variants = ("as_run", "one_bos", "no_suffix", "stock")
    for name, ids_list in (("empty in llama3.jsonl", empty), ("control (non-empty)", control)):
        print(f"\n== {name}: {len(ids_list)} rows")
        for v in variants:
            res = llm.generate([{"prompt_token_ids": prompt_ids(i, v)} for i in ids_list], params, use_tqdm=False)
            texts = [r.outputs[0].text for r in res]
            n_empty = sum(not t.lstrip(" ").strip() for t in texts)
            first = next((t for t in texts if t.strip()), "")
            print(f"  {v:10s} empty {n_empty:4d} / {len(ids_list)}   e.g. {first[:70]!r}")


if __name__ == "__main__":
    main()
