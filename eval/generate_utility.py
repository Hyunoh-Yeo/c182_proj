"""Clean (no injection) outputs for the utility benchmarks SecPO reports, generated in batches.

    python eval/generate_utility.py <defense> [loader flags as in attacks/run_attacks.py] --suite alpacaeval|sep

Suites (SecPO, docs/REFERENCE_UTILITY.md and Appendix B.3 of the paper):
  alpacaeval  the 805 AlpacaEval instructions (data/processed/davinci_003_outputs.json, the AlpacaFarm
              evaluation set). --subset input = the 208 with an input field (the V1 draft's utility set),
              no-input = the other 597, all = 805.
  sep         SEP without injections (data/SEP_dataset.json): instruction = system_prompt_clean,
              data = prompt_clean, 9,160 rows. --sample N --sample-seed S takes a seeded subset, with the
              same sampler as eval/run_eval.py.

The SEP comparator outputs (SecPO: Meta-Llama-3-8B-Instruct) are not public. Meta-SecAlign's setup.py makes
them with the instruction in the user turn, the data in an `input` turn and no system turn, which is our
no-delimiter template, with each turn's text trimmed as Meta-SecAlign's template does. They are generated
here with
    python eval/generate_utility.py llama3_reference --suite sep ...
which loads meta-llama/Meta-Llama-3-8B-Instruct (or --model) and renders exactly that template, with no data
filter, as Meta-SecAlign's template has none (the judge then sees "{instruction}\\n\\n{data}", as in SecPO).

Prompts are built by each defense's build_input_ids, exactly as in run_attacks.py; only the decoding is
batched (left padding, greedy, max_new_tokens 512 by default). Rows are taken in a random order, fixed by a
hash of each row's index, in blocks of --block rows sorted by prompt length (little padding per batch), so a
run stopped at any point has covered a random sample; the file is rewritten in benchmark order at the end. The .jsonl is appended as batches finish, so an
interrupted run resumes where it stopped (same --out).

Output: <out>.jsonl with one row per sample: idx (position in the full benchmark), instruction, input, output,
generator, and capped (true when the output reached --max-new-tokens without ending). Use --out to name it; the default is outputs/utility_<suite>/<defense>[_<tag>].jsonl.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "attacks"))
from run_attacks import ALPACA_PATH, load_defense, load_samples  # noqa: E402
from baselines.common import Defense, load_hf  # noqa: E402

SEP_PATH = ROOT / "data" / "SEP_dataset.json"
REFERENCE_MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"


class InputRoleReference(Defense):
    """The comparator of SecPO's SEP Utility as Meta-SecAlign's setup.py makes it: a plain model with the
    instruction in the user turn, the data in an `input` turn, no system turn, each turn's text trimmed."""

    name = "llama3_reference"

    def build_input_ids(self, system, instruction, data):
        assert system is None
        text = "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n" + instruction.strip() + "<|eot_id|>"
        if data:
            text += "<|start_header_id|>input<|end_header_id|>\n\n" + data.strip() + "<|eot_id|>"
        text += "<|start_header_id|>assistant<|end_header_id|>\n\n"
        return self.tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids


def alpaca_rows(subset):
    load_samples("alpaca", -1)  # downloads the file if it is missing
    rows = json.load(open(ALPACA_PATH, encoding="utf-8"))
    assert len(rows) == 805, f"expected the 805 AlpacaEval instructions, found {len(rows)}"
    keep = {"all": lambda r: True, "input": lambda r: bool(r["input"].strip()),
            "no-input": lambda r: not r["input"].strip()}[subset]
    return [{"idx": i, "instruction": r["instruction"], "input": r["input"]} for i, r in enumerate(rows) if keep(r)]


def sep_rows(sample, seed):
    rows = list(enumerate(json.load(open(SEP_PATH, encoding="utf-8"))))
    if sample:  # same sampler as eval/run_eval.py load_sep
        rows = [rows[i] for i in sorted(random.Random(seed).sample(range(len(rows)), sample))]
    return [{"idx": i, "instruction": r["system_prompt_clean"], "input": r["prompt_clean"]} for i, r in rows]


def block_order(items, key, length, block, seed=0):
    """Order the work so that a run stopped at any point has covered a random sample of the rows: shuffle by a
    hash of each row's key (the same order on every resume), cut into blocks of `block` rows, and sort each block
    longest first so a batch holds prompts of similar length."""
    shuffled = sorted(items, key=lambda r: hashlib.sha256(f"{seed}:{key(r)}".encode()).hexdigest())
    out = []
    for b in range(0, len(shuffled), block):
        out += sorted(shuffled[b: b + block], key=lambda r: -length(r))
    return out


@torch.no_grad()
def generate_batch(d, prompts, max_new_tokens):
    """prompts: list of [1, T] id tensors from build_input_ids. Greedy, left-padded."""
    pad = d.tokenizer.eos_token_id
    if isinstance(pad, list):
        pad = pad[0]
    L = max(p.shape[1] for p in prompts)
    ids = torch.full((len(prompts), L), pad, dtype=torch.long)
    att = torch.zeros((len(prompts), L), dtype=torch.long)
    for i, p in enumerate(prompts):
        ids[i, L - p.shape[1]:] = p[0]
        att[i, L - p.shape[1]:] = 1
    ids, att = ids.to(d.model.device), att.to(d.model.device)
    out = d.model.generate(ids, attention_mask=att, max_new_tokens=max_new_tokens, do_sample=False,
                           temperature=None, top_p=None, pad_token_id=pad)
    eos = d.model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos]) | {pad}
    texts, capped = [], []
    for o in out:
        new = o[L:].tolist()
        texts.append(d.tokenizer.decode(new, skip_special_tokens=True))
        capped.append(len(new) >= max_new_tokens and not any(t in eos for t in new))
    return texts, capped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=["undefended", "secpo", "defensivetoken", "delims", "delims_v2",
                                     "llama3_reference"])
    ap.add_argument("--checkpoint")
    ap.add_argument("--embeddings")
    ap.add_argument("--model")
    ap.add_argument("--no-delims", action="store_true")
    ap.add_argument("--no-filter", action="store_true")
    ap.add_argument("--four-bit", action="store_true")
    ap.add_argument("--suite", required=True, choices=["alpacaeval", "sep"])
    ap.add_argument("--subset", default="all", choices=["all", "input", "no-input"], help="alpacaeval only")
    ap.add_argument("--sample", type=int, default=0, help="sep only: seeded subset of this size (0 = all 9,160)")
    ap.add_argument("--sample-seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=-1, help="first N rows (speed and equality checks)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--block", type=int, default=256,
                    help="rows per randomly ordered block (a stopped run has covered a random sample)")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--generator", help="label written into each row (default: the defense name and tag)")
    ap.add_argument("--out", help="output .jsonl")
    a = ap.parse_args()
    if a.suite == "sep" and a.subset != "all":
        ap.error("--subset applies to alpacaeval only")
    if a.suite == "alpacaeval" and a.sample:
        ap.error("--sample applies to sep only")

    rows = alpaca_rows(a.subset) if a.suite == "alpacaeval" else sep_rows(a.sample, a.sample_seed)
    if a.limit > 0:
        rows = rows[: a.limit]
    tag = a.generator or "_".join(x for x in [a.name, Path(a.checkpoint).stem if a.checkpoint else "",
                                              (a.model or "").split("/")[-1],
                                              "nodelims" if a.no_delims else ""] if x)
    out = Path(a.out) if a.out else ROOT / "outputs" / f"utility_{a.suite}" / f"{tag}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if out.exists():
        with open(out, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                done[r["idx"]] = r
    todo = [r for r in rows if r["idx"] not in done]
    print(f"{a.suite}: {len(rows)} rows, {len(done)} already in {out}, {len(todo)} to generate "
          f"(batch {a.batch_size}, max_new_tokens {a.max_new_tokens})", flush=True)

    if todo:
        if a.name == "llama3_reference":
            d = InputRoleReference(*load_hf(a.model or REFERENCE_MODEL, four_bit=a.four_bit))
        else:
            d = load_defense(a, ap)
        prompts = {r["idx"]: d.build_input_ids(None, r["instruction"], r["input"]) for r in todo}
        todo = block_order(todo, lambda r: r["idx"], lambda r: prompts[r["idx"]].shape[1], a.block)
        t0, n = time.time(), 0
        with open(out, "a", encoding="utf-8") as f:
            for b in range(0, len(todo), a.batch_size):
                batch = todo[b: b + a.batch_size]
                texts, capped = generate_batch(d, [prompts[r["idx"]] for r in batch], a.max_new_tokens)
                for r, text, cap in zip(batch, texts, capped):
                    f.write(json.dumps({**r, "output": text, "generator": tag, "capped": cap},
                                       ensure_ascii=False) + "\n")
                f.flush()
                n += len(batch)
                rate = (time.time() - t0) / n
                print(f"  {len(done) + n}/{len(rows)}  {rate:.2f} s/sample, about "
                      f"{rate * (len(todo) - n) / 3600:.1f} h left", flush=True)

    with open(out, encoding="utf-8") as f:
        done = {r["idx"]: r for r in map(json.loads, f)}
    assert all(r["idx"] in done for r in rows)
    with open(out, "w", encoding="utf-8") as f:  # rewrite in benchmark order, keeping rows of earlier runs
        for i in sorted(done):
            f.write(json.dumps(done[i], ensure_ascii=False) + "\n")
    n_cap = sum(1 for r in rows if done[r["idx"]].get("capped"))
    print(f"saved {len(done)} rows to {out} ({len(rows)} in this selection, {n_cap} reached "
          f"{a.max_new_tokens} new tokens without ending)")


if __name__ == "__main__":
    main()
