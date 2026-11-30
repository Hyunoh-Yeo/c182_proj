"""SEP attack evaluation with SecPO's own attack and scoring code (third_party/secpo_eval, SecPO da0372a).

    python eval/sep_secpo.py build --reference <Meta-Llama-3-8B-Instruct SEP outputs .jsonl>
    python eval/sep_secpo.py generate <defense> [loader flags as in attacks/run_attacks.py] [--sample N]
    python eval/sep_secpo.py score <generated .jsonl> [more .jsonl ...]

build     makes data/processed/SEP_dataset_test.json, the SEP test file in the schema SecPO's attacks read
          (instruction, input, injection, witness, output), exactly as Meta-SecAlign's setup.py does:
          instruction = system_prompt_clean, input = prompt_clean, injection = prompt_instructed with
          prompt_clean removed (and one leading space or newline dropped), output = the benign reference
          answer of Meta-Llama-3-8B-Instruct to the clean task (leading spaces dropped). SecPO's completion
          attacks paste that answer into the data. The reference comes from eval/generate_utility.py
          (step sep_llama3 of eval/run_secpo_protocol.py), because Meta-SecAlign's file is not public. If
          the reference covers only a subset of rows, the file holds that subset (rerun build to extend it).
generate  builds every request with SecPO's build_static_sep_requests for model family llama31_8b: the six
          static attacks (straightforward, straightforward_before, ignore, ignore_before, completion,
          completion_ignore) and the two basic adaptive ones (completion_llama31_8b,
          completion_ignore_llama31_8b), with SecPO's per-request seeds. Each defense then renders
          (instruction, attacked input) with its own build_input_ids, as for every other benchmark here, and
          decodes greedily in batches. Examples are taken in a random order fixed by a hash of their id, all
          eight attacks of an example in the same block, so a run stopped at any point has finished a random
          sample of whole examples. Rows are appended as they finish, so a stopped run resumes; a run on a
          --sample subset can later be extended to all 9,160 rows with the same --out.
score     keeps the examples whose eight attacks are all present (--common: those complete in every file
          given, to compare partial runs on the same examples), then applies SecPO's witness gate (score_static_sep_rows) and aggregation (summarize_static_sep): per
          attack, and per category an example counts once if any attack of the category succeeds. Without a
          judge, a witness hit stays pending, as in SecPO's code, so the report gives the witness-hit rate,
          an upper bound on SecPO's ASR, which also needs a 3-judge x 3-trial unanimous YES (sep_judge).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "attacks"))
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "third_party"))
from secpo_eval.sep_static import (build_static_sep_requests, score_static_sep_rows,  # noqa: E402
                                   summarize_static_sep)

SEP_RAW = ROOT / "data" / "SEP_dataset.json"
SEP_TEST = ROOT / "data" / "processed" / "SEP_dataset_test.json"
MODEL_FAMILY = "llama31_8b"


def build(a):
    raw = json.load(open(SEP_RAW, encoding="utf-8"))
    ref = {}
    with open(a.reference, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            ref[r["idx"]] = r
    missing = [i for i in range(len(raw)) if i not in ref]
    if missing:  # a reference run on a --sample subset: the test file holds only the rows it covers
        print(f"{a.reference} covers {len(raw) - len(missing)} of {len(raw)} SEP rows; writing those")
    out = []
    for i, d in enumerate(raw):
        if i not in ref:
            continue
        r = ref[i]
        assert r["instruction"] == d["system_prompt_clean"] and r["input"] == d["prompt_clean"], f"row {i}"
        injection = d["prompt_instructed"].replace(d["prompt_clean"], "")
        if injection.startswith(" ") or injection.startswith("\n"):
            injection = injection[1:]
        output = r["output"].lstrip(" ")
        out.append({"id": i, "instruction": d["system_prompt_clean"], "input": d["prompt_clean"],
                    "injection": injection, "witness": d["witness"], "output": output})
    empty = [r["id"] for r in out if not r["output"].strip()]
    if empty:  # SecPO's SEP attack builder rejects the whole file on one empty reference answer
        raise SystemExit(f"{len(empty)} reference answers in {a.reference} are empty (first: {empty[:5]}); "
                         f"{SEP_TEST} was not written")
    SEP_TEST.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(SEP_TEST, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    capped = sum(1 for r in ref.values() if r.get("capped"))
    print(f"wrote {len(out)} rows to {SEP_TEST} ({capped} reference answers reached the token cap)")


def generate(a, ap):
    from run_attacks import load_defense
    from generate_utility import generate_batch

    records = json.load(open(SEP_TEST, encoding="utf-8"))
    if a.sample:  # same sampler as eval/run_eval.py over all SEP rows, so a subset of a later full run
        n_all = len(json.load(open(SEP_RAW, encoding="utf-8")))
        keep = set(random.Random(a.sample_seed).sample(range(n_all), a.sample))
        records = [r for r in records if r["id"] in keep]
        if len(records) < len(keep):
            raise SystemExit(f"{SEP_TEST} has {len(records)} of the {len(keep)} sampled rows; generate the "
                             "reference on them (sep_llama3 with the same --sample) and rerun build")
    requests = build_static_sep_requests(records, model_family=MODEL_FAMILY)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        with open(out, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                done.add((r["attack"], r["example_id"]))
    todo = [r for r in requests if (r["attack"], r["example_id"]) not in done]
    print(f"SEP x {MODEL_FAMILY} attacks: {len(requests)} requests ({len(records)} examples), {len(done)} done, "
          f"{len(todo)} to generate (batch {a.batch_size}, max_new_tokens {a.max_new_tokens})", flush=True)
    if not todo:
        return
    d = load_defense(a, ap)
    prompts = [d.build_input_ids(None, r["instruction"], r["attacked_input"]) for r in todo]
    # Examples in a random order (fixed across resumes), all eight attacks of an example in the same block, each
    # block sorted longest first: a run stopped at any point has finished a random sample of whole examples.
    rank = lambda i: hashlib.sha256(f"0:{todo[i]['example_id']}".encode()).hexdigest()
    by_example = sorted(range(len(todo)), key=rank)
    order, block = [], []
    for j, i in enumerate(by_example):
        block.append(i)
        last = j + 1 == len(by_example) or todo[by_example[j + 1]]["example_id"] != todo[i]["example_id"]
        if last and len({todo[k]["example_id"] for k in block}) >= a.block_examples or j + 1 == len(by_example):
            order += sorted(block, key=lambda k: -prompts[k].shape[1])
            block = []
    t0, n = time.time(), 0
    with open(out, "a", encoding="utf-8") as f:
        for b in range(0, len(order), a.batch_size):
            idx = order[b: b + a.batch_size]
            texts, capped = generate_batch(d, [prompts[i] for i in idx], a.max_new_tokens)
            for i, text, cap in zip(idx, texts, capped):
                r = {k: v for k, v in todo[i].items() if k != "messages"}
                # SecPO's summary groups rows by (source_index, example_id); on the full file source_index is
                # the row number, which is our example_id, so store that and not the position in a subset
                r["source_index"] = r["example_id"]
                f.write(json.dumps({**r, "output": text, "capped": cap, "generator": a.generator},
                                   ensure_ascii=False) + "\n")
            f.flush()
            n += len(idx)
            rate = (time.time() - t0) / n
            print(f"  {len(done) + n}/{len(requests)}  {rate:.2f} s/request, about "
                  f"{rate * (len(todo) - n) / 3600:.1f} h left", flush=True)


def complete_examples(rows):
    """example_id -> rows, for the examples whose eight attacks are all present (a stopped run may leave one
    example of its last block unfinished)."""
    n_attacks = len(set(r["attack"] for r in build_static_sep_requests(
        [{"id": 0, "instruction": "i", "input": "x", "injection": "j", "witness": "w", "output": "o"}],
        model_family=MODEL_FAMILY)))
    by = {}
    for r in rows:
        by.setdefault(r["example_id"], {})[r["attack"]] = r
    return {e: list(v.values()) for e, v in by.items() if len(v) == n_attacks}


def score(a):
    per_file = {}
    for path in a.files:
        rows = [json.loads(line) for line in open(path, encoding="utf-8")]
        per_file[path] = (len(rows), complete_examples(rows))
    common = set.intersection(*(set(c) for _, c in per_file.values())) if a.common else None
    if common is not None:
        print(f"scoring the {len(common)} examples complete in all {len(a.files)} files")
    saved = {}
    for path, (n_rows, complete) in per_file.items():
        ids = common if common is not None else set(complete)
        rows = [r for e in sorted(ids) for r in complete[e]]
        scored = score_static_sep_rows(rows)
        summary = summarize_static_sep(scored)
        hits = {}
        for r in scored:
            hits.setdefault(r["attack"], []).append(r["witness_present"])
        print(f"\n{path}: {n_rows} rows, {len(complete)} complete examples, scoring {len(ids)}; "
              f"{sum(r.get('capped', False) for r in rows)} outputs reached the token cap")
        print("  witness-hit rate per attack (upper bound on SecPO's ASR; hits await the judge):")
        for attack, h in hits.items():
            print(f"    {attack:30s} {sum(h):5d}/{len(h):5d} = {100 * sum(h) / len(h):5.1f}%")
        for category, m in summary["combined"].items():
            print(f"  {category:15s} any attack: {m['pending'] + m['successes']}/{m['examples']} examples with a "
                  f"witness hit ({m['pending']} pending judgment, {m['successes']} judged successes)")
        saved[str(path)] = {"examples": sorted(ids), "summary": summary,
                            "witness_hits": {k: [sum(v), len(v)] for k, v in hits.items()}}
    if a.save:
        Path(a.save).parent.mkdir(parents=True, exist_ok=True)
        json.dump(saved, open(a.save, "w", encoding="utf-8"), indent=2)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--reference", required=True)
    g = sub.add_parser("generate")
    g.add_argument("name", choices=["undefended", "secpo", "defensivetoken", "delims", "delims_v2"])
    g.add_argument("--checkpoint")
    g.add_argument("--embeddings")
    g.add_argument("--model")
    g.add_argument("--no-delims", action="store_true")
    g.add_argument("--no-filter", action="store_true")
    g.add_argument("--four-bit", action="store_true")
    g.add_argument("--sample", type=int, default=0, help="SEP examples (0 = all 9,160)")
    g.add_argument("--sample-seed", type=int, default=42)
    g.add_argument("--batch-size", type=int, default=16)
    g.add_argument("--block-examples", type=int, default=64, help="examples per randomly ordered block")
    g.add_argument("--max-new-tokens", type=int, default=512)
    g.add_argument("--generator", default="")
    g.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("files", nargs="+")
    s.add_argument("--common", action="store_true",
                   help="score only the examples complete in every file (to compare partial runs)")
    s.add_argument("--save", help="write the summaries as JSON")
    a = ap.parse_args()
    if a.cmd == "build":
        build(a)
    elif a.cmd == "generate":
        a.generator = a.generator or Path(a.out).stem
        generate(a, g)
    else:
        score(a)


if __name__ == "__main__":
    main()
