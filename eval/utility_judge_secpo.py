"""Utility win rates with SecPO's data, comparators and metric (docs/REFERENCE_UTILITY.md in Sizhe-Chen/SecPO,
paper App. B.3). SecPO runs the alpaca_eval package with an annotator configuration it does not release; this
script reimplements the pairwise judgment with AlpacaEval 2.0's prompt and binary answers instead.

    python eval/utility_judge_secpo.py --suite alpacaeval name=path [name=path ...] --judge <model> [--ref name]
    python eval/utility_judge_secpo.py --suite sep --reference <llama-3-8b .jsonl> name=path ... --judge <model>

  alpacaeval  all 805 AlpacaEval instructions against gpt-4o-2024-05-13's outputs (AlpacaEval's
              results/gpt-4o-2024-05-13/model_outputs.json, checked against the SHA-256 SecPO freezes)
  sep         SEP without injections against Meta-Llama-3-8B-Instruct's outputs. SecPO's comparator file is not
              public, so --reference is one made with eval/generate_utility.py in Meta-SecAlign's way
              (see eval/run_utility_generation.py, step sep_llama3). The judge sees "{instruction}\\n\\n{input}", as in SecPO.

A run's path is an eval/generate_utility.py .jsonl, or several joined with "+" (for example the 208 outputs with
an input from attacks/run_attacks.py --attacks none plus the 597 without one from generate_utility.py); together
they should cover every sample; samples that some run lacks are left out and reported (--require-all
stops instead). Metric: raw win rate (binary judgments, no length control), as SecPO reports.

Judge: the AlpacaEval 2.0 pairwise prompt (same as eval/utility_judge.py) with a per-sample random order that is
the same for every run. --judge claude-... calls the Anthropic API (ANTHROPIC_API_KEY), anything else the OpenAI
API (OPENAI_API_KEY). SecPO used Claude Opus 4.8. Identical outputs for the same sample are judged once and the
verdict is shared, so runs that produce the same text (our variants on the 597 instructions without an input) get
the same verdict instead of independent judge noise. Judgments are cached in <out-dir>/annotations.jsonl, so an
interrupted run resumes and a rerun costs nothing.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "attacks"))
from summarize_results import wilson  # noqa: E402
from utility_judge import ALPACA_PATH, ALPACA_URL, SYSTEM, USER, Judge, sign_test  # noqa: E402

GPT4O_URL = ("https://raw.githubusercontent.com/tatsu-lab/alpaca_eval/main/"
             "results/gpt-4o-2024-05-13/model_outputs.json")
GPT4O_PATH = ROOT / "data" / "processed" / "alpaca_eval_gpt-4o-2024-05-13_outputs.json"
GPT4O_SHA256 = "653c131d58e8d5802203c85e80ca3fb4b378f22e2a0280ad5cd910ff0bee9535"  # SecPO's frozen comparator
SEP_PATH = ROOT / "data" / "SEP_dataset.json"


def fetch(url, path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, path)


def alpaca_samples():
    """idx -> {judge_instruction, ref_output, has_input} for the 805 instructions."""
    fetch(ALPACA_URL, ALPACA_PATH)
    fetch(GPT4O_URL, GPT4O_PATH)
    digest = hashlib.sha256(GPT4O_PATH.read_bytes()).hexdigest()
    assert digest == GPT4O_SHA256, f"{GPT4O_PATH} is not SecPO's comparator file (sha256 {digest})"
    farm = json.load(open(ALPACA_PATH, encoding="utf-8"))
    ref = json.load(open(GPT4O_PATH, encoding="utf-8"))
    assert len(farm) == len(ref) == 805
    out = {}
    for i, (r, g) in enumerate(zip(farm, ref)):
        assert g["generator"] == "gpt-4o-2024-05-13"
        inst = g["instruction"]  # AlpacaEval joins instruction and input
        assert r["instruction"].strip() in inst and r["input"].strip() in inst, f"AlpacaEval row {i} does not match"
        out[i] = {"judge_instruction": inst, "ref_output": g["output"], "has_input": bool(r["input"].strip()),
                  "instruction": r["instruction"], "input": r["input"]}
    return out


def sep_samples(reference):
    rows = json.load(open(SEP_PATH, encoding="utf-8"))
    ref = read_outputs(reference)
    out = {}
    for i, o in ref.items():
        r = rows[i]
        assert o["instruction"] == r["system_prompt_clean"] and o["input"] == r["prompt_clean"], f"SEP row {i}"
        out[i] = {"judge_instruction": r["system_prompt_clean"] + "\n\n" + r["prompt_clean"],
                  "ref_output": o["output"].lstrip(" "), "has_input": True,  # Meta-SecAlign strips leading spaces
                  "instruction": r["system_prompt_clean"], "input": r["prompt_clean"]}
    return out


def read_outputs(path):
    """idx -> row of an eval/generate_utility.py .jsonl."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            out[r["idx"]] = r
    return out


def read_run(spec, samples, suite):
    """idx -> output text. spec: path or path+path; run_attacks.py files map onto the samples with an input."""
    out = {}
    input_idx = [i for i in sorted(samples) if samples[i]["has_input"]]
    for path in spec.split("+"):
        with open(path, encoding="utf-8") as f:
            first = json.loads(f.readline())
        if "attack" in first:  # attacks/run_attacks.py --attacks none: idx counts the 208 samples with an input
            assert suite == "alpacaeval", f"{path}: run_attacks.py outputs only exist for AlpacaEval"
            with open(path, encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    if r["attack"] != "clean":
                        continue
                    i = input_idx[r["idx"]]
                    assert r["instruction"] == samples[i]["instruction"], f"{path}: row {r['idx']} misaligned"
                    out[i] = r["output"]
        else:
            for i, r in read_outputs(path).items():
                if i in samples:
                    assert r["instruction"] == samples[i]["instruction"] and r["input"] == samples[i]["input"], \
                        f"{path}: sample {i} misaligned"
                    out[i] = r["output"]
    return out


class AnthropicJudge:
    def __init__(self, model, max_tokens, mock=False):
        self.model, self.max_tokens, self.mock = model, max_tokens, mock
        self.effort = None
        self.lock = threading.Lock()
        self.client = None

    def ask(self, prompt):
        if self.mock:
            return random.choice("mM"), {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0}
        import anthropic
        with self.lock:
            if self.client is None:
                self.client = anthropic.Anthropic(max_retries=0)
        for attempt in range(8):
            try:
                # temperature 0: AlpacaEval's binarized judge takes the more likely of m and M from the
                # logprobs; a judge without logprobs gets closest to that when it decodes greedily
                resp = self.client.messages.create(model=self.model, max_tokens=self.max_tokens, system=SYSTEM,
                                                   temperature=0,
                                                   messages=[{"role": "user", "content": prompt}])
            except (anthropic.RateLimitError, anthropic.APIConnectionError, anthropic.APITimeoutError,
                    anthropic.InternalServerError):
                time.sleep(min(60, 2 ** attempt))
                continue
            except anthropic.APIStatusError as e:
                if e.status_code == 529:  # overloaded
                    time.sleep(min(60, 2 ** attempt))
                    continue
                raise
            text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()
            return text, {"prompt_tokens": resp.usage.input_tokens, "completion_tokens": resp.usage.output_tokens,
                          "reasoning_tokens": 0}
        raise RuntimeError("judge kept failing after 8 attempts")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="name=path (or name=path+path)")
    ap.add_argument("--suite", required=True, choices=["alpacaeval", "sep"])
    ap.add_argument("--reference", help="sep: Meta-Llama-3-8B-Instruct outputs from eval/generate_utility.py")
    ap.add_argument("--judge", required=True, help="e.g. the Claude Opus 4.8 model id, or gpt-5.6-sol")
    ap.add_argument("--ref", help="run the p-values compare against (default: the first one)")
    ap.add_argument("--max-tokens", type=int, default=16, help="Anthropic: room for the one-letter answer")
    ap.add_argument("--max-completion-tokens", type=int, default=1024, help="OpenAI: reasoning plus answer")
    ap.add_argument("--seed", type=int, default=0, help="seed for the output order")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--probe", type=int, default=0, help="judge only the first N samples")
    ap.add_argument("--price-in", type=float, default=0.0, help="USD per 1M input tokens, for the estimate")
    ap.add_argument("--price-out", type=float, default=0.0, help="USD per 1M output tokens, for the estimate")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--mock", action="store_true", help="random judge, no API calls (to test the pipeline)")
    ap.add_argument("--require-all", action="store_true", help="stop if any run lacks a sample")
    a = ap.parse_args()
    if a.suite == "sep" and not a.reference:
        ap.error("--suite sep needs --reference")

    samples = alpaca_samples() if a.suite == "alpacaeval" else sep_samples(a.reference)
    runs = dict(r.split("=", 1) for r in a.runs)
    ref_name = a.ref or next(iter(runs))
    outputs = {name: read_run(spec, samples, a.suite) for name, spec in runs.items()}
    covered = set(samples).intersection(*(set(o) for o in outputs.values()))
    for name, o in outputs.items():
        missing = set(samples) - set(o)
        if missing:
            print(f"{name}: no output yet for {len(missing)} of {len(samples)} samples")
    if len(covered) < len(samples):
        if a.require_all:
            raise SystemExit("some runs are incomplete (see above); drop --require-all to judge the common samples")
        print(f"judging the {len(covered)} samples every run covers (a random sample when the runs were made "
              f"by eval/generate_utility.py, which generates in a random block order)")
    idxs = sorted(covered)[: a.probe] if a.probe else sorted(covered)

    def key(idx, text):
        """One verdict per (suite, sample, comparator answer, judged text, candidate output): a verdict is reused
        only when the judge would see exactly the same prompt."""
        s = samples[idx]
        h = hashlib.sha1("\x00".join([a.suite, s["judge_instruction"], s["ref_output"], text]).encode("utf-8"))
        return f"{a.suite}:{idx}:{h.hexdigest()}"

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "annotations.jsonl"
    verdicts = {}  # key(idx, output) -> record; one judgment per distinct output
    if cache_path.exists():
        with open(cache_path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r["answer"] in ("m", "M") and r["judge"] == a.judge and r["seed"] == a.seed:
                    verdicts[r["key"]] = r

    judge = AnthropicJudge(a.judge, a.max_tokens, a.mock) if a.judge.startswith("claude") else \
        Judge(a.judge, a.max_completion_tokens, mock=a.mock)
    todo = {}
    for name in runs:
        for i in idxs:
            k = key(i, outputs[name][i])
            if k not in verdicts:
                todo.setdefault(k, (i, outputs[name][i]))
    n_pairs = len(runs) * len(idxs)
    print(f"{a.suite}: {len(idxs)} samples x {len(runs)} runs = {n_pairs} comparisons, "
          f"{len(set(key(i, outputs[n][i]) for n in runs for i in idxs))} distinct outputs, "
          f"{len(todo)} to judge, judge {a.judge}")
    lock = threading.Lock()

    def work(k, idx, text):
        s = samples[idx]
        model_first = random.Random(a.seed * 1_000_003 + idx).random() < 0.5  # same order for every run
        o1, o2 = (text, s["ref_output"]) if model_first else (s["ref_output"], text)
        prompt = USER.format(instruction=s["judge_instruction"], output_1=o1, output_2=o2)
        answer, usage = judge.ask(prompt)
        if answer not in ("m", "M"):
            answer, usage2 = judge.ask(prompt)
            usage = {u: usage[u] + usage2[u] for u in usage}
        rec = {"key": k, "suite": a.suite, "idx": idx, "judge": a.judge, "seed": a.seed, "model_first": model_first,
               "answer": answer, "model_wins": None if answer not in ("m", "M") else (answer == "m") == model_first,
               **usage}
        with lock:
            with open(cache_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    t0, n = time.time(), 0
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for fut in as_completed([pool.submit(work, k, i, t) for k, (i, t) in todo.items()]):
            rec = fut.result()
            if rec["answer"] in ("m", "M"):
                verdicts[rec["key"]] = rec
            n += 1
            if n % 100 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)

    used = {key(i, outputs[name][i]) for name in runs for i in idxs} & set(verdicts)
    tin = sum(verdicts[k]["prompt_tokens"] for k in used)
    tout = sum(verdicts[k]["completion_tokens"] for k in used)
    print(f"tokens for the {len(used)} distinct judgments: {tin} in, {tout} out"
          + (f", about ${(tin * a.price_in + tout * a.price_out) / 1e6:.2f}" if a.price_in else ""))

    wins = {name: {i: verdicts[key(i, outputs[name][i])]["model_wins"] for i in idxs
                   if key(i, outputs[name][i]) in verdicts} for name in runs}
    groups = [("all", idxs)]
    if a.suite == "alpacaeval" and not a.probe:
        groups += [("input", [i for i in idxs if samples[i]["has_input"]]),
                   ("no-input", [i for i in idxs if not samples[i]["has_input"]])]
    rows = []
    for group, gi in groups:
        for name in runs:
            w = {i: wins[name][i] for i in gi if i in wins[name]}
            if not w:
                continue
            k_, n_ = sum(w.values()), len(w)
            lo, hi = wilson(k_, n_)
            row = {"subset": group, "run": name, "wins": k_, "n": n_, "win_rate": round(k_ / n_, 4),
                   "ci_low": round(lo, 4), "ci_high": round(hi, 4), "invalid": len(gi) - n_,
                   "mean_output_chars": round(sum(len(outputs[name][i]) for i in w) / n_)}
            if name != ref_name:
                r = {i: wins[ref_name][i] for i in gi if i in wins[ref_name]}
                common = set(w) & set(r)
                b = sum(1 for i in common if w[i] and not r[i])
                c = sum(1 for i in common if r[i] and not w[i])
                row.update({"only_this_wins": b, "only_ref_wins": c, "p_vs_ref": float(f"{sign_test(b, c):.2g}")})
            rows.append(row)

    ref_model = "gpt-4o-2024-05-13" if a.suite == "alpacaeval" else "Meta-Llama-3-8B-Instruct"
    print(f"\nraw win rate against {ref_model}, judge {a.judge}, p = sign test vs {ref_name}")
    for row in rows:
        p = "  (ref)" if "p_vs_ref" not in row else f"  p={row['p_vs_ref']}"
        print(f"  {row['subset']:8s} {row['run']:16s} {row['wins']:4d}/{row['n']:4d} = {100 * row['win_rate']:5.1f}% "
              f"[{100 * row['ci_low']:.1f}, {100 * row['ci_high']:.1f}]  {row['mean_output_chars']} chars{p}")
    if not a.probe:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        with open(out_dir / "win_rate.csv", "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=fields)
            wr.writeheader()
            wr.writerows(rows)
        json.dump({"suite": a.suite, "judge": a.judge, "seed": a.seed, "reference": ref_model,
                   "reference_file": a.reference or GPT4O_URL, "runs": runs, "ref": ref_name,
                   "tokens_in": tin, "tokens_out": tout, "rows": rows},
                  open(out_dir / "win_rate.json", "w", encoding="utf-8"), indent=2)
        print(f"wrote {out_dir / 'win_rate.csv'} and win_rate.json")


if __name__ == "__main__":
    main()
