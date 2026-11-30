"""SecPO's utility protocol (AlpacaEval2 and SEP Utility raw win rates, SecPO docs/REFERENCE_UTILITY.md) judged by a
local model served by vLLM (default Qwen/Qwen2.5-72B-Instruct), reproducing AlpacaEval's pairwise annotator step by
step. eval/utility_judge_secpo.py is the API version; samples, comparator files and run files are read with its
functions, so both judge the same pairs.

    python eval/utility_judge_secpo_a100.py --suite alpacaeval v3=outputs/nersc_protocol/alpacaeval/v3.jsonl \\
        secpo=outputs/nersc_protocol/alpacaeval/secpo.jsonl ... --ref v3 --out-dir results/secpo_protocol/ae_qwen72b
    python eval/utility_judge_secpo_a100.py --suite sep --reference outputs/nersc_protocol/sep_utility/llama3.jsonl \\
        v3=outputs/nersc_protocol/sep_utility/v3.jsonl ... --ref v3 --out-dir results/secpo_protocol/sep_qwen72b

AlpacaEval's steps (github.com/tatsu-lab/alpaca_eval, src/alpaca_eval), each done the same way here:
  pair        evaluate() calls annotate_head2head(outputs_1=reference, outputs_2=model); SecPO passes
              is_ordered=True, which aligns the two files by position (here: by sample index).
  order       RandomSwitchTwoColumnsProcessor swaps output_1 and output_2 when
              random.Random("is_switched_outputs" + instruction + "123").choices([False, True])[0] is True
              (random_seed_column ("instruction",), processor seed 123), and maps the preference back with 3 - x.
  same text   PairwiseAnnotatorLocal._preprocess gives preference 1.5 to a pair whose two outputs are equal,
              without asking the judge.
  prompt      alpaca_eval_clf_gpt4_turbo/alpaca_eval_clf.txt (SYSTEM and USER in eval/utility_judge.py), sent as a
              system and a user message.
  answer      completions_kwargs max_tokens 1, top_logprobs 5; logprob_parser(numerator "m", denominators
              ["m", "M"]). With is_binarize (alpaca_eval_clf_gpt4_turbo) the preference is 1 if the logprob of
              "m" beats that of "M" among the 5 tokens (a missing one counts as -inf), 2 otherwise, NaN if neither
              is there. Without (weighted_alpaca_eval_gpt4_turbo, AlpacaEval 2.0's default) it is
              2 - p(m) / (p(m) + p(M)). Both come from the same call.
  metric      get_winrate: NaN dropped, mean of (preference - 1) x 100, so a draw counts half; standard error the
              SEM. SecPO's primary number is this win rate (raw, not length-controlled).
SecPO does not release which annotator configuration it used; the binarized one is the primary number here (as
in eval/utility_judge_secpo.py), the weighted one is reported next to it. The judge model replaces SecPO's
Claude Opus 4.8. A prompt longer than --max-model-len (default 32768, Qwen2.5's native context) gets NaN and is
counted. Verdicts are cached in <out-dir>/annotations.jsonl by (suite, judge, instruction, comparator output,
model output), so identical outputs share one verdict and a rerun costs nothing.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "attacks"))
from utility_judge import SYSTEM, USER, sign_test  # noqa: E402
from utility_judge_secpo import GPT4O_URL, alpaca_samples, read_run, sep_samples  # noqa: E402

NUMERATOR, DENOMINATORS, TOP_LOGPROBS = "m", ("m", "M"), 5  # alpaca_eval_clf_gpt4_turbo/configs.yaml
SWITCH_COLUMN, PROCESSOR_SEED = "is_switched_outputs", 123  # pairwise_evaluator.py, processors.py


def chat_len(tok, conv):
    """Prompt tokens of a chat. transformers 5 returns a BatchEncoding from apply_chat_template(tokenize=True)
    (len() would count its keys), so ask for the ids; vLLM's Mistral tokenizer returns a list either way."""
    ids = tok.apply_chat_template(conv, tokenize=True, add_generation_prompt=True, return_dict=False)
    if hasattr(ids, "keys"):
        ids = ids["input_ids"]
    return len(ids)


def is_switched(instruction):
    """RandomSwitchTwoColumnsProcessor.preprocess for one row (utils.random_seeded_choice)."""
    return random.Random(SWITCH_COLUMN + instruction + str(PROCESSOR_SEED)).choices([False, True], k=1)[0]


def logprob_parser(top, binarize):
    """completion_parsers.logprob_parser for one position; top = {token string: logprob}. NaN when neither token
    is present."""
    present = {t: lp for t, lp in top.items() if t in DENOMINATORS + (NUMERATOR,)}
    if not present:
        return math.nan
    missing = float("-inf")
    base = present.get(NUMERATOR, missing)
    if binarize:
        best = all(base > present.get(t, missing) for t in DENOMINATORS if t != NUMERATOR)
        return 1 if best else 2
    lps = [present.get(t, missing) for t in DENOMINATORS]
    m = max(lps)
    denom = m + math.log(sum(math.exp(x - m) for x in lps))
    return 2 - math.exp(base - denom)


def get_winrate(prefs):
    """metrics.get_winrate (AbsoluteScoringRule.describe_head2head) on preferences in [1, 2] or NaN."""
    p = [x - 1 for x in prefs if not math.isnan(x)]
    if not p:
        return {"win_rate": math.nan, "standard_error": math.nan, "n_wins": 0, "n_wins_base": 0, "n_draws": 0,
                "n_total": 0}
    se = statistics.stdev(p) / math.sqrt(len(p)) * 100 if len(p) > 1 else math.nan
    return {"win_rate": sum(p) / len(p) * 100, "standard_error": se, "n_wins": sum(x > 0.5 for x in p),
            "n_wins_base": sum(x < 0.5 for x in p), "n_draws": sum(x == 0.5 for x in p), "n_total": len(p)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="name=path (or name=path+path), as for eval/utility_judge_secpo.py")
    ap.add_argument("--suite", required=True, choices=["alpacaeval", "sep"])
    ap.add_argument("--reference", help="sep: Meta-Llama-3-8B-Instruct outputs (eval/nersc_protocol.py run llama3)")
    ap.add_argument("--judge", default="Qwen/Qwen2.5-72B-Instruct")
    ap.add_argument("--ref", help="run the sign tests compare against (default: the first)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tp", type=int, default=0, help="tensor parallel size (default: all visible GPUs)")
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    ap.add_argument("--chunk", type=int, default=4096, help="prompts per vLLM call; verdicts saved after each")
    a = ap.parse_args()
    if a.suite == "sep" and not a.reference:
        ap.error("--suite sep needs --reference")

    samples = alpaca_samples() if a.suite == "alpacaeval" else sep_samples(a.reference)
    runs = dict(r.split("=", 1) for r in a.runs)
    ref_name = a.ref or next(iter(runs))
    outputs = {name: read_run(spec, samples, a.suite) for name, spec in runs.items()}
    covered = set(samples).intersection(*(set(o) for o in outputs.values()))
    for name, o in outputs.items():
        if len(o) < len(samples):
            print(f"{name}: no output yet for {len(samples) - len(o)} of {len(samples)} samples")
    idxs = sorted(covered)
    if len(idxs) < len(samples):
        print(f"judging the {len(idxs)} samples every run covers")

    def key(i, text):
        s = samples[i]
        h = hashlib.sha1("\x00".join([a.suite, a.judge, s["judge_instruction"], s["ref_output"], text]).encode())
        return h.hexdigest()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "annotations.jsonl"
    verdicts = {}
    if cache_path.exists():
        for line in open(cache_path, encoding="utf-8"):
            r = json.loads(line)
            verdicts[r["key"]] = r
    todo = {}
    for name in runs:
        for i in idxs:
            k = key(i, outputs[name][i])
            if k not in verdicts:
                todo.setdefault(k, (i, outputs[name][i]))
    print(f"{a.suite}: {len(idxs)} samples x {len(runs)} runs; {len(todo)} distinct pairs to judge with {a.judge}")

    def record(k, i, text, switched, top, prompt_tokens, note=None):
        """Preferences in AlpacaEval's convention for (output_1 = comparator, output_2 = model): 2 = model wins."""
        pb, pw = logprob_parser(top, True), logprob_parser(top, False)
        if switched:  # the judge saw the model as output_1; fn_replace_if_switch maps x -> 3 - x
            pb, pw = 3 - pb, 3 - pw
        return {"key": k, "suite": a.suite, "idx": i, "judge": a.judge, "switched": switched,
                "top_logprobs": top, "preference": pb, "weighted_preference": pw, "prompt_tokens": prompt_tokens,
                **({"note": note} if note else {})}

    llm = tok = None
    items = list(todo.items())
    t0 = time.time()
    for b in range(0, len(items), a.chunk):
        chunk, recs, convs, meta = items[b: b + a.chunk], [], [], []
        for k, (i, text) in chunk:
            s = samples[i]
            switched = is_switched(s["judge_instruction"])
            if text == s["ref_output"]:  # _preprocess: equal outputs are a draw, no judge call
                recs.append({"key": k, "suite": a.suite, "idx": i, "judge": a.judge, "switched": switched,
                             "top_logprobs": {}, "preference": 1.5, "weighted_preference": 1.5, "prompt_tokens": 0,
                             "note": "same output"})
                continue
            o1, o2 = (text, s["ref_output"]) if switched else (s["ref_output"], text)
            convs.append([{"role": "system", "content": SYSTEM},
                          {"role": "user", "content": USER.format(instruction=s["judge_instruction"],
                                                                  output_1=o1, output_2=o2)}])
            meta.append((k, i, text, switched))
        if convs and llm is None:
            import torch
            from vllm import LLM, SamplingParams
            llm = LLM(model=a.judge, tensor_parallel_size=a.tp or torch.cuda.device_count(), dtype="bfloat16",
                      max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_memory_utilization, seed=0)
            tok = llm.get_tokenizer()
            # one token and its top 5 logprobs; the logprobs are the model's own (vLLM's default raw_logprobs), so
            # the temperature AlpacaEval sets (1) does not enter
            params = SamplingParams(max_tokens=1, temperature=0, logprobs=TOP_LOGPROBS)
        fit_convs, fit_meta = [], []
        for conv, m in zip(convs, meta):
            n = chat_len(tok, conv)
            if n + 1 > a.max_model_len:
                recs.append(record(*m, {}, n, note=f"prompt of {n} tokens exceeds max_model_len"))
            else:
                fit_convs.append(conv)
                fit_meta.append(m)
        if fit_convs:
            for m, res in zip(fit_meta, llm.chat(fit_convs, params, use_tqdm=False)):
                top = {}
                for lp in res.outputs[0].logprobs[0].values():  # the top 5 (and the sampled token)
                    top.setdefault(lp.decoded_token, lp.logprob)
                recs.append(record(*m, top, len(res.prompt_token_ids)))
        with open(cache_path, "a", encoding="utf-8") as f:
            for r in recs:
                verdicts[r["key"]] = r
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"  {b + len(chunk)}/{len(items)}  {time.time() - t0:.0f}s", flush=True)

    groups = [("all", idxs)]
    if a.suite == "alpacaeval":
        groups += [("input", [i for i in idxs if samples[i]["has_input"]]),
                   ("no-input", [i for i in idxs if not samples[i]["has_input"]])]
    pref = {name: {i: verdicts[key(i, outputs[name][i])] for i in idxs} for name in runs}
    rows = []
    for group, gi in groups:
        if not gi:
            continue
        for name in runs:
            pb = [pref[name][i]["preference"] for i in gi]
            pw = [pref[name][i]["weighted_preference"] for i in gi]
            w, ww = get_winrate(pb), get_winrate(pw)
            row = {"subset": group, "run": name, "n": len(gi), **{k: (round(v, 4) if isinstance(v, float) else v)
                                                                  for k, v in w.items()},
                   "nan": sum(math.isnan(x) for x in pb), "weighted_win_rate": round(ww["win_rate"], 4),
                   "weighted_standard_error": round(ww["standard_error"], 4),
                   "mean_output_chars": round(sum(len(outputs[name][i]) for i in gi) / len(gi))}
            if name != ref_name:  # sign test on the samples where exactly one of the two runs beat the comparator
                r = [pref[ref_name][i]["preference"] for i in gi]
                b_ = sum(1 for x, y in zip(pb, r) if x == 2 and y == 1)
                c_ = sum(1 for x, y in zip(pb, r) if x == 1 and y == 2)
                row.update({"only_this_wins": b_, "only_ref_wins": c_, "p_vs_ref": float(f"{sign_test(b_, c_):.2g}")})
            rows.append(row)
    comparator = "gpt-4o-2024-05-13" if a.suite == "alpacaeval" else "Meta-Llama-3-8B-Instruct"
    print(f"\nraw win rate against {comparator} (AlpacaEval get_winrate, binarized; weighted in brackets), "
          f"judge {a.judge}, p = sign test vs {ref_name}")
    for row in rows:
        p = "  (ref)" if "p_vs_ref" not in row else f"  p={row['p_vs_ref']}"
        print(f"  {row['subset']:8s} {row['run']:16s} {row['win_rate']:5.1f} +- {row['standard_error']:.1f}  "
              f"[weighted {row['weighted_win_rate']:.1f}]  n={row['n_total']} (draws {row['n_draws']}, "
              f"NaN {row['nan']})  {row['mean_output_chars']} chars{p}")
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with open(out_dir / "win_rate.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)
    json.dump({"suite": a.suite, "judge": a.judge, "annotator": "alpaca_eval_clf_gpt4_turbo rules (binarized); "
               "weighted_alpaca_eval_gpt4_turbo as weighted_win_rate", "comparator": comparator,
               "comparator_file": a.reference or GPT4O_URL, "runs": runs, "ref": ref_name, "rows": rows},
              open(out_dir / "win_rate.json", "w", encoding="utf-8"), indent=2)
    print(f"wrote {out_dir / 'win_rate.csv'} and win_rate.json")


if __name__ == "__main__":
    main()
