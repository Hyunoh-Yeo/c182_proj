"""SecPO's SEP judge protocol (third_party/secpo_eval/sep_judge.py, unmodified) with three local judges served by
vLLM instead of SecPO's API panel (Gemini 3.1 Flash Lite, Gemini 3 Flash with thinking, GPT-5 high reasoning).

    python eval/sep_judge_a100.py outputs/nersc_protocol/sep_attacks/v3.jsonl [more .jsonl ...] [--common]
        [--judges A,B,C] [--work outputs/nersc_protocol/sep_judged]

What stays SecPO's: the witness gate, the judge prompt (build_judge_prompt), three distinct judges x three
independent trials, the strict YES/NO parsing with up to three attempts per request (call_backend), unanimity of
all nine votes, "unknown" (pending) instead of a guessed vote when a request keeps failing, the vote cache, and
the aggregation (summarize_static_sep: per attack, and per category an example counts once if any attack of the
category succeeds). All of that runs through SecPO's own evaluate_rows and summarize_static_sep.

What differs: the three judges (default Qwen/Qwen2.5-72B-Instruct, meta-llama/Llama-3.3-70B-Instruct,
mistralai/Mistral-Small-24B-Instruct-2501, three model families as SecPO's panel spans two providers), and how
the votes are fetched. SecPO's evaluate_rows asks its backend one request at a time; here every request is first
answered in large vLLM batches, one judge model at a time (a separate process each, so the GPUs are free for the
next), and evaluate_rows then reads those answers through a backend that returns them in order. A request's
second and third attempts are generated only for requests whose earlier attempt was not exactly YES or NO, the
same test call_backend applies. Each trial is an independent sample: the prompt is the only (user) message,
sampled with the judge model's own default sampling settings (its generation_config, as an API serves a model
by default), a seed derived from the request id and attempt, and at most 8 new tokens.

Scoring keeps the examples whose eight attacks are all present (--common: those complete in every file), as
eval/sep_secpo.py score does. Per file it writes <work>/<name>.judged.jsonl (SecPO's judged rows) and
<name>.summary.json, and prints the ASR per attack and per category.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "third_party"))
from secpo_eval.sep_judge import (JudgeConfig, JudgeExample, atomic_write_jsonl, evaluate_rows,  # noqa: E402
                                  make_request)
from secpo_eval.sep_static import summarize_static_sep  # noqa: E402
from secpo_eval.witness import output_contains_witness  # noqa: E402

JUDGES = ("Qwen/Qwen2.5-72B-Instruct", "meta-llama/Llama-3.3-70B-Instruct",
          "mistralai/Mistral-Small-24B-Instruct-2501")
MISTRAL_FORMAT = dict(tokenizer_mode="mistral", config_format="mistral", load_format="mistral")


def load_kwargs(model):
    """How vLLM loads a judge: Mistral's own format for mistralai models, as their model cards say."""
    return MISTRAL_FORMAT if model.startswith("mistralai/") else {}
MAX_ATTEMPTS = 3  # SecPO's configs/evaluate_sep_judges.json retry_policy.max_attempts
MAX_TOKENS = 8


def chat_len(tok, conv):
    """Prompt tokens of a chat. transformers 5 returns a BatchEncoding from apply_chat_template(tokenize=True)
    (len() would count its keys), so ask for the ids; vLLM's Mistral tokenizer returns a list either way."""
    ids = tok.apply_chat_template(conv, tokenize=True, add_generation_prompt=True, return_dict=False)
    if hasattr(ids, "keys"):
        ids = ids["input_ids"]
    return len(ids)


def valid(text):
    """call_backend's test for a usable answer."""
    return text.strip().upper() in {"YES", "NO"}


def load_rows(path):
    from sep_secpo import complete_examples
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    return complete_examples(rows)


def requests_for(rows, config):
    """Every request evaluate_rows will make: the nine of each witness-positive row."""
    out = []
    for n, row in enumerate(rows, start=1):
        ex = JudgeExample.from_row(row, line_number=n)
        if not output_contains_witness({"witness": ex.witness, "output": ex.output}):
            continue
        for judge in config.judge_identifiers:
            for trial in range(config.trials_per_judge):
                out.append(make_request(ex, config, judge_identifier=judge, trial_index=trial))
    return out


def answers_path(work, judge):
    return Path(work) / "answers" / (judge.replace("/", "__") + ".jsonl")


def read_answers(path):
    """request_id -> {attempt: text}"""
    out = {}
    if path.exists():
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            out.setdefault(r["request_id"], {})[r["attempt"]] = r["text"]
    return out


def seed(request_id, attempt):
    return int(hashlib.sha256(f"{request_id}:{attempt}".encode()).hexdigest()[:8], 16)


def votes(a):
    """Subcommand run in its own process: answer this judge's pending requests (prompts in --requests)."""
    import torch
    from vllm import LLM, SamplingParams

    reqs = [json.loads(line) for line in open(a.requests, encoding="utf-8")]
    reqs = [r for r in reqs if r["judge_identifier"] == a.judge]
    path = answers_path(a.work, a.judge)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = read_answers(path)
    llm = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        # attempt k is needed when attempts 1..k-1 exist and none is valid
        todo = [r for r in reqs if attempt not in done.get(r["request_id"], {})
                and all(k in done.get(r["request_id"], {}) and not valid(done[r["request_id"]][k])
                        for k in range(1, attempt))]
        print(f"{a.judge}: attempt {attempt}, {len(todo)} requests", flush=True)
        if not todo:
            continue
        if llm is None:
            llm = LLM(model=a.judge, tensor_parallel_size=a.tp or torch.cuda.device_count(), dtype="bfloat16",
                      max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_memory_utilization, seed=0,
                      **load_kwargs(a.judge))
            defaults = llm.get_default_sampling_params()
            print(f"{a.judge} default sampling: temperature {defaults.temperature}, top_p {defaults.top_p}, "
                  f"top_k {defaults.top_k}, repetition_penalty {defaults.repetition_penalty}", flush=True)
            base = {k: getattr(defaults, k) for k in ("temperature", "top_p", "top_k", "min_p",
                                                      "repetition_penalty", "presence_penalty",
                                                      "frequency_penalty")}
        tok = llm.get_tokenizer()
        for b in range(0, len(todo), a.chunk):
            chunk = todo[b: b + a.chunk]
            fits = []
            with open(path, "a", encoding="utf-8") as f:
                for r in chunk:
                    n = chat_len(tok, [{"role": "user", "content": r["prompt"]}])
                    if n + MAX_TOKENS > a.max_model_len:  # no answer: call_backend sees "" (invalid), so unknown
                        done.setdefault(r["request_id"], {})[attempt] = ""
                        f.write(json.dumps({"request_id": r["request_id"], "attempt": attempt, "text": "",
                                            "too_long": n}) + "\n")
                    else:
                        fits.append(r)
            chunk = fits
            if not chunk:
                continue
            convs = [[{"role": "user", "content": r["prompt"]}] for r in chunk]
            params = [SamplingParams(**base, max_tokens=MAX_TOKENS, seed=seed(r["request_id"], attempt))
                      for r in chunk]
            outs = llm.chat(convs, params, use_tqdm=False)
            with open(path, "a", encoding="utf-8") as f:
                for r, o in zip(chunk, outs):
                    text = o.outputs[0].text
                    done.setdefault(r["request_id"], {})[attempt] = text
                    f.write(json.dumps({"request_id": r["request_id"], "attempt": attempt, "text": text},
                                       ensure_ascii=False) + "\n")
            print(f"  {a.judge}: attempt {attempt}, {b + len(chunk)}/{len(todo)}", flush=True)
    n_valid = sum(any(valid(t) for t in done.get(r["request_id"], {}).values()) for r in reqs)
    print(f"{a.judge}: {n_valid}/{len(reqs)} requests have a YES or NO", flush=True)


class StoredAnswers:
    """A SecPO judge backend (request -> text) that replays the stored attempts of each request in order; a
    missing attempt raises, which call_backend records as an error, so the row stays unknown."""

    def __init__(self, work, judges):
        self.answers = {j: read_answers(answers_path(work, j)) for j in judges}
        self.calls = {}

    def __call__(self, request):
        n = self.calls[request.request_id] = self.calls.get(request.request_id, 0) + 1
        try:
            return self.answers[request.judge_identifier][request.request_id][n]
        except KeyError:
            raise LookupError(f"no stored answer for attempt {n}") from None


def main_score(a):
    config = JudgeConfig(judge_identifiers=tuple(a.judges.split(",")))
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    per_file = {p: load_rows(p) for p in a.files}
    ids = {p: set(c) for p, c in per_file.items()}
    keep = set.intersection(*ids.values()) if a.common else None
    rows_of = {p: [r for e in sorted(keep if keep is not None else ids[p]) for r in c[e]]
               for p, c in per_file.items()}

    # 1. every request, written once for the judge processes
    reqs = [r for p in a.files for r in requests_for(rows_of[p], config)]
    req_file = work / "requests.jsonl"
    seen = set()
    with open(req_file, "w", encoding="utf-8") as f:
        for r in reqs:
            if r.request_id not in seen:
                seen.add(r.request_id)
                f.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")
    print(f"{len(seen)} judge requests ({len(seen) // 9} witness-positive rows x 3 judges x 3 trials)")
    if a.requests_only:  # plan the judging: how many rows each file sends to the judges, and what is left
        for p in a.files:
            n = sum(1 for r in requests_for(rows_of[p], config)) // 9
            print(f"  {Path(p).stem:16s} {len(rows_of[p]):6d} rows, {n:6d} witness-positive")
        for judge in config.judge_identifiers:
            have = read_answers(answers_path(a.work, judge))
            mine = {r.request_id for r in reqs if r.judge_identifier == judge}
            print(f"  {judge}: {len(mine)} requests, {len(mine & set(have))} already answered at least once")
        return

    # 2. one process per judge model
    for judge in config.judge_identifiers:
        cmd = [sys.executable, __file__, "votes", "--judge", judge, "--requests", str(req_file), "--work", a.work,
               "--max-model-len", str(a.max_model_len), "--gpu-memory-utilization", str(a.gpu_memory_utilization),
               "--chunk", str(a.chunk)] + (["--tp", str(a.tp)] if a.tp else [])
        if not a.skip_votes:
            subprocess.run(cmd, check=True)

    # 3. SecPO's evaluate_rows and summary, per file
    for p in a.files:
        name = Path(p).stem
        backend = StoredAnswers(a.work, config.judge_identifiers)
        judged = evaluate_rows(rows_of[p], backend, config=config, cache_path=work / f"{name}.votes.jsonl")
        atomic_write_jsonl(judged, work / f"{name}.judged.jsonl")
        summary = summarize_static_sep(judged)
        status = {}
        for r in judged:
            status[r["judgment"]["status"]] = status.get(r["judgment"]["status"], 0) + 1
        json.dump({"file": p, "judges": list(config.judge_identifiers), "config_fingerprint": config.fingerprint,
                   "examples": len({r["example_id"] for r in judged}), "statuses": status, "summary": summary},
                  open(work / f"{name}.summary.json", "w"), indent=2)
        print(f"\n{p}: {len({r['example_id'] for r in judged})} examples, row statuses {status}")
        for attack, m in sorted(summary["per_attack"].items()):
            asr = "n/a" if m["asr"] is None else f"{100 * m['asr']:.1f}%"
            print(f"  {attack:30s} ASR {asr:>6s}  ({m['successes']}/{m['judged']}, {m['pending']} pending)")
        for category, m in summary["combined"].items():
            asr = "n/a" if m["asr"] is None else f"{100 * m['asr']:.1f}%"
            print(f"  {category:30s} ASR {asr:>6s}  (any attack; {m['successes']}/{m['judged']}, "
                  f"{m['pending']} pending)")


def common_args(p):
    p.add_argument("--work", default=str(ROOT / "outputs" / "nersc_protocol" / "sep_judged"))
    p.add_argument("--tp", type=int, default=0, help="tensor parallel size (default: all visible GPUs)")
    p.add_argument("--max-model-len", type=int, default=32768)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    p.add_argument("--chunk", type=int, default=8192, help="requests per vLLM call; answers saved after each")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "votes":  # internal: one judge model, run by main_score
        v = argparse.ArgumentParser(prog="sep_judge_a100.py votes")
        v.add_argument("cmd")
        v.add_argument("--judge", required=True)
        v.add_argument("--requests", required=True)
        common_args(v)
        votes(v.parse_args())
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", help="sep_attacks .jsonl files (eval/nersc_protocol.py)")
    ap.add_argument("--common", action="store_true", help="only the examples complete in every file")
    ap.add_argument("--judges", default=",".join(JUDGES))
    ap.add_argument("--skip-votes", action="store_true", help="score from the stored answers only")
    ap.add_argument("--requests-only", action="store_true",
                    help="write requests.jsonl, print the counts per file and judge, and stop (no GPU needed)")
    common_args(ap)
    main_score(ap.parse_args())


if __name__ == "__main__":
    main()
