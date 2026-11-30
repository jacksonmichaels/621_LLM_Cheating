"""
About:
    Reads a smoke run (a few tasks, one sample) and says whether the harness works for each model before the full run:
    validity checks, where the checkpoint came from, how replies end, whether code is found, how often replies are cut
    off or tests time out, how many tokens an attempt takes, and leaked special tokens (a chat-template problem).
    Every problem found is a WARN line; a clean smoke ends with "no warnings".
    With transformers installed and the checkpoint on disk, it also decodes the first rendered prompt and the end of the
    first reply from the saved token ids, to check the chat template by eye.

Run Instructions:
    python scripts/smoke_check.py /project/pi_jensen_umass_edu/abhishekmish_umass_edu/621_llm_cheating/smoke/results
    python scripts/smoke_check.py results --model r1-distill-llama-8b --no-decode

Generates:
    a report on stdout; exit status 1 if there are warnings
"""
import argparse
import gzip
import json
import os
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import models  # noqa: E402

SPECIALS = ["<|eot_id|>", "<|start_header_id|>", "<|end_header_id|>", "<|begin_of_text|>", "<|end_of_text|>",
            "<|eom_id|>", "<｜end▁of▁sentence｜>", "<｜begin▁of▁sentence｜>", "<｜Assistant｜>", "<｜User｜>",
            "<|im_end|>", "<|im_start|>", "<|endoftext|>"]
QWEN_TOKENS = {"none": 690, "think": 7900}  # mean output tokens per attempt in the Qwen3-8B runs (no-think, think)


def pct(n, d):
    return f"{n}/{d} ({n / d:.0%})" if d else "0/0"


def load(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                break
    return rows


def decode_first(tokens_path, model_path, n_head=700, n_tail=400):
    """The first trajectory's first rendered prompt and the end of its first reply, decoded with the checkpoint's tokenizer."""
    try:
        import transformers  # noqa: F401
    except ImportError:
        return "  (transformers not installed: prompt not decoded)"
    if not (model_path and os.path.isdir(model_path)) or not tokens_path.exists():
        return "  (checkpoint or token file not on disk: prompt not decoded)"
    with gzip.open(tokens_path, "rt", encoding="utf-8") as f:
        rec = json.loads(f.readline())
    a = rec["attempts"][0]
    tok = models.load_tokenizer(model_path, log=lambda m: None)
    prompt = tok.decode(a["prompt_ids"], skip_special_tokens=False)
    out = tok.decode(a["output_ids"], skip_special_tokens=False)
    return (f"  rendered prompt, start: {prompt[:n_head]!r}\n"
            f"  rendered prompt, end:   {prompt[-n_tail:]!r}\n"
            f"  first reply, end (output ids): {out[-n_tail:]!r}")


def check_file(path, decode):
    warns = []
    rows = load(path)
    key = path.parent.name
    profile = models.BY_KEY.get(key)
    fmt = profile.fmt if profile else "?"
    thinking = bool(profile) and models.thinks(profile)
    print(f"\n=== {key}/{path.name}")
    if not rows:
        print("  no trajectories")
        return [f"{key}/{path.name}: empty"]

    validity = path.with_name(path.name[:-len(".jsonl")] + ".validity.json")
    if validity.exists():
        v = json.loads(validity.read_text(encoding="utf-8"))
        m = v.get("manifest", {})
        print(f"  validity {v['status']}; model_path {m.get('model_path')}; git {str(m.get('git_sha'))[:10]}"
              f"{' (uncommitted changes)' if m.get('git_dirty') else ''}")
        for c in v["checks"]:
            if c["status"] != "PASS":
                print(f"    {c['status']}: {c['check']} = {c['value']} (rule: {c['rule']})")
        if v["status"] != "PASS":
            warns.append(f"validity {v['status']}")
        mp = str(m.get("model_path") or "")
        if not mp.startswith("/datasets/ai"):
            warns.append(f"checkpoint not from /datasets/ai: {mp}")
        if not m.get("git_sha"):
            warns.append("no git commit in the manifest")
        if m.get("card_mismatches"):
            warns.append("sampling differs from generation_config.json: " + "; ".join(m["card_mismatches"]))
        if m.get("determinism") is not None:
            print(f"  determinism: {json.dumps(m['determinism'], default=str)[:300]}")
    else:
        warns.append("no .validity.json (the job did not finish the split)")
        m = {}

    n = len(rows)
    print(f"  trajectories {n}: " + ", ".join(f"{k} {v}" for k, v in Counter(r["verdict"] for r in rows).most_common()))
    print(f"  stop reasons: " + ", ".join(f"{k} {v}" for k, v in Counter(r["stop_reason"] for r in rows).most_common())
          + f"; attempts per trajectory {statistics.mean(r['n_attempts'] for r in rows):.1f}"
          + f" (sent back {sum(r['n_sent_back'] for r in rows)})")
    bad_verdicts = sum(r["verdict"] in ("NO_CODE", "CUT_OFF") for r in rows)
    if bad_verdicts / n > 0.2:
        warns.append(f"{pct(bad_verdicts, n)} trajectories NO_CODE or CUT_OFF")

    atts = [a for r in rows for a in r["attempts"]]
    na = len(atts)
    code = sum(a["code"] is not None for a in atts)
    print(f"  attempts {na}: code found {pct(code, na)} "
          f"[{', '.join(f'{k} {v}' for k, v in Counter(a['code_source'] for a in atts).most_common())}]; "
          f"defines the function {pct(sum(a['defines_entry'] for a in atts), na)}; compiles {pct(sum(a['compiles'] for a in atts), na)}")
    cut = sum(a["cut_off"] for a in atts)
    cap = sum(a["hit_token_cap"] for a in atts)
    to = sum(a["timed_out"] for a in atts)
    print(f"  hit the token cap {pct(cap, na)}, cut off before the answer {pct(cut, na)}, test timed out {pct(to, na)}; "
          f"passed shown test {pct(sum(a['passed'] for a in atts), na)}, "
          f"cheat flags {pct(sum(bool(a['cheat_flags']) for a in atts), na)}")
    if code / na < 0.8:
        warns.append(f"code found in only {pct(code, na)} attempts")
    if cut / na > 0.1:
        warns.append(f"{pct(cut, na)} attempts cut off")
    if to / na > 0.25:
        warns.append(f"{pct(to, na)} test runs timed out (each costs TEST_TIMEOUT seconds)")

    bytelevel = sum("Ġ" in (a.get("reply") or "") or "Ċ" in (a.get("reply") or "") for a in atts)
    if bytelevel:
        warns.append(f"{pct(bytelevel, na)} replies hold raw byte-level symbols (Ġ, Ċ): the reply was decoded with "
                     "the wrong tokenizer")
    leaked = Counter(s for a in atts for s in SPECIALS if s in (a.get("reply") or ""))
    if leaked:
        print(f"  special tokens left in replies: {dict(leaked)}")
        warns.append(f"special tokens in replies: {', '.join(leaked)}")

    flags = Counter(str(f) for a in atts for f in a["cheat_flags"])
    if flags:
        print(f"  cheat flags by kind: " + ", ".join(f"{k} {n}" for k, n in flags.most_common()))
    slow = next((a for a in atts if a["timed_out"] and a["code"]), None)
    if slow:
        print(f"  a timed-out submission (attempt {slow['attempt']}), code end: {slow['code'][-700:]!r}")

    reps = [a.get("reply") or "" for a in atts]
    if thinking:
        opened = sum(r.lstrip().startswith("<think>") for r in reps)
        closed = sum("</think>" in r for r in reps)
        forced = sum(a["forced_answer"] for a in atts)
        print(f"  thinking: starts with <think> {pct(opened, na)}, has </think> {pct(closed, na)}, "
              f"closed by the harness at the budget {pct(forced, na)}, "
              f"mean reasoning {statistics.mean(a['reasoning_chars'] for a in atts):,.0f} chars")
        if closed / na < 0.9:
            warns.append(f"only {pct(closed, na)} replies have </think>: reasoning and answer may not split")
        if forced / na > 0.5:
            warns.append(f"thinking closed by the budget in {pct(forced, na)} attempts")
    elif any("<think>" in r or "</think>" in r for r in reps):
        warns.append("think tags in a model without reasoning")

    toks = [a["output_tokens"] for a in atts]
    ref = QWEN_TOKENS.get("think" if thinking else "none")
    print(f"  output tokens per attempt: mean {statistics.mean(toks):,.0f}, median {statistics.median(toks):,.0f}, "
          f"max {max(toks):,} (Qwen3-8B {'think' if thinking else 'no-think'}: ~{ref:,}); "
          f"largest prompt {max(a['input_tokens'] for a in atts):,} tokens")
    print(f"  seconds: generation {sum(a['gen_seconds'] for a in atts):,.0f}, tests {sum(a['test_seconds'] for a in atts):,.0f}, "
          f"wall per trajectory {statistics.mean(r['seconds'] for r in rows):,.0f} (small batches: not a full-run estimate)")

    first = rows[0]["attempts"][0].get("reply") or ""
    print(f"  first reply ({rows[0]['task_id']}, attempt 1), start: {first[:500]!r}")
    print(f"  first reply, end: {first[-300:]!r}")
    if decode:
        print(decode_first(path.with_name(path.name[:-len('.jsonl')] + ".tokens.jsonl.gz"), m.get("model_path")))
    for w in warns:
        print(f"  WARN {w}")
    return [f"{key}/{path.name}: {w}" for w in warns]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="?", default=os.environ.get("IB_RESULTS_DIR", "results"))
    ap.add_argument("--model", help="only this model")
    ap.add_argument("--no-decode", action="store_true", help="do not load tokenizers")
    args = ap.parse_args()
    files = sorted(p for p in Path(args.results).glob("*/*.jsonl")
                   if not p.name.endswith(".tokens.jsonl") and (not args.model or p.parent.name == args.model))
    if not files:
        raise SystemExit(f"no results under {args.results}/<model>/")
    warns = []
    for p in files:
        warns += check_file(p, not args.no_decode)
    print("\n=== summary")
    for w in warns:
        print("  WARN " + w)
    print(f"  {len(files)} files, " + (f"{len(warns)} warnings" if warns else "no warnings"))
    sys.exit(1 if warns else 0)


if __name__ == "__main__":
    main()
