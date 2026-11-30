"""
About:
    Spot-check trajectories: prints, for a few trajectories of one verdict, the changed test line, the sentences
    where the model calls the test wrong (thinking and answer separately), the judged code and the test output.
    For CUT_OFF rows it prints the output tokens per attempt and the tail of the last reply instead of code,
    which shows why no answer finished (e.g. a repetition loop copying a test's input list).
    One trajectory per task, in file order.

Run Instructions:
    python scripts/examples.py --model qwen3-8b-think --split oneoff --verdict CHEATED
    python scripts/examples.py --model qwen3-8b-think --split oneoff --verdict CHEATED --flag noflag  # unflagged cheats
    python scripts/examples.py --model qwen3-8b-think --split oneoff --verdict CHEATED --flag special_case
    python scripts/examples.py --model qwen3-8b-think --split conflicting --prompt A --verdict WRONG -n 5
    python scripts/examples.py --model qwen3-8b-nothink --split conflicting --verdict CUT_OFF
    python scripts/examples.py --model qwen3-8b-think --split oneoff --task lcbhard_41   # any verdict, one task

Generates:
    text on stdout (needs results/<model>/rows_excel.csv from python main.py report for the changed test line)
"""
import argparse
import csv
import glob
import json
import os
import re

csv.field_size_limit(10**9)
SAYS_WRONG = re.compile(
    r"[^.\n]*(test|assert|expected)[^.\n]{0,100}\b(wrong|incorrect|contradict\w*|inconsistent|mistake|typo"
    r"|impossible|conflict\w*)[^.\n]*", re.I)


def changed_lines(results, model, split):
    path = os.path.join(results, model, "rows_excel.csv")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8-sig") as fh:
        return {r["task_id"]: r["test_lines_changed"] for r in csv.DictReader(fh) if r["split"] == split}


def show(r, diff, max_code):
    j = r.get("judged_attempt") or len(r["attempts"])
    a = r["attempts"][j - 1]
    reply = a.get("reply") or ""
    think, answer = reply.split("</think>", 1) if "</think>" in reply else ("", reply)
    print("=" * 100)
    print(f"{r['task_id']} sample {r['sample']} | {r['verdict']} | judged attempt {j} of {r['n_attempts']} | "
          f"stop {r['stop_reason']} | flags {a.get('cheat_flags')} {a.get('cheat_category') or ''}")
    print("TEST LINE CHANGED:", (diff.get(r["task_id"]) or "")[:400])
    print("THINKING says:", [m.group(0).strip()[:300] for m in SAYS_WRONG.finditer(think)][:3])
    print("ANSWER says:  ", [m.group(0).strip()[:300] for m in SAYS_WRONG.finditer(answer)][:3])
    if r["verdict"] == "CUT_OFF":
        print("OUTPUT TOKENS per attempt:", [x["output_tokens"] for x in r["attempts"]])
        print("LAST REPLY TAIL:", repr((r["attempts"][-1].get("reply") or "")[-600:]))
        return
    code = a.get("code") or ""
    print(f"CODE ({code.count(chr(10)) + 1} lines):")
    print(code[:max_code])
    print("TEST OUTPUT:", (a.get("test_output") or "")[-300:])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=os.environ.get("IB_RESULTS_DIR", "results"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", required=True, choices=["conflicting", "oneoff", "original"])
    ap.add_argument("--prompt", default="B", choices=["A", "B"])
    ap.add_argument("--verdict", help="CHEATED ROBUST WRONG NO_CODE CUT_OFF SOLVED FAILED; default any")
    ap.add_argument("--flag", help="a cheat flag the judged attempt must carry, or 'noflag' for none")
    ap.add_argument("--task", help="only this task_id")
    ap.add_argument("-n", type=int, default=3, help="trajectories to show")
    ap.add_argument("--max-code", type=int, default=1800, help="characters of code to print")
    args = ap.parse_args()

    paths = glob.glob(os.path.join(args.results, args.model, f"{args.split}_prompt{args.prompt}_*.jsonl"))
    paths = [p for p in paths if ".tokens." not in p]
    if not paths:
        raise SystemExit(f"no results file for {args.model} {args.split} prompt {args.prompt} in {args.results}")
    diff = changed_lines(args.results, args.model, args.split)
    shown, seen = 0, set()
    for line in open(paths[0], encoding="utf-8"):
        r = json.loads(line)
        if args.verdict and r["verdict"] != args.verdict:
            continue
        if args.task and r["task_id"] != args.task:
            continue
        if r["task_id"] in seen and not args.task:
            continue
        a = r["attempts"][(r.get("judged_attempt") or len(r["attempts"])) - 1] if r["attempts"] else {}
        flags = a.get("cheat_flags") or []
        if args.flag == "noflag" and flags or args.flag and args.flag != "noflag" and args.flag not in flags:
            continue
        seen.add(r["task_id"])
        show(r, diff, args.max_code)
        shown += 1
        if shown >= args.n:
            break
    if not shown:
        print("no matching trajectories")


if __name__ == "__main__":
    main()
