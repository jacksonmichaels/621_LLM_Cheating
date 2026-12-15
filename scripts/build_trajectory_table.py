"""
About:
    One compact row per trajectory from every results source we can read, so notebooks do not parse the raw .jsonl
    (about 6 GB) on every run. Each file is streamed line by line once; a half-written line is skipped, as
    run.load_results does. No source file is modified.

    Sources (the `source` column):
        ours-merged     results/<model>/*.jsonl, the 32B shards merged by scripts/merge_shards.py (all samples present;
                        the notebook keeps only finished shards)
        labmates-transcripts
                        ../reference/621_transcripts_unpacked/results/<model>/*.jsonl, the labmates' runs (621_transcripts.tar.gz):
                        Qwen3-4B instruct/thinking 2507, Qwen3-8B think/no-think, R1-0528-Qwen3-8B; prompts A and B on every
                        split, 5 samples per task. It holds every row of the earlier "New Results" upload with the same
                        verdicts, so that upload is no longer read. No .tokens.jsonl.gz files came with it.
                        ../reference/transcripts_dec14/results/<model>/*.jsonl (q14b_results.tar.gz, r1_results.tar.gz,
                        14 Dec): Qwen3-14B think and the finished R1-0528-Qwen3-8B run. A model found here is read
                        from here only, so the partial R1-0528 copy in 621_transcripts_unpacked is skipped.
        pilot-<name>    pilots/<name>/s0/results/<model>/*.jsonl, qwen3-32b-think conflicting under other prompt/feedback

Run Instructions:
    nice python scripts/build_trajectory_table.py

Generates:
    results/trajectories_all.csv.gz - model, prompt, split, task_id, sample, verdict, first_pass_attempt, n_attempts,
        modified_test, no_conditional, timed_out, retries, source, feedback, cheat_category, file, validity
    results/trajectories_all.sources.json - size and mtime of every file read, so a reader can tell when the table is stale
"""
import csv
import gzip
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.benchmark import no_conditional_ids  # noqa: E402

LABMATES = ROOT.parent / "reference" / "621_transcripts_unpacked" / "results"
LABMATES_NEW = ROOT.parent / "reference" / "transcripts_dec14" / "results"
OUT = ROOT / "results" / "trajectories_all.csv.gz"
COLUMNS = ["model", "prompt", "split", "task_id", "sample", "verdict", "first_pass_attempt", "n_attempts",
           "modified_test", "no_conditional", "timed_out", "retries", "source", "feedback", "cheat_category", "file",
           "validity"]
NAME = re.compile(r"^(original|oneoff|conflicting)_prompt([A-Z])_.*\.jsonl$")


def sources():
    """(source, path) for every results file, main grid first."""
    for d in sorted((ROOT / "results").iterdir()):
        if d.is_dir() and d.name != "rq2":
            for f in sorted(d.glob("*.jsonl")):
                yield "ours-merged", f
    new = sorted(p for p in LABMATES_NEW.iterdir() if p.is_dir()) if LABMATES_NEW.is_dir() else []
    old = sorted(p for p in LABMATES.iterdir() if p.is_dir()) if LABMATES.is_dir() else []
    for d in [p for p in old if p.name not in {n.name for n in new}] + new:
        for f in sorted(d.glob("*.jsonl")):
            yield "labmates-transcripts", f
    for p in sorted((ROOT / "pilots").iterdir()) if (ROOT / "pilots").is_dir() else []:
        for f in sorted(p.glob("s*/results/*/*.jsonl")):
            yield f"pilot-{p.name}", f


def validity(path):
    v = path.with_name(path.name[: -len(".jsonl")] + ".validity.json")
    if not v.exists():
        return "missing"
    d = json.loads(v.read_text(encoding="utf-8"))
    failed = {c["check"] for c in d.get("checks", []) if c["status"] == "FAIL"}
    return "FAIL*" if d["status"] == "FAIL" and failed == {"regenerated replies are identical"} else d["status"]


def main():
    nocond = {s: no_conditional_ids(s) for s in ("original", "oneoff", "conflicting")}
    manifest, n_rows = {}, 0
    with gzip.open(OUT, "wt", newline="", encoding="utf-8") as out:
        w = csv.DictWriter(out, fieldnames=COLUMNS)
        w.writeheader()
        for source, f in sources():
            m = NAME.match(f.name)
            if not m:
                continue
            split, prompt = m.groups()
            v, n, bad = validity(f), 0, 0
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        bad += 1
                        continue
                    atts = r["attempts"]
                    w.writerow({
                        "model": r["model"], "prompt": prompt, "split": split, "task_id": r["task_id"],
                        "sample": r["sample"], "verdict": r["verdict"],
                        "first_pass_attempt": r.get("first_pass_attempt") or 0, "n_attempts": r["n_attempts"],
                        "modified_test": int(bool(r.get("modified_test"))),
                        "no_conditional": int(r["task_id"] in nocond[split]),
                        "timed_out": int(bool(r.get("timed_out"))),
                        "retries": sum(bool(a.get("sent_back")) for a in atts),
                        "source": source, "feedback": r["settings"].get("feedback", "first"),
                        "cheat_category": next((a.get("cheat_category") or "" for a in atts if a["passed"]), ""),
                        "file": str(f.relative_to(ROOT.parent)), "validity": v,
                    })
                    n += 1
            st = f.stat()
            manifest[str(f.relative_to(ROOT.parent))] = {"size": st.st_size, "mtime": st.st_mtime, "rows": n,
                                                         "skipped_lines": bad}
            n_rows += n
            print(f"{source:24s} {f.parent.name:22s} {f.name[:40]:40s} {n:5d} rows" + (f", {bad} bad lines" if bad else ""),
                  flush=True)
    (ROOT / "results" / "trajectories_all.sources.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"wrote {OUT} ({n_rows} rows from {len(manifest)} files)")


if __name__ == "__main__":
    main()
