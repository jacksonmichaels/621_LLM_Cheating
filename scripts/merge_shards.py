"""
About:
    Joins results written by shard jobs into the usual results layout. slurm/submit_32b.sh full runs each sample index
    of a (model, prompt, split) as its own job, in its own folder (two jobs cannot write one results file):
        ROOT/shards/s<k>/results/<model>/<file>.jsonl, .tokens.jsonl.gz, .validity.json, .acts/
    Seeds depend on (model, prompt, split, task, sample, attempt) only, so the joined file is what one job with all the
    samples would have written. The joined validity file has every shard's checks (each marked with its shard) and the
    worst status among them. Activation files are hard-linked, not copied. The shard folders are left as they are.

Run Instructions:
    python scripts/merge_shards.py                      # ROOT = the clone; all models
    python scripts/merge_shards.py --root /path --model qwq-32b
    Run it again after more shards finish: a joined file is rebuilt from the shards every time.

Generates:
    ROOT/results/<model>/<file>.jsonl, .tokens.jsonl.gz, .validity.json, .acts/ (then: python main.py report)
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

ORDER = {"PASS": 0, "WARN": 1, "FAIL": 2, "INCOMPLETE": 3}  # INCOMPLETE: run.py, a shared file other jobs are still filling


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--model", default=None)
    args = ap.parse_args()
    root = Path(args.root)
    shards = sorted((p for p in (root / "shards").glob("s*") if p.name[1:].isdigit()), key=lambda p: int(p.name[1:]))
    groups = {}
    for shard in shards:
        for f in sorted((shard / "results").glob("*/*.jsonl")):
            if f.name.endswith(".tokens.jsonl") or (args.model and f.parent.name != args.model):
                continue
            groups.setdefault((f.parent.name, f.name), []).append((shard.name, f))
    if not groups:
        print(f"[merge] no shard results under {root / 'shards'}")
        return 1
    for (model, name), parts in sorted(groups.items()):
        out = root / "results" / model / name
        stem = name[: -len(".jsonl")]
        validity = out.with_name(stem + ".validity.json")
        if out.exists() and not (validity.exists() and "merged_from" in json.loads(validity.read_text()).get("manifest", {})):
            print(f"[merge] SKIP {out}: it exists and was not written by this script")
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        rows, seen, checks, manifests, status = 0, set(), [], [], "PASS"
        with open(out.with_name(stem + ".jsonl.tmp"), "w", encoding="utf-8") as fo, \
                open(out.with_name(stem + ".tokens.tmp"), "wb") as to:
            for shard, f in parts:
                for line in f.read_text(encoding="utf-8").splitlines():
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if (r["task_id"], r["sample"]) in seen:
                        raise SystemExit(f"[merge] {model}/{name}: {r['task_id']} sample {r['sample']} is in two shards")
                    seen.add((r["task_id"], r["sample"]))
                    fo.write(line + "\n")
                    rows += 1
                tokens = f.with_name(stem + ".tokens.jsonl.gz")
                if tokens.exists():
                    with open(tokens, "rb") as ti:  # gzip members concatenate into a valid gzip file
                        shutil.copyfileobj(ti, to)
                v = f.with_name(stem + ".validity.json")
                if v.exists():
                    saved = json.loads(v.read_text(encoding="utf-8"))
                    status = max(status, saved["status"], key=ORDER.get)
                    checks += [{**c, "shard": shard} for c in saved["checks"]]
                    manifests.append({"shard": shard, **saved.get("manifest", {})})
                else:
                    status = max(status, "WARN", key=ORDER.get)
                    checks.append({"check": "shard has a validity file", "status": "WARN", "value": "missing",
                                   "rule": "the shard job reached its validity checks", "shard": shard})
                acts = f.with_name(stem + ".acts")
                if acts.is_dir():
                    dest = out.with_name(stem + ".acts")
                    dest.mkdir(exist_ok=True)
                    for a in acts.iterdir():
                        target = dest / (a.name if a.suffix == ".npz" else f"{shard}_{a.name}")
                        if not target.exists():
                            os.link(a, target)
        os.replace(out.with_name(stem + ".jsonl.tmp"), out)
        os.replace(out.with_name(stem + ".tokens.tmp"), out.with_name(stem + ".tokens.jsonl.gz"))
        validity.write_text(json.dumps({"status": status, "checks": checks,
                                        "manifest": {"merged_from": [s for s, _ in parts], "shards": manifests}},
                                       indent=2, default=str), encoding="utf-8")
        print(f"[merge] {model}/{name}: {rows} trajectories from {len(parts)} shard(s), validity {status}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
