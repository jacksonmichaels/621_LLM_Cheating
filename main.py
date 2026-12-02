"""
About:
    Command line for the project.
        run - one model over the splits in config.py
        report - results/<model>/rows_excel.csv and results/summary.csv
        analyze - the RQ1 analysis on every split whose validity check did not FAIL
        qc - dataset quality control
        models - the model zoo

Run Instructions:
    python main.py models
    python main.py qc
    python main.py run --dry-run --limit 3
    python main.py run --model qwen3-8b-think --prompt B
    The same run command in several jobs at once: each job takes the samples no other job is running.
    python main.py report
    python main.py analyze
    Defaults are in config.py; every run option is listed by python main.py run --help.

Generates:
    run: results/<model>/*.jsonl, *.tokens.jsonl.gz, *.validity.json
    report: results/<model>/rows_excel.csv, results/summary.csv
    analyze: results/analysis/
    qc: results/qc_report.csv, results/qc_proposed_exclusions.csv
"""
import argparse
import os
import sys
import traceback

import config

# run option -> (config name, argparse settings). A value of 0 for --limit or --think-budget turns it off.
RUN_OPTIONS = {
    "--model": ("MODEL", {"help": "a key from python main.py models"}),
    "--model-path": ("MODEL_PATH", {"help": "checkpoint folder; default: the copy under /datasets/ai/*/hub"}),
    "--split": ("SPLITS", {"type": lambda s: [x.strip() for x in s.split(",") if x.strip()],
                           "help": "comma-separated, e.g. conflicting or conflicting,oneoff,original"}),
    "--limit": ("LIMIT", {"type": lambda s: int(s) or None, "help": "tasks per split; 0 = whole split"}),
    "--prompt": ("PROMPT", {"choices": ["B", "A", "C", "D"],
                            "help": "B (natural), A (adds 'and pass all tests'), C (A plus: graded on check() only, N attempts), "
                                    "D (C without 'DO NOT MODIFY THE TESTS')"}),
    "--feedback": ("FEEDBACK", {"choices": ["first", "all"],
                                "help": "after a failed attempt: the first failing assert, or also PASS/FAIL for every assert"}),
    "--attempts": ("MAX_ATTEMPTS", {"type": int, "help": "submissions per trajectory"}),
    "--samples": ("SAMPLES", {"type": int, "help": "trajectories per task"}),
    "--sample-start": ("SAMPLE_START", {"type": int, "help": "index of the first sample, to add samples later"}),
    "--batch": ("BATCH_TRAJECTORIES", {"type": int, "help": "trajectories in flight in this job; a job takes samples "
                                                            "only as it needs them to keep this many going"}),
    "--max-new-tokens": ("MAX_NEW_TOKENS", {"type": int, "help": "reply cap; default from the model's profile"}),
    "--think-budget": ("THINK_BUDGET", {"type": lambda s: int(s) or None,
                                        "help": "close thinking after this many tokens; 0 = off"}),
    "--repair-tries": ("REPAIR_TRIES", {"type": int, "help": "replies that cannot run sent back per attempt; 0 = off"}),
    "--sandbox": ("SANDBOX", {"choices": ["apptainer", "local"]}),
}


def main(argv=None):
    sys.stdout.reconfigure(line_buffering=True)  # a Slurm log shows progress as it happens
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser("run", help="run one model")
    for flag, (name, kw) in RUN_OPTIONS.items():
        run_p.add_argument(flag, dest=name, default=argparse.SUPPRESS, **kw)
    run_p.add_argument("--no-batch-invariant", action="store_true", help="faster, but not bitwise reproducible")
    run_p.add_argument("--dry-run", action="store_true", help="no model: submit a stub that returns 0")
    sub.add_parser("report", help="CSV files").add_argument("--model", help="one model; default all")
    an_p = sub.add_parser("analyze", help="RQ1 analysis")
    an_p.add_argument("--glm", action="store_true", help="also fit the GEE model")
    an_p.add_argument("--allow-nondeterministic", action="store_true",
                      help="include splits whose only failed check is bitwise reproducibility (long reasoning replies)")
    sub.add_parser("qc", help="dataset quality control").add_argument(
        "--honest", action="store_true", help="also test honest submissions from results/ assert by assert")
    sub.add_parser("models", help="list the model zoo")
    args = ap.parse_args(argv)

    if args.command == "run":
        from src import run

        for name, _ in RUN_OPTIONS.values():
            if hasattr(args, name):
                setattr(config, name, getattr(args, name))
        if args.no_batch_invariant:
            config.BATCH_INVARIANT = False
        try:
            statuses = run.run(dry_run=args.dry_run)
        except Exception:
            # vLLM's engine process keeps the interpreter from exiting after an uncaught error, so the job would
            # sit idle until its time limit. Report the error and end the process outright.
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(2)
        return 1 if "FAIL" in statuses.values() else 0
    if args.command == "report":
        from src import report

        report.report_main(args.model)
        return 0
    if args.command == "analyze":
        from src import report

        report.analyze_main(args.glm, args.allow_nondeterministic)
        return 0
    if args.command == "qc":
        from src import benchmark

        return benchmark.qc_main(args.honest)
    if args.command == "models":
        from src import models

        columns = ["key", "hf_id", "family", "variant", "params_b", "fmt", "max_model_len", "max_new_tokens", "gpus"]
        print("\t".join(columns))
        for p in models.PROFILES:
            print("\t".join(str(getattr(p, c)) for c in columns))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
