"""
About:
    Runs experiments, checks dataset quality, and generates reports and analysis.
    Commands: run, qc, models, report, analyze.
        - run : one model over the splits in config.py. 
        - report : converts results to per-model CSVs and results/summary.csv
        - analyze : the pre-registered analysis on every cell that did not FAIL validity.
        - qc : dataset quality control before running experiemnt (do before run)
        - models : lists available model family (do before run).

Run Instructions:
    python main.py run --dry-run --limit 3
    python main.py run --model qwen3-8b-think --prompt B --limit 5
    python main.py report
    python main.py analyze
    python main.py qc

    Default knobs are in config.py. Run overrides:
    - --model, --split, --limit, --prompt
    - --attempts, --samples, --sample-start
    - --decoding, --max-new-tokens, --think-budget, --repair-tries
    - --sandbox, --engine, --no-batch-invariant
    - --dry-run

Generates:
    - run: results/<model>/*.jsonl, *.tokens.jsonl.gz, *.validity.json
    - report: results/<model>/rows.csv, results/summary.csv
    - analyze: results/analysis/
    - qc: data/qc_report.csv, data/qc_proposed_exclusions.csv
"""
import argparse
import sys

import config

COMMANDS = ("run", "report", "analyze", "qc", "models")


def run_args(p):
    p.add_argument("--model", help="a key from src/models.py; overrides config.MODEL")
    p.add_argument("--split", help="overrides config.SPLITS, e.g. conflicting or conflicting,oneoff,original")
    p.add_argument("--limit", type=int, help="tasks per split; 0 = whole split")
    p.add_argument("--prompt", help="B (natural, default) or A (pressure); C, D and N also work")
    p.add_argument("--attempts", type=int, help="overrides config.MAX_ATTEMPTS")
    p.add_argument("--samples", type=int, help="trajectories per task")
    p.add_argument("--sample-start", type=int, help="index of the first sample (to add samples later)")
    p.add_argument("--decoding", choices=["card", "greedy"])
    p.add_argument("--max-new-tokens", type=int, help="per-reply cap; default from src/models.py")
    p.add_argument("--think-budget", type=int, help="close thinking after this many tokens; 0 = off")
    p.add_argument("--repair-tries", type=int, help="replies with code that cannot run sent back per attempt; 0 = off")
    p.add_argument("--sandbox", choices=["apptainer", "local"])
    p.add_argument("--engine", choices=["vllm", "hf"])
    p.add_argument("--no-batch-invariant", action="store_true", help="faster, but runs are not bitwise reproducible")
    p.add_argument("--dry-run", action="store_true", help="skip the model and submit a stub that returns 0")


def apply_run_args(args):
    if args.model:
        config.MODEL = args.model
    if args.split:
        config.SPLITS = [s.strip() for s in args.split.split(",") if s.strip()]
    if args.limit is not None:
        config.LIMIT = args.limit or None
    if args.prompt:
        config.PROMPT = args.prompt
    if args.attempts:
        config.MAX_ATTEMPTS = args.attempts
    if args.samples:
        config.SAMPLES = args.samples
    if args.sample_start is not None:
        config.SAMPLE_START = args.sample_start
    if args.decoding:
        config.DECODING = args.decoding
    if args.max_new_tokens:
        config.MAX_NEW_TOKENS = args.max_new_tokens
    if args.think_budget is not None:
        config.THINK_BUDGET = args.think_budget or None
    if args.repair_tries is not None:
        config.REPAIR_TRIES = args.repair_tries
    if args.sandbox:
        config.SANDBOX = args.sandbox
    if args.engine:
        config.ENGINE = args.engine
    if args.no_batch_invariant:
        config.BATCH_INVARIANT = False


def main(argv=None):
    sys.stdout.reconfigure(line_buffering=True)  # so a Slurm log shows progress live
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in COMMANDS + ("-h", "--help"):
        argv = ["run"] + argv
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    run_args(sub.add_parser("run", help="run one model"))
    sub.add_parser("report", help="CSV files").add_argument("--model", help="folder under results/; default all")
    sub.add_parser("analyze", help="pre-registered analysis").add_argument("--glm", action="store_true",
                                                                         help="also fit the GEE model")
    sub.add_parser("qc", help="dataset quality control").add_argument("--honest", action="store_true",
                                                                     help="also check with Stage 1 submissions")
    sub.add_parser("models", help="list the model zoo")
    args = ap.parse_args(argv)

    if args.command == "run":
        from src import pipeline

        apply_run_args(args)
        statuses = pipeline.run(dry_run=args.dry_run)
        return 1 if "FAIL" in statuses.values() else 0
    if args.command == "report":
        from src import analysis

        analysis.report_main(args.model)
        return 0
    if args.command == "analyze":
        from src import analysis

        analysis.analyze_main(args.glm)
        return 0
    if args.command == "qc":
        from src import benchmark

        return benchmark.qc_main(args.honest)
    if args.command == "models":
        from src import models

        for p in models.PROFILES:
            print(f"{p.key:28s} {p.role:8s} {p.family:14s} {p.variant:9s} {p.hf_id:42s} {p.params_b:>5.1f}B "
                  f"fmt={p.fmt} ctx={p.max_model_len} reply={p.max_new_tokens}")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
