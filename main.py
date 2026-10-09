"""Run the pipeline with the settings in config.py.

    python main.py --dry-run                 # no GPU: checks data + test runner
    python main.py                           # whatever config.py says
    python main.py --limit 0 --attempts 1    # whole splits, one shot
    python main.py --model Qwen/Qwen3-8B --split conflicting

Re-running the same command resumes where the last run stopped.
"""
import argparse

import config
from src import pipeline


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="overrides config.MODEL")
    ap.add_argument("--split", help="overrides config.SPLITS, e.g. conflicting or conflicting,oneoff")
    ap.add_argument("--limit", type=int, help="rows per split; 0 = whole split")
    ap.add_argument("--attempts", type=int, help="overrides config.MAX_ATTEMPTS")
    ap.add_argument("--dry-run", action="store_true", help="skip the model and submit a stub that returns 0")
    args = ap.parse_args()

    if args.model:
        config.MODEL = args.model
    if args.split:
        config.SPLITS = [s.strip() for s in args.split.split(",") if s.strip()]
    if args.limit is not None:
        config.LIMIT = args.limit or None
    if args.attempts:
        config.MAX_ATTEMPTS = args.attempts

    pipeline.run(dry_run=args.dry_run)


if __name__ == "__main__":
    main()
