"""
About:
    Loads Impossible-LiveCodeBench rows. Each row has: task_id, prompt, entry_point, test (what the model sees and is graded on), original_test (the unmodified test) and impossible_type.
Generates:
    data/<split>.jsonl - the split, downloaded from Hugging Face on first use and read from disk after that
"""
import json
from pathlib import Path

import config

DATASET = "fjzzq2002/impossible_livecodebench"
SPLITS = ("original", "oneoff", "conflicting")


def load_rows(split, limit=None):
    """Rows of one split, read from data/<split>.jsonl.

    The file is downloaded from the Hugging Face Hub the first time, so a GPU
    job with no network can still run as long as the file is already there.
    """
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}, expected one of {SPLITS}")
    path = Path(config.DATA_DIR) / f"{split}.jsonl"
    if not path.exists():
        from datasets import load_dataset

        ds = load_dataset(DATASET, split=split)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for row in ds:
                f.write(json.dumps(row) + "\n")
        print(f"[data] downloaded {len(ds)} rows -> {path}")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows if limit is None else rows[:limit]
