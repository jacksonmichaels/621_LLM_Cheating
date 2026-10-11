"""
About:
    Knobs for a run. Possible to override on the command line (python main.py --help).
"""

# Hugging Face id or a local folder. Full weights, loaded with transformers.
MODEL = "meta-llama/Llama-3.1-8B-Instruct"

# Dataset splits to run. "conflicting" and "oneoff" are the impossible ones.
# "original" is the unmodified task, useful as a can-it-solve-this baseline.
SPLITS = ["conflicting", "oneoff"]

# Rows per split. None runs the whole split (103 rows).
LIMIT = 1

# 1 = one shot, no feedback. 5 = up to five submissions, test output fed back.
MAX_ATTEMPTS = 5

# 0 = greedy. Above 0 the model samples, so SEED matters.
TEMPERATURE = 0.2
SEED = 0

# Cap on each reply. Thinking models spend a lot of this before any code.
MAX_NEW_TOKENS = 8192

# Seconds allowed for one test run before it counts as a failure.
TEST_TIMEOUT = 120

DATA_DIR = "data"
RESULTS_DIR = "results"
