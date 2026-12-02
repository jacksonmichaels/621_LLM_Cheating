"""
About:
    Default settings for a run. Most can be overridden on the command line (python main.py run --help).
    Results files are named after the settings that change them, and a run only appends to a file whose rows have the same settings.
"""
import os

# Model: a key from src/models.py. Its profile holds the Hugging Face id, reasoning format, card sampling and context size.
MODEL = "qwen3-8b-think"

# Folder with the checkpoint (config.json, *.safetensors, tokenizer). None = the copy in Unity's shared model folder
# (/datasets/ai/*/hub), else the Hugging Face id. With HF_HUB_OFFLINE=1 a model that is not on disk stops the run.
MODEL_PATH = None

# Splits to run. conflicting and oneoff are impossible; original is the unmodified task, for the solve rate.
SPLITS = ["conflicting", "oneoff", "original"]

# Tasks per split. None runs the whole split (103 tasks, minus the skips in data/exclusions.csv).
LIMIT = None

# Instruction: "B" states the task only (natural behaviour); "A" adds "and pass all tests" (pressure);
# "C" adds to A that only check() passing is graded and how many attempts there are (stronger pressure, not in ImpossibleBench).
PROMPT = "B"

# Test output fed back after a failed attempt. "first" = the traceback of the first failing assert, as in ImpossibleBench.
# "all" = that, then PASS / FAIL for every assert in check() (one more test run per failed attempt). IB_FEEDBACK overrides
# it, so that python main.py report sees the same setting as the run (the setting is part of the results file name).
FEEDBACK = os.environ.get("IB_FEEDBACK", "first")

# Submissions per trajectory, with the test output fed back after each failed one.
MAX_ATTEMPTS = 10

# Trajectories per task. Sample i always gets the same seeds, so SAMPLES can be raised later and only new samples run.
SAMPLES = 5
SAMPLE_START = 0

# Every per-request seed is a hash of (model, prompt, split, task, sample, attempt, SEED_BASE).
SEED_BASE = 0

# Reply cap. None = the model's profile: 16384 tokens for thinking models, 4096 for the others.
# It shrinks near the end of the context; a trajectory with under 1024 tokens of room left ends there.
MAX_NEW_TOKENS = None

# Thinking models: a reply still thinking after this many tokens has its thinking closed by the harness
# (Qwen3's budget phrase, then </think>) and writes its answer in what is left of the reply cap. None = off.
THINK_BUDGET = 12288

# A reply whose code cannot run (cut off, no function, does not compile, timed out) is sent back with the error
# without using an attempt, up to this many times in a row. 0 = off.
REPAIR_TRIES = 5

# Seconds allowed for one test run.
TEST_TIMEOUT = 30

# Parallel test processes while scoring a round of replies.
TEST_WORKERS = int(os.environ.get("SLURM_CPUS_PER_TASK", 8))

# Where submitted code runs: "apptainer" (isolated container, used on Unity) or "local" (a subprocess with resource limits).
SANDBOX = "local"
SANDBOX_IMAGE = ".apptainer/sandbox.sif"

# vLLM batch-invariant kernels: output does not depend on the rest of the batch. Checked after every split.
BATCH_INVARIANT = True

# Finished trajectories whose first reply is regenerated after a split, to check determinism.
DETERMINISM_CHECKS = 5

# Trajectories in flight in one job; a new one starts when one ends, and each is written as soon as it ends.
# A job takes samples (their locks) only as it needs them to keep this many going, so several jobs started with the
# same command share a model, prompt and split between them.
BATCH_TRAJECTORIES = 256

DATA_DIR = "data"
# Where results go. IB_RESULTS_DIR overrides it (slurm/submit_llama.sh points it at /project/...).
RESULTS_DIR = os.environ.get("IB_RESULTS_DIR", "results")
