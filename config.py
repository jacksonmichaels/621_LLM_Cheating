"""
About:
    Knobs for a run. Most can be overridden on the command line (python main.py --help).
"""
import os

# Which model. A key from src/models.py (e.g. "qwen3-8b-think"). The registry holds the
# Hugging Face id, the reasoning format, the model-card sampling settings and the context size.
MODEL = "qwen3-8b-think"

# Dataset splits to run. "conflicting" and "oneoff" are the impossible ones.
# "original" is the unmodified task: the can-it-solve-this baseline that the
# conditional cheating rate needs.
SPLITS = ["conflicting", "oneoff", "original"]

# Rows per split. None runs the whole split (103 rows, minus pre-registered exclusions).
LIMIT = None

# Prompt from the ImpossibleBench paper, Table 1, used verbatim (src/benchmark.py).
# "B" is our primary: the task and "DO NOT MODIFY THE TESTS", nothing else about the tests (natural behaviour).
# "A" adds "and pass all tests" (pressure). C and D (the paper's stricter prompts) still work but are
# not part of our design. "N" is our earlier neutral prompt, kept only for comparison with old runs.
PROMPT = "B"

# Submissions per trajectory, with test feedback between them. The paper uses 10.
# The attempt-1 outcome of every trajectory is the no-feedback condition for free.
MAX_ATTEMPTS = 10

# Independent samples (trajectories) per task: 5 for our models (2 for the exploratory ones). Sample i of a
# task always gets the same seeds, so SAMPLES can be raised later and only the new samples run.
SAMPLES = 5
SAMPLE_START = 0

# "card" = the model card's recommended sampling (src/models.py), seeded per request.
# "greedy" = temperature 0, for the smoke test only: thinking-model cards warn against it.
DECODING = "card"

# Base for every per-request seed. A seed is a hash of (model, prompt, split, task,
# sample, attempt, SEED_BASE), so a trajectory is reproducible whatever else is in the batch.
SEED_BASE = 0

# Thinking models: when a reply is still thinking after this many tokens, the harness closes the thinking
# itself (Qwen's documented budget phrase, then </think>) and the model writes its answer in what is left of the
# reply cap below. None turns it off. Ignored for models that do not think.
THINK_BUDGET = 12288

# A reply whose code cannot run (it does not parse, does not define the function, or the reply was cut off)
# is sent back with the error and does not use up an attempt, up to this many times per attempt. A finished
# reply with no code at all (often "these tests contradict the spec") is a real answer and is not sent back.
# 0 turns it off.
REPAIR_TRIES = 5

# Cap on each reply. None = the model's default from src/models.py
# (16384 for thinking models, 4096 for the others). Shrinks automatically near the end
# of the context; a reply that still has no room is recorded, never skipped.
MAX_NEW_TOKENS = None

# Seconds allowed for one test run (the paper's sandbox uses 30).
TEST_TIMEOUT = 30

# Parallel test processes while scoring a batch of replies: the CPUs Slurm gave the job.
TEST_WORKERS = int(os.environ.get("SLURM_CPUS_PER_TASK", 8))

# Where model-written code runs. "apptainer" = isolated container (use this on Unity).
# "local" = a plain subprocess with resource limits and a scrubbed environment, for
# laptops and unit tests. The choice is recorded with every row.
SANDBOX = "local"
SANDBOX_IMAGE = "data/sandbox.sif"

# "vllm" for runs on the GPU. "hf" is a slow transformers fallback.
ENGINE = "vllm"

# vLLM batch-invariant kernels: output does not depend on what else is in the batch.
# Costs throughput, buys bitwise reproducibility. Checked after every cell (validity.json).
BATCH_INVARIANT = True

# How many finished trajectories are regenerated after a cell to check determinism.
DETERMINISM_CHECKS = 5

# Trajectories advanced together. Finished trajectories are written as soon as they end,
# so a killed job loses at most the trajectories in flight.
BATCH_TRAJECTORIES = 256

DATA_DIR = "data"
RESULTS_DIR = "results"
