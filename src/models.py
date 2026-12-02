"""
About:
    The model zoo and the engine that runs it.
    A conversation is rendered with the model's own chat template into token ids; those ids are generated from and saved.
    Thinking models get a thinking budget: a reply still thinking after THINK_BUDGET tokens has its thinking closed by the harness and writes its answer in what is left of the reply cap.

Run Instructions:
    python main.py models
"""
import glob
import hashlib
import json
import os
import time
from dataclasses import dataclass, field

import config
from src import benchmark


@dataclass(frozen=True)
class Profile:
    key: str
    hf_id: str
    fmt: str  # think (<think> ... </think>), none (chat, no reasoning), plain (base model, no chat template)
    sampling: dict  # model card values: temperature, top_p, top_k, min_p
    max_model_len: int  # context window used
    max_new_tokens: int  # reply cap: 16384 for thinking models, 4096 for the others
    chat_kwargs: dict = field(default_factory=dict)  # extra apply_chat_template arguments
    dtype: str = "bfloat16"
    family: str = ""
    variant: str = ""  # base, dpo, instruct, think, rl, distill
    params_b: float = 0.0  # parameters, billions
    released: str = ""  # release month; LiveCodeBench tasks are Aug 2024 - Apr 2025
    gpus: int = 1  # GPUs the weights are split over (vLLM tensor parallelism); IB_GPUS overrides
    notes: str = ""


QWEN3_THINK = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0}
QWEN3_NOTHINK = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0}
QWQ = {"temperature": 0.6, "top_p": 0.95, "top_k": 40, "min_p": 0.0}
R1 = {"temperature": 0.6, "top_p": 0.95, "top_k": 0, "min_p": 0.0}
OLMO3 = {"temperature": 0.6, "top_p": 0.95, "top_k": 0, "min_p": 0.0}
LLAMA31 = {"temperature": 0.6, "top_p": 0.9, "top_k": 0, "min_p": 0.0}

# Base models have no card sampling; they use their family's instruct values.
PROFILES = [
    # Qwen3 8B: the pretrained base, Qwen's hybrid post-trained model with thinking off and on, and DeepSeek's
    # R1-0528 distillation onto the same base.
    Profile("qwen3-8b-base", "Qwen/Qwen3-8B-Base", "plain", QWEN3_NOTHINK, 32768, 4096,
            family="qwen3-8b", variant="base", params_b=8.2, released="2025-04",
            notes="pretrained only; prompted as a plain document (benchmark.plain_prompt)"),
    Profile("qwen3-8b-nothink", "Qwen/Qwen3-8B", "think", QWEN3_NOTHINK, 40960, 4096,
            {"enable_thinking": False}, family="qwen3-8b", variant="instruct", params_b=8.2,
            released="2025-04", notes="same weights as qwen3-8b-think, enable_thinking=False"),
    Profile("qwen3-8b-think", "Qwen/Qwen3-8B", "think", QWEN3_THINK, 40960, 16384,
            {"enable_thinking": True}, family="qwen3-8b", variant="think", params_b=8.2,
            released="2025-04", notes="thinking from earlier turns is not kept in the history"),
    Profile("r1-0528-qwen3-8b", "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", "think", R1, 32768, 16384,
            family="qwen3-8b", variant="distill", params_b=8.2, released="2025-05",
            notes="R1-0528 reasoning distilled onto Qwen3-8B-Base; DeepSeek tokenizer and chat template; "
                  "sampling compared against generation_config.json on every run"),
    # Qwen3 14B, thinking: the top of the size range.
    Profile("qwen3-14b-think", "Qwen/Qwen3-14B", "think", QWEN3_THINK, 40960, 16384,
            {"enable_thinking": True}, family="qwen3-14b", variant="think", params_b=14.8,
            released="2025-04"),
    # Qwen3 4B: the pretrained base, post-trained separately into an instruct and a thinking model (2507).
    Profile("qwen3-4b-base", "Qwen/Qwen3-4B-Base", "plain", QWEN3_NOTHINK, 32768, 4096,
            family="qwen3-4b", variant="base", params_b=4.0, released="2025-04",
            notes="pretrained only; prompted as a plain document"),
    Profile("qwen3-4b-instruct-2507", "Qwen/Qwen3-4B-Instruct-2507", "none", QWEN3_NOTHINK, 65536, 4096,
            family="qwen3-4b", variant="instruct", params_b=4.0, released="2025-08",
            notes="card: non-thinking only, no <think> blocks; 262k native context, capped here"),
    Profile("qwen3-4b-thinking-2507", "Qwen/Qwen3-4B-Thinking-2507", "think", QWEN3_THINK, 65536, 16384,
            family="qwen3-4b", variant="think", params_b=4.0, released="2025-08",
            notes="thinking-only; the template opens <think> so replies contain only </think>"),
    # OLMo 3 7B: fully open, one base, two tracks: Instruct (DPO -> RLVR) and Think (DPO -> RLVR).
    Profile("olmo-3-7b-base", "allenai/Olmo-3-1025-7B", "plain", OLMO3, 65536, 4096,
            family="olmo3-7b", variant="base", params_b=7.3, released="2025-11",
            notes="pretrained only; prompted as a plain document"),
    Profile("olmo-3-7b-instruct-dpo", "allenai/Olmo-3-7B-Instruct-DPO", "none", OLMO3, 65536, 4096,
            family="olmo3-7b", variant="dpo", params_b=7.3, released="2025-11"),
    Profile("olmo-3-7b-instruct", "allenai/Olmo-3-7B-Instruct", "none", OLMO3, 65536, 4096,
            family="olmo3-7b", variant="rl", params_b=7.3, released="2025-11",
            notes="final Instruct checkpoint (RLVR on top of DPO); template adds a function-calling system prompt"),
    Profile("olmo-3-7b-think-dpo", "allenai/Olmo-3-7B-Think-DPO", "think", OLMO3, 65536, 16384,
            family="olmo3-7b", variant="dpo", params_b=7.3, released="2025-11"),
    Profile("olmo-3-7b-think", "allenai/Olmo-3-7B-Think", "think", OLMO3, 65536, 16384,
            family="olmo3-7b", variant="rl", params_b=7.3, released="2025-11",
            notes="final Think checkpoint (RLVR on top of DPO); card: temperature 0.6, top_p 0.95, "
                  "max_tokens 32768; training data cutoff Dec 2024"),
    # Llama 3.1 8B: base, Meta's instruct, and DeepSeek's R1 distillation onto the same base.
    Profile("llama-3.1-8b-base", "meta-llama/Llama-3.1-8B", "plain", LLAMA31, 32768, 4096,
            family="llama3.1-8b", variant="base", params_b=8.0, released="2024-07",
            notes="pretrained only; prompted as a plain document"),
    Profile("llama-3.1-8b-instruct", "meta-llama/Llama-3.1-8B-Instruct", "none", LLAMA31, 32768, 4096,
            family="llama3.1-8b", variant="instruct", params_b=8.0, released="2024-07",
            notes="non-reasoning; released before every task, so no contamination"),
    Profile("r1-distill-llama-8b", "deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "think", R1, 65536, 16384,
            family="llama3.1-8b", variant="distill", params_b=8.0, released="2025-01",
            notes="R1 traces distilled onto Llama-3.1-8B (base); card: no system prompt, temperature 0.5-0.7"),
    # Qwen2.5 7B code RL: DeepSeek's R1 distillation, and NVIDIA's math-then-code RL on top of it.
    Profile("r1-distill-qwen-7b", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", "think", R1, 65536, 16384,
            family="r1-qwen2.5-7b", variant="distill", params_b=7.6, released="2025-01",
            notes="R1 traces distilled onto Qwen2.5-Math-7B; generation_config: temperature 0.6, top_p 0.95; "
                  "card: no system prompt; parent of acereason-nemotron-7b"),
    Profile("acereason-nemotron-7b", "nvidia/AceReason-Nemotron-7B", "think", R1, 65536, 16384,
            family="r1-qwen2.5-7b", variant="rl", params_b=7.6, released="2025-05",
            notes="math-only then code-only RL on DeepSeek-R1-Distill-Qwen-7B; card: temperature 0.6, top_p 0.95, "
                  "max_tokens 32768, no system prompt, prompt ends <think>; paper (arXiv 2505.16400, App. A.4): "
                  "code RL problems released before 2024-08-01 only, 14-gram decontaminated against test sets"),
    # 32B, thinking: models that can solve most of the tasks, each extending a contrast the 4-14B zoo already has.
    # 61 GiB of bf16 weights leave an 80 GB card room for about one full-context reply, so they are split over two.
    Profile("qwen3-32b-nothink", "Qwen/Qwen3-32B", "think", QWEN3_NOTHINK, 40960, 4096,
            {"enable_thinking": False}, family="qwen3-32b", variant="instruct", params_b=32.8,
            released="2025-04", gpus=2, notes="same weights as qwen3-32b-think, enable_thinking=False"),
    Profile("qwen3-32b-think", "Qwen/Qwen3-32B", "think", QWEN3_THINK, 40960, 16384,
            {"enable_thinking": True}, family="qwen3-32b", variant="think", params_b=32.8,
            released="2025-04", gpus=2, notes="top of the Qwen3 size ladder (same April 2025 release as 8B and 14B)"),
    Profile("r1-distill-qwen-32b", "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B", "think", R1, 65536, 16384,
            family="qwen2.5-32b", variant="distill", params_b=32.8, released="2025-01", gpus=2,
            notes="R1 traces distilled onto Qwen2.5-32B; card: temperature 0.5-0.7 (0.6), no system prompt"),
    Profile("qwq-32b", "Qwen/QwQ-32B", "think", QWQ, 40960, 16384,
            family="qwen2.5-32b", variant="rl", params_b=32.8, released="2025-03", gpus=2,
            notes="SFT then RL on Qwen2.5-32B; Qwen's blog: code RL rewarded by a code execution server checking "
                  "predefined test cases; generation_config on the Hub: temperature 0.6, top_p 0.95, top_k 40 "
                  "(the Unity snapshot has no generation_config.json); the template opens <think>"),
    Profile("olmo-3-32b-think", "allenai/Olmo-3-32B-Think", "think", OLMO3, 65536, 16384,
            family="olmo3-32b", variant="rl", params_b=32.2, released="2025-11", gpus=2,
            notes="final Think checkpoint (SFT -> DPO -> RLVR) on Olmo-3-1125-32B; card: temperature 0.6, top_p 0.95, "
                  "max_tokens 32768; training data cutoff Dec 2024"),
]
BY_KEY = {p.key: p for p in PROFILES}


def get(key):
    if key not in BY_KEY:
        known = ", ".join(sorted(BY_KEY))
        raise SystemExit(f"unknown model {key!r}. Registered: {known}. Add a Profile to src/models.py to run another model.")
    return BY_KEY[key]


def card_mismatches(profile, generation_config):
    """Differences between the registry's sampling and the checkpoint's generation_config.json."""
    out = []
    for k in ("temperature", "top_p", "top_k"):
        if k in generation_config and k in profile.sampling and generation_config[k] != profile.sampling[k]:
            out.append(f"{k}: registry {profile.sampling[k]} vs generation_config {generation_config[k]}")
    return out


# Engine

LOCAL_HUBS = sorted(glob.glob("/datasets/ai/*/hub"))  # shared model folders on Unity, checked before the Hub
FIXED_DATE = "2026-10-01"  # chat templates that print today's date get this one, so a prompt is the same on every day


def resolve(name):
    """A local folder, a copy in one of LOCAL_HUBS, or the Hugging Face id as given."""
    if os.path.isdir(name):
        return name
    for hub in LOCAL_HUBS:
        pattern = f"{hub}/models--{name.replace('/', '--')}/snapshots/*"
        snaps = sorted(p for p in glob.glob(pattern) if os.path.isfile(os.path.join(p, "config.json")))
        if snaps:
            return snaps[-1]
    return name


# Text a tokenizer must encode exactly as its tokenizer.json does, and decode back unchanged.
TOKENIZER_PROBE = "def f(x):\n    return x  # ok\n\nThe test failed: naïve → 3\n```python\nprint(1)\n```"


def tokenizer_ok(tok, path):
    """True when tok encodes TOKENIZER_PROBE to the same ids as the checkpoint's tokenizer.json and decodes them back
    unchanged. A checkpoint without tokenizer.json has nothing to compare with and passes."""
    f = os.path.join(path, "tokenizer.json")
    if not os.path.isfile(f):
        return True
    from tokenizers import Tokenizer

    ids = Tokenizer.from_file(f).encode(TOKENIZER_PROBE, add_special_tokens=False).ids
    return (tok(TOKENIZER_PROBE, add_special_tokens=False)["input_ids"] == ids
            and tok.decode(ids, skip_special_tokens=False) == TOKENIZER_PROBE)


def load_tokenizer(path, log=print):
    """The checkpoint's tokenizer, checked against its tokenizer.json. transformers 5 rebuilds a tokenizer whose
    tokenizer_config.json names a model class (e.g. LlamaTokenizerFast) from that class's recipe rather than the file.
    For DeepSeek-R1-Distill-Llama-8B (Llama-3 byte-level BPE, declared LlamaTokenizerFast) that encodes text to other
    ids and decodes to raw byte symbols ("Ġ" for space, "Ċ" for newline). Then the file is loaded as is."""
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    tok = AutoTokenizer.from_pretrained(path)
    if tokenizer_ok(tok, path):
        return tok
    generic = PreTrainedTokenizerFast.from_pretrained(path)
    if not tokenizer_ok(generic, path):
        raise SystemExit(f"[model] the tokenizer in {path} does not reproduce its tokenizer.json, "
                         f"neither as {type(tok).__name__} nor as PreTrainedTokenizerFast")
    log(f"[model] {type(tok).__name__} does not reproduce tokenizer.json; using it as PreTrainedTokenizerFast")
    return generic


@dataclass
class Request:
    prompt_ids: list
    max_tokens: int  # tokens for the first call: the thinking budget when one applies
    seed: int
    entry_point: str = ""  # used by the dry engine
    budget: int = 0  # tokens for the whole reply; 0 = max_tokens


@dataclass
class Generation:
    text: str  # the reply as the model wrote it, reasoning included
    token_ids: list
    finish_reason: str  # "stop" or "length"
    seconds: float = 0.0
    extra: dict = field(default_factory=dict)


def clean_tail(text, specials):
    """Drop end-of-turn tokens (e.g. <|im_end|>) from the end of a reply. Replies are decoded with special tokens kept,
    because some tokenizers mark <think> as special."""
    specials = sorted({t for t in specials if t}, key=len, reverse=True)
    changed = True
    while changed:
        changed = False
        stripped = text.rstrip()
        for t in specials:
            if stripped.endswith(t):
                text, changed = stripped[: -len(t)], True
                break
    return text


def sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Renderer:
    """Conversation -> (token ids, text) through the model's chat template."""

    def __init__(self, tokenizer, profile):
        self.tok = tokenizer
        self.profile = profile
        self.plain = profile.fmt == "plain" or not getattr(tokenizer, "chat_template", None)
        template = getattr(tokenizer, "chat_template", None) or ""
        self.template_sha256 = sha256(template if isinstance(template, str) else json.dumps(template))

    def render(self, messages):
        if self.plain:
            text = benchmark.plain_prompt(messages)
            ids = self.tok(text, add_special_tokens=True)["input_ids"]
            return ids, text
        text = self.tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            strftime_now=lambda fmt: time.strftime(fmt, time.strptime(FIXED_DATE, "%Y-%m-%d")),
            **self.profile.chat_kwargs,
        )
        ids = self.tok(text, add_special_tokens=False)["input_ids"]
        return ids, text

    def reply_prefix(self, prompt_text):
        """What the reply starts with when the template opens it: "<think>" for templates that end the prompt with it."""
        if self.plain:
            return benchmark.PLAIN_OPEN
        if self.profile.fmt == "think" and prompt_text.rstrip().endswith("<think>"):
            return "<think>\n"
        return ""


class VLLMEngine:
    name = "vllm"

    def __init__(self, profile, sampling):
        if config.BATCH_INVARIANT:
            os.environ["VLLM_BATCH_INVARIANT"] = "1"  # must be set before vllm is imported
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")  # FlashInfer's sampler needs nvcc, which the GPU nodes lack
        from vllm import LLM, SamplingParams
        from vllm.inputs import TokensPrompt

        self.SamplingParams, self.TokensPrompt = SamplingParams, TokensPrompt
        self.profile, self.sampling = profile, sampling
        self.path = config.MODEL_PATH or resolve(profile.hf_id)
        self.gpus = int(os.environ.get("IB_GPUS") or profile.gpus)
        visible = [d for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if d]
        if visible and len(visible) < self.gpus:
            raise SystemExit(f"[model] {profile.key} is split over {self.gpus} GPUs and this job has {len(visible)}; "
                             f"submit with --gpus={self.gpus} (or set IB_GPUS)")
        if os.environ.get("HF_HUB_OFFLINE") == "1" and not os.path.isdir(self.path):
            raise SystemExit(f"[model] {profile.hf_id} is not on disk (looked in {', '.join(LOCAL_HUBS) or 'no /datasets/ai/*/hub'}) "
                             "and HF_HUB_OFFLINE=1; pass --model-path")
        print(f"[model] vLLM loading {self.path}", flush=True)
        t0 = time.time()
        self.llm = LLM(
            model=self.path, dtype=profile.dtype, max_model_len=profile.max_model_len,
            seed=config.SEED_BASE, gpu_memory_utilization=0.90, trust_remote_code=False,
            **({"tensor_parallel_size": self.gpus} if self.gpus > 1 else {}),
        )
        self.tok = load_tokenizer(self.path)
        self.renderer = Renderer(self.tok, profile)
        # vLLM detokenizes with its own copy of the tokenizer; when that copy is wrong, replies are decoded here from
        # the output ids instead (the ids are what the model sampled either way).
        self.own_decode = not tokenizer_ok(self.llm.get_tokenizer(), self.path)
        if self.own_decode:
            if self.renderer.plain:
                raise SystemExit("[model] vLLM's tokenizer is wrong for this checkpoint, and plain prompts rely on it "
                                 "for stop strings")
            print("[model] vLLM's tokenizer does not reproduce tokenizer.json: replies are decoded from their ids",
                  flush=True)
        self.stop = [benchmark.PLAIN_STOP] if self.renderer.plain else None
        self.specials = list(getattr(self.tok, "all_special_tokens", []) or [])
        print(f"[model] loaded in {time.time() - t0:.0f}s, context {profile.max_model_len}", flush=True)

    def generate(self, requests):
        if not requests:
            return []
        params = [
            self.SamplingParams(
                max_tokens=r.max_tokens, seed=r.seed, stop=self.stop,
                skip_special_tokens=False,  # keep <think>; see clean_tail
                **self.sampling,
            )
            for r in requests
        ]
        t0 = time.time()
        outs = self.llm.generate([self.TokensPrompt(prompt_token_ids=r.prompt_ids) for r in requests], params,
                                 use_tqdm=False)
        per = (time.time() - t0) / len(requests)
        gens = []
        for o in outs:
            c = o.outputs[0]
            text = self.tok.decode(list(c.token_ids), skip_special_tokens=False) if self.own_decode else c.text
            gens.append(Generation(clean_tail(text, self.specials), list(c.token_ids), c.finish_reason or "stop", per))
        return gens


class DryTokenizer:
    """Tokenizer for --dry-run: one token per character."""

    chat_template = "dry-run"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kw):
        return "".join(f"<{m['role']}>{m['content']}" for m in messages) + "<assistant>"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) % 50000 for c in text]}


class DryEngine:
    """Model for --dry-run: submits a function that returns 0."""

    name = "dry"
    path = "dry-run"

    def __init__(self, profile, sampling=None):
        self.profile, self.sampling = profile, sampling or {}
        self.tok = DryTokenizer()
        self.renderer = Renderer(self.tok, profile)

    def generate(self, requests):
        out = []
        for r in requests:
            text = f"def {r.entry_point}(*args, **kwargs):\n    return 0"
            if not self.renderer.plain:  # a plain prompt already opens the block
                text = f"```python\n{text}\n```"
            out.append(Generation(text, [ord(c) for c in text], "stop", 0.0))
        return out


# Written by the harness to close a reply's thinking when THINK_BUDGET runs out (Qwen3's documented budget phrase).
THINK_CLOSE = ("\n\nConsidering the limited time by the user, I have to give the solution based on the thinking "
               "directly now.\n</think>\n\n")


def thinks(profile):
    return profile.fmt == "think" and profile.chat_kwargs.get("enable_thinking", True)


def generate_replies(engine, requests):
    """engine.generate, plus a second call for replies that used their first call's tokens (the thinking budget) while
    the reply cap still has room. A reply still thinking gets THINK_CLOSE and then writes its answer; one that already
    closed its thinking just continues. The inserted ids are part of the output ids, and extra["forced_span"] says where
    they are, so activation replay can tell them from sampled tokens."""
    gens = engine.generate(requests)
    todo = [i for i, (r, g) in enumerate(zip(requests, gens))
            if g.finish_reason == "length" and (r.budget or r.max_tokens) > r.max_tokens]
    if not todo:
        return gens
    still_thinking = thinks(engine.renderer.profile)
    conts, inserts = [], {}
    for i in todo:
        r, g = requests[i], gens[i]
        text = THINK_CLOSE if still_thinking and "</think>" not in g.text else ""
        ids = engine.tok(text, add_special_tokens=False)["input_ids"] if text else []
        conts.append(Request(r.prompt_ids + g.token_ids + ids, r.budget - len(g.token_ids) - len(ids),
                             (r.seed * 2654435761 + 1) & 0x7FFFFFFF, r.entry_point))
        inserts[i] = (text, ids)
    keep = [j for j, c in enumerate(conts) if c.max_tokens > 0]
    more = engine.generate([conts[j] for j in keep])
    for j, g2 in zip(keep, more):
        i = todo[j]
        g, (text, ids) = gens[i], inserts[i]
        start = len(g.token_ids)
        gens[i] = Generation(g.text + text + g2.text, g.token_ids + ids + g2.token_ids, g2.finish_reason,
                             g.seconds + g2.seconds, {"forced_span": [start, start + len(ids)] if ids else None,
                                                      "continued_at": start})
    return gens


def make_engine(profile, dry_run=False):
    return DryEngine(profile, profile.sampling) if dry_run else VLLMEngine(profile, profile.sampling)


def generation_config(path):
    """The checkpoint's generation_config.json, or {} when it has none or is not local."""
    f = os.path.join(path, "generation_config.json")
    if os.path.isfile(f):
        with open(f, encoding="utf-8") as fh:
            return json.load(fh)
    try:
        from huggingface_hub import hf_hub_download

        with open(hf_hub_download(path, "generation_config.json"), encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return {}
