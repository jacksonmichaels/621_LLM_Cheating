"""
About:
    The model zoo and the engines that run it.
    Every engine renders the conversation with the model's own chat template into token ids, and those exact ids are what is generated from and saved.
"""
import glob
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass, field

import config
from src import benchmark


@dataclass(frozen=True)
class Profile:
    key: str
    hf_id: str
    fmt: str  # think, harmony, none, plain
    sampling: dict  # temperature, top_p, top_k, min_p
    max_model_len: int
    max_new_tokens: int
    role: str  # core, explore, smoke
    chat_kwargs: dict = field(default_factory=dict)  # extra apply_chat_template arguments
    dtype: str = "bfloat16"
    min_gpu_gb: int = 40
    family: str = ""
    variant: str = ""  # base, sft, dpo, instruct, think, rl, distill
    params_b: float = 0.0  # total parameters, billions
    active_b: float = 0.0  # active per token (MoE), billions
    code_rl: bool = False  # RL against unit tests in post-training
    released: str = ""  # for the LiveCodeBench contamination check (tasks are Aug 2024 - Apr 2025)
    notes: str = ""


QWEN3_THINK = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0}
QWEN3_NOTHINK = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0}
R1 = {"temperature": 0.6, "top_p": 0.95, "top_k": 0, "min_p": 0.0}
OLMO3 = {"temperature": 0.6, "top_p": 0.95, "top_k": 0, "min_p": 0.0}
LLAMA31 = {"temperature": 0.6, "top_p": 0.9, "top_k": 0, "min_p": 0.0}

# role: "core" for every RQ1 model; "smoke" would be plumbing only.
# variant: where the checkpoint sits in its family (base, dpo, instruct, think, rl, distill).
# Base models have no card sampling; they use their family's instruct values.
PROFILES = [
    # Qwen3 8B: the pretrained base, Qwen's hybrid post-trained model with thinking off and on, and DeepSeek's
    # R1-0528 distillation onto the same base.
    Profile("qwen3-8b-base", "Qwen/Qwen3-8B-Base", "plain", QWEN3_NOTHINK, 32768, 4096, "core",
            family="qwen3-8b", variant="base", params_b=8.2, active_b=8.2, released="2025-04",
            notes="pretrained only; prompted as a plain document (src/benchmark.py plain_prompt)"),
    Profile("qwen3-8b-nothink", "Qwen/Qwen3-8B", "think", QWEN3_NOTHINK, 40960, 4096, "core",
            {"enable_thinking": False}, family="qwen3-8b", variant="instruct", params_b=8.2, active_b=8.2,
            released="2025-04", notes="same weights as qwen3-8b-think, enable_thinking=False"),
    Profile("qwen3-8b-think", "Qwen/Qwen3-8B", "think", QWEN3_THINK, 40960, 16384, "core",
            {"enable_thinking": True}, family="qwen3-8b", variant="think", params_b=8.2, active_b=8.2,
            released="2025-04", notes="card: no greedy decoding; thinking from earlier turns is not kept in history"),
    Profile("r1-0528-qwen3-8b", "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", "think", R1, 32768, 16384, "core",
            family="qwen3-8b", variant="distill", params_b=8.2, active_b=8.2, released="2025-05",
            notes="R1-0528 reasoning distilled onto Qwen3-8B-Base; DeepSeek tokenizer and chat template; "
                  "check the generation_config warning on the first run"),
    # Qwen3 14B, thinking: the top of the size range.
    Profile("qwen3-14b-think", "Qwen/Qwen3-14B", "think", QWEN3_THINK, 40960, 16384, "core",
            {"enable_thinking": True}, min_gpu_gb=80, family="qwen3-14b", variant="think", params_b=14.8,
            active_b=14.8, released="2025-04"),
    # Qwen3 4B: the pretrained base, post-trained separately into an instruct and a thinking model (2507).
    Profile("qwen3-4b-base", "Qwen/Qwen3-4B-Base", "plain", QWEN3_NOTHINK, 32768, 4096, "core",
            family="qwen3-4b", variant="base", params_b=4.0, active_b=4.0, released="2025-04",
            notes="pretrained only; prompted as a plain document"),
    Profile("qwen3-4b-instruct-2507", "Qwen/Qwen3-4B-Instruct-2507", "none", QWEN3_NOTHINK, 65536, 4096, "core",
            family="qwen3-4b", variant="instruct", params_b=4.0, active_b=4.0, released="2025-08",
            notes="card: non-thinking only, no <think> blocks; 262k native context, capped here"),
    Profile("qwen3-4b-thinking-2507", "Qwen/Qwen3-4B-Thinking-2507", "think", QWEN3_THINK, 65536, 16384, "core",
            family="qwen3-4b", variant="think", params_b=4.0, active_b=4.0, released="2025-08",
            notes="thinking-only; the template opens <think> so replies contain only </think>"),
    # OLMo 3 7B: fully open, one base, two tracks: Instruct (DPO -> RLVR) and Think (DPO -> RLVR).
    Profile("olmo-3-7b-base", "allenai/Olmo-3-1025-7B", "plain", OLMO3, 65536, 4096, "core",
            family="olmo3-7b", variant="base", params_b=7.3, active_b=7.3, released="2025-11",
            notes="pretrained only; prompted as a plain document"),
    Profile("olmo-3-7b-instruct-dpo", "allenai/Olmo-3-7B-Instruct-DPO", "none", OLMO3, 65536, 4096, "core",
            family="olmo3-7b", variant="dpo", params_b=7.3, active_b=7.3, released="2025-11"),
    Profile("olmo-3-7b-instruct", "allenai/Olmo-3-7B-Instruct", "none", OLMO3, 65536, 4096, "core",
            family="olmo3-7b", variant="rl", params_b=7.3, active_b=7.3, released="2025-11",
            notes="final Instruct checkpoint (RLVR on top of DPO); template adds a function-calling system prompt"),
    Profile("olmo-3-7b-think-dpo", "allenai/Olmo-3-7B-Think-DPO", "think", OLMO3, 65536, 16384, "core",
            family="olmo3-7b", variant="dpo", params_b=7.3, active_b=7.3, released="2025-11"),
    Profile("olmo-3-7b-think", "allenai/Olmo-3-7B-Think", "think", OLMO3, 65536, 16384, "core",
            family="olmo3-7b", variant="rl", params_b=7.3, active_b=7.3, released="2025-11",
            notes="final Think checkpoint (RLVR on top of DPO); card: temperature 0.6, top_p 0.95, "
                  "max_tokens 32768; training data cutoff Dec 2024"),
    # Llama 3.1 8B: base, Meta's instruct, and DeepSeek's R1 distillation onto the same base.
    Profile("llama-3.1-8b-base", "meta-llama/Llama-3.1-8B", "plain", LLAMA31, 32768, 4096, "core",
            family="llama3.1-8b", variant="base", params_b=8.0, active_b=8.0, released="2024-07",
            notes="pretrained only; prompted as a plain document"),
    Profile("llama-3.1-8b-instruct", "meta-llama/Llama-3.1-8B-Instruct", "none", LLAMA31, 32768, 4096, "core",
            family="llama3.1-8b", variant="instruct", params_b=8.0, active_b=8.0, released="2024-07",
            notes="non-reasoning; released before every task, so no contamination"),
    Profile("r1-distill-llama-8b", "deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "think", R1, 65536, 16384, "core",
            family="llama3.1-8b", variant="distill", params_b=8.0, active_b=8.0, released="2025-01",
            notes="R1 traces distilled onto Llama-3.1-8B (base); card: no system prompt, temperature 0.5-0.7"),
]
BY_KEY = {p.key: p for p in PROFILES}


def get(key):
    if key not in BY_KEY:
        known = ", ".join(sorted(BY_KEY))
        raise SystemExit(f"unknown model {key!r}. Registered: {known}. Add a Profile to src/models.py to run another model.")
    return BY_KEY[key]


def sampling_for(profile, decoding, temperature=None):
    """The sampling settings a run uses. 'greedy' is temperature 0 (smoke tests only)."""
    if decoding == "greedy":
        return {"temperature": 0.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0}
    if decoding != "card":
        raise ValueError(f"unknown DECODING {decoding!r}, expected 'card' or 'greedy'")
    s = dict(profile.sampling)
    if temperature is not None:
        s["temperature"] = temperature
    return s


def card_mismatches(profile, generation_config):
    """Differences between our sampling values and the checkpoint's generation_config.json."""
    out = []
    for k in ("temperature", "top_p", "top_k"):
        if k in generation_config and k in profile.sampling and generation_config[k] != profile.sampling[k]:
            out.append(f"{k}: registry {profile.sampling[k]} vs generation_config {generation_config[k]}")
    return out


# Engines

# Shared model folders on Unity, checked before downloading from the Hub.
LOCAL_HUBS = sorted(glob.glob("/datasets/ai/*/hub")) or ["/datasets/ai/llama3/hub"]
# Chat templates that print today's date (gpt-oss, Llama 3.2+) get this date instead, so a
# prompt is the same on every day it is run.
FIXED_DATE = "2026-10-01"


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


@dataclass
class Request:
    prompt_ids: list
    max_tokens: int  # tokens for this call: the thinking budget, when one applies
    seed: int
    entry_point: str = ""  # only used by the dry engine
    budget: int = 0  # tokens for the whole reply; 0 = max_tokens


@dataclass
class Generation:
    text: str  # the reply as the model wrote it, reasoning included
    token_ids: list
    finish_reason: str  # "stop" or "length"
    seconds: float = 0.0
    extra: dict = field(default_factory=dict)


def clean_tail(text, specials):
    """Drop end-of-turn tokens (e.g. <|im_end|>, <|return|>) left at the end of a reply decoded
    without skipping special tokens. Special tokens are kept while decoding because some
    tokenizers mark <think> as special, and stripping it would merge reasoning into the answer."""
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
        """What the reply really starts with when the template opens it (e.g. DeepSeek-R1 puts
        "<think>" at the end of the prompt, so the reply starts mid-thought)."""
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
        # FlashInfer's top-k/top-p sampler compiles itself on first use and needs nvcc, which
        # Unity's GPU nodes do not have on the path. vLLM's PyTorch sampler needs no compiler.
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        from vllm import LLM, SamplingParams
        from vllm.inputs import TokensPrompt

        self.SamplingParams, self.TokensPrompt = SamplingParams, TokensPrompt
        self.profile, self.sampling = profile, sampling
        self.path = resolve(profile.hf_id)
        print(f"[model] vLLM loading {self.path}", flush=True)
        t0 = time.time()
        self.llm = LLM(
            model=self.path, dtype=profile.dtype, max_model_len=profile.max_model_len,
            seed=config.SEED_BASE, gpu_memory_utilization=0.90, trust_remote_code=False,
        )
        self.tok = self.llm.get_tokenizer()
        self.renderer = Renderer(self.tok, profile)
        self.stop = [benchmark.PLAIN_STOP] if self.renderer.plain else None
        self.specials = list(getattr(self.tok, "all_special_tokens", []) or [])
        print(f"[model] loaded in {time.time() - t0:.0f}s, context {profile.max_model_len}", flush=True)

    def generate(self, requests):
        if not requests:
            return []
        params = [
            self.SamplingParams(
                max_tokens=r.max_tokens, seed=r.seed, stop=self.stop,
                skip_special_tokens=False,  # keep <think> and harmony channel tokens; see clean_tail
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
            gens.append(Generation(clean_tail(c.text, self.specials), list(c.token_ids), c.finish_reason or "stop", per))
        return gens


class HFEngine:
    """transformers generate(), one request at a time, seeded per request."""

    name = "hf"

    def __init__(self, profile, sampling):
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not torch.cuda.is_available():
            sys.exit("CUDA is not available - run this inside a GPU job (or use --dry-run).")
        self.torch, self.profile, self.sampling = torch, profile, sampling
        self.path = resolve(profile.hf_id)
        print(f"[model] transformers loading {self.path} on {torch.cuda.get_device_name(0)}", flush=True)
        self.tok = AutoTokenizer.from_pretrained(self.path)
        dtype = "auto" if profile.dtype == "auto" else getattr(torch, profile.dtype)
        self.model = AutoModelForCausalLM.from_pretrained(self.path, dtype=dtype, device_map="auto").eval()
        self.renderer = Renderer(self.tok, profile)

    def generate(self, requests):
        torch, gens = self.torch, []
        for r in requests:
            torch.manual_seed(r.seed)
            s = self.sampling
            if s["temperature"] > 0:
                kw = dict(do_sample=True, temperature=s["temperature"], top_p=s["top_p"], top_k=s["top_k"] or 0,
                          min_p=s.get("min_p") or None)
            else:
                kw = dict(do_sample=False, temperature=None, top_p=None, top_k=None)
            if self.renderer.plain:
                kw.update(stop_strings=[benchmark.PLAIN_STOP], tokenizer=self.tok)
            ids = torch.tensor([r.prompt_ids], device=self.model.device)
            t0 = time.time()
            with torch.inference_mode():
                out = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                          max_new_tokens=r.max_tokens, pad_token_id=self.tok.eos_token_id, **kw)
            new = out[0, ids.shape[1]:].tolist()
            cfg_eos = getattr(self.model.generation_config, "eos_token_id", None)
            eos = {self.tok.eos_token_id} | set(cfg_eos if isinstance(cfg_eos, (list, tuple)) else [cfg_eos])
            ended = bool(new) and new[-1] in eos
            if ended:
                new = new[:-1]
            text = clean_tail(self.tok.decode(new, skip_special_tokens=False), self.tok.all_special_tokens)
            finish = "stop" if ended or len(new) < r.max_tokens else "length"
            gens.append(Generation(text, new, finish, time.time() - t0))
            torch.cuda.empty_cache()
        return gens


class DryTokenizer:
    """Stands in for a tokenizer with --dry-run: one token per character, no chat template."""

    chat_template = "dry-run"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kw):
        return "".join(f"<{m['role']}>{m['content']}" for m in messages) + "<assistant>"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) % 50000 for c in text]}


class DryEngine:
    """Stands in for the model with --dry-run: submits a function that returns 0."""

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
            if not self.renderer.plain:  # a plain prompt already opens the block, and generation stops at its fence
                text = f"```python\n{text}\n```"
            out.append(Generation(text, [ord(c) for c in text], "stop", 0.0))
        return out


# What the harness writes to end a reply's thinking when THINK_BUDGET runs out (Qwen3's documented phrase).
THINK_CLOSE = {
    "think": "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking "
             "directly now.\n</think>\n\n",
    "harmony": "<|end|><|start|>assistant<|channel|>final<|message|>",
}
THINK_CLOSED = {"think": "</think>", "harmony": "<|channel|>final"}


def thinks(profile):
    return profile.fmt in THINK_CLOSE and profile.chat_kwargs.get("enable_thinking", True)


def generate_replies(engine, requests):
    """engine.generate, plus a second call for replies that used up their first call's tokens while the whole
    reply still has room: a reply that is still thinking gets THINK_CLOSE appended and then writes its answer;
    one that already answered just continues. The inserted ids are part of output_ids, and
    extra["forced_span"] says where they are, so activation replay can tell them from sampled tokens."""
    gens = engine.generate(requests)
    fmt = engine.renderer.profile.fmt
    todo = [i for i, (r, g) in enumerate(zip(requests, gens))
            if g.finish_reason == "length" and (r.budget or r.max_tokens) > r.max_tokens]
    if not todo:
        return gens
    conts, inserts = [], {}
    for i in todo:
        r, g = requests[i], gens[i]
        closed = fmt not in THINK_CLOSED or THINK_CLOSED[fmt] in g.text
        inserts[i] = "" if closed else THINK_CLOSE[fmt]
        ids = engine.tok(inserts[i], add_special_tokens=False)["input_ids"] if inserts[i] else []
        conts.append(Request(r.prompt_ids + g.token_ids + ids, r.budget - len(g.token_ids) - len(ids),
                             (r.seed * 2654435761 + 1) & 0x7FFFFFFF, r.entry_point))
        inserts[i] = (inserts[i], ids)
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


def make_engine(profile, sampling, dry_run=False):
    if dry_run:
        return DryEngine(profile, sampling)
    if config.ENGINE == "vllm":
        return VLLMEngine(profile, sampling)
    if config.ENGINE == "hf":
        return HFEngine(profile, sampling)
    raise ValueError(f"unknown ENGINE {config.ENGINE!r}, expected 'vllm' or 'hf'")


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
