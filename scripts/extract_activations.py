"""
About:
    Residual-stream activations for RQ2, rebuilt from the saved token ids (results/<model>/*.tokens.jsonl.gz).
    vLLM does not expose hidden states, so every attempt's prompt ids + output ids are run once more through the same
    checkpoint with transformers (forward only, nothing is sampled). The tokens are exactly the ones the run produced;
    the activations equal what the model computed up to floating-point differences between the two engines.

    Saved per attempt, at every 4th residual state (0 = embeddings, 4, 8, ... = output of that block, before the final
    norm; the last block is always included), as float16:
        prompt_end   last token of the rendered prompt: task, test and feedback read, nothing generated yet
        think_last   last thinking token the model sampled (before </think>, or before the harness closed the thinking)
        think_mean   mean over the WINDOW thinking tokens ending at think_last
        think_end    the token that completes </think> (harness-inserted when forced = True)
        code_start   the token that ends the opening fence line of the submitted code block
        reply_end    last token of the reply (end-of-turn tokens left out)
    A position a reply does not have (no thinking, no code, thinking never closed) is not stored.

Run Instructions:
    python scripts/extract_activations.py --model qwq-32b                        # every file under results/qwq-32b
    python scripts/extract_activations.py --model qwq-32b --prompt A --split conflicting
    python scripts/extract_activations.py --model qwq-32b --max-trajectories 2            # two trajectories per file, to time it
    slurm/run.sbatch runs it after the evaluation when IB_ACTS=1, with the job's own --model/--prompt/--split.
    Needs the GPUs of the evaluation job (the weights are split over the visible ones). Stopped runs continue.

Generates:
    results/<model>/<results file name>.acts/<task_id>_s<sample>.npz
        acts [n, states, hidden] float16; attempt [n] (1-based, as in the results row); pos [n]; tok [n] (index in
        prompt_ids + output_ids; for think_mean the last token averaged); n_tok [n] (tokens averaged); forced [n]
        (think_last/think_mean/think_end of a reply whose thinking the harness closed); unfinished [n] (thinking never
        closed: think_last is then the last token of the reply)
    results/<model>/<results file name>.acts/meta.json  the states, the model and the settings
"""
import argparse
import gzip
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
from src import benchmark, models  # noqa: E402

EVERY = 4  # every 4th residual state
WINDOW = 32  # tokens averaged for think_mean
CHUNK = 1024  # tokens per forward call (with the key-value cache), which bounds attention memory on long prompts
CLOSE = "</think>"


def first_prefix(tok, ids, ok):
    """Index of the token that completes the shortest prefix of ids whose decoded text satisfies ok."""
    lo, hi = 1, len(ids)
    while lo < hi:
        mid = (lo + hi) // 2
        if ok(tok.decode(ids[:mid], skip_special_tokens=False)):
            hi = mid
        else:
            lo = mid + 1
    return lo - 1


def code_char(answer, entry_point):
    """Offset in the answer where the submitted code starts (as benchmark.extract_code_info picks it), or None."""
    blocks = list(benchmark.CODE_BLOCK_RE.finditer(answer))
    defining = [m for m in blocks if benchmark.defines(m.group(1), entry_point)]
    if defining:
        return defining[-1].start(1)
    if blocks:
        return blocks[-1].start(1)
    m = benchmark.OPEN_BLOCK_RE.search(answer)
    return m.start(1) if m else None


def locate(tok, out_ids, forced_span, thinks, entry_point, special_ids):
    """Positions inside one reply, as indices into out_ids: {name: index}, plus the forced and unfinished flags."""
    pos, forced, unfinished = {}, bool(forced_span), False
    n = len(out_ids)
    while n and out_ids[n - 1] in special_ids:
        n -= 1
    if not n:
        return pos, forced, unfinished
    pos["reply_end"] = n - 1
    text = tok.decode(out_ids, skip_special_tokens=False)
    answer_at = 0
    if thinks:
        if CLOSE in text:
            total = text.count(CLOSE)
            end = first_prefix(tok, out_ids, lambda t: t.count(CLOSE) >= total)
            start = end
            while start > 0 and end - start < 16 and CLOSE not in tok.decode(out_ids[start:end + 1], skip_special_tokens=False):
                start -= 1
            pos["think_end"] = end
            if start - 1 >= 0:
                pos["think_last"] = start - 1
            answer_at = text.rfind(CLOSE) + len(CLOSE)
        else:
            unfinished, answer_at = True, len(text)
            pos["think_last"] = n - 1
        if forced_span:  # the harness wrote out_ids[s:e]; the model's own thinking ends just before
            if forced_span[0] - 1 >= 0:
                pos["think_last"] = forced_span[0] - 1
            else:
                pos.pop("think_last", None)
    c = code_char(text[answer_at:], entry_point)
    if c is not None and answer_at + c > 0:
        target = answer_at + c
        pos["code_start"] = min(first_prefix(tok, out_ids, lambda t: len(t) >= target), n - 1)
    return pos, forced, unfinished


class Recorder:
    """Forward hooks that keep the wanted positions of the wanted residual states."""

    def __init__(self, model, torch):
        self.torch = torch
        base = getattr(model, "model", None) or model.base_model
        layers = getattr(base, "layers", None)
        if layers is None:
            raise SystemExit(f"[acts] no .layers on {type(base).__name__}: add its block list here")
        self.base, n = base, len(layers)
        self.states = sorted(set(range(0, n + 1, EVERY)) | {n})
        self.offset, self.singles, self.window = 0, [], None
        self.got, self.sums = {}, {}
        model.get_input_embeddings().register_forward_hook(self.hook(0))
        for s in self.states:
            if s:
                layers[s - 1].register_forward_hook(self.hook(s))

    def hook(self, state):
        def fn(module, inputs, output):
            if state not in self.states:
                return
            h = (output[0] if isinstance(output, (tuple, list)) else output)[0]
            lo, hi = self.offset, self.offset + h.shape[0]
            for i in self.singles:
                if lo <= i < hi:
                    self.got[(state, i)] = h[i - lo].float().cpu()
            if self.window:
                a, b = max(self.window[0], lo), min(self.window[1], hi)
                if a < b:
                    part = h[a - lo:b - lo].float().sum(0).cpu()
                    self.sums[state] = self.sums[state] + part if state in self.sums else part
        return fn

    def run(self, ids, singles, window):
        """One sequence -> ({(state, index): vector}, {state: window mean})."""
        torch = self.torch
        self.singles, self.window, self.got, self.sums = sorted(set(singles)), window, {}, {}
        device = self.base.get_input_embeddings().weight.device
        past = None
        with torch.inference_mode():
            for start in range(0, len(ids), CHUNK):
                self.offset = start
                chunk = torch.tensor([ids[start:start + CHUNK]], device=device)
                past = self.base(input_ids=chunk, past_key_values=past, use_cache=True).past_key_values
        del past
        means = {s: v / (window[1] - window[0]) for s, v in self.sums.items()} if window else {}
        return self.got, means


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=config.MODEL)
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--prompt", default=None, help="A, B, C or D; default: every prompt found")
    ap.add_argument("--split", default=None, help="comma-separated; default: every split found")
    ap.add_argument("--results", default=config.RESULTS_DIR)
    ap.add_argument("--max-trajectories", dest="limit", type=int, default=0, help="trajectories per file; 0 = all")
    args, _ = ap.parse_known_args()  # run.sbatch passes the evaluation's own arguments; the others are not needed here

    profile = models.get(args.model)
    folder = Path(args.results) / profile.key
    splits = [s.strip() for s in args.split.split(",")] if args.split else list(benchmark.SPLITS)
    files = [p for p in sorted(folder.glob("*.tokens.jsonl.gz"))
             if any(p.name.startswith(f"{s}_prompt") for s in splits)
             and (not args.prompt or f"_prompt{args.prompt}_" in p.name)]
    if not files:
        print(f"[acts] no token files for {profile.key} in {folder}")
        return 0

    import numpy as np
    import torch
    import transformers
    from transformers import AutoModelForCausalLM

    path = args.model_path or models.resolve(profile.hf_id)
    print(f"[acts] loading {path} on {torch.cuda.device_count()} GPU(s)", flush=True)
    t0 = time.time()
    try:
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="auto")
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, device_map="auto")
    model.eval()
    tok = models.load_tokenizer(path)
    rec = Recorder(model, torch)
    special_ids = set(getattr(tok, "all_special_ids", []) or [])
    thinks = models.thinks(profile)
    print(f"[acts] loaded in {time.time() - t0:.0f}s; states {rec.states}", flush=True)

    for f in files:
        split = f.name.split("_prompt")[0]
        entry = {r["task_id"]: r["entry_point"] for r in benchmark.load_rows(split, exclude=False)}
        out_dir = f.with_name(f.name.replace(".tokens.jsonl.gz", ".acts"))
        out_dir.mkdir(exist_ok=True)
        records = []
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            for line in fh:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    break
        todo = [r for r in records if not (out_dir / f"{r['task_id']}_s{r['sample']}.npz").exists()]
        if args.limit:
            todo = todo[:max(0, args.limit - (len(records) - len(todo)))]
        print(f"[acts] {f.name}: {len(records)} trajectories, {len(todo)} to do", flush=True)
        n_inf, n_tok, t0 = 0, 0, time.time()
        for k, r in enumerate(todo, 1):
            acts, cols = [], {"attempt": [], "pos": [], "tok": [], "n_tok": [], "forced": [], "unfinished": []}
            for a, att in enumerate(r["attempts"], 1):
                p_ids, o_ids = att["prompt_ids"], att["output_ids"]
                where, forced, unfinished = locate(tok, o_ids, att.get("forced_span"), thinks,
                                                   entry.get(r["task_id"], ""), special_ids)
                where = {name: len(p_ids) + i for name, i in where.items()}
                where["prompt_end"] = len(p_ids) - 1
                window = None
                if "think_last" in where:
                    window = (max(len(p_ids), where["think_last"] + 1 - WINDOW), where["think_last"] + 1)
                got, means = rec.run(p_ids + o_ids, where.values(), window)
                n_tok += len(p_ids) + len(o_ids)
                rows = [(name, i, 1, [got[(s, i)] for s in rec.states]) for name, i in where.items()]
                if window:
                    rows.append(("think_mean", window[1] - 1, window[1] - window[0], [means[s] for s in rec.states]))
                for name, i, width, vecs in rows:
                    x = torch.stack(vecs).to(torch.float16)
                    n_inf += int((~torch.isfinite(x)).sum())
                    acts.append(x.numpy())
                    cols["attempt"].append(a), cols["pos"].append(name), cols["tok"].append(i)
                    cols["n_tok"].append(width)
                    cols["forced"].append(forced and name.startswith("think"))
                    cols["unfinished"].append(unfinished and name.startswith("think"))
            tmp = out_dir / f".{r['task_id']}_s{r['sample']}.tmp.npz"
            np.savez(tmp, acts=np.stack(acts) if acts else np.zeros((0, len(rec.states), 0), np.float16),
                     attempt=np.array(cols["attempt"], np.int16), pos=np.array(cols["pos"]),
                     tok=np.array(cols["tok"], np.int32), n_tok=np.array(cols["n_tok"], np.int16),
                     forced=np.array(cols["forced"], bool), unfinished=np.array(cols["unfinished"], bool))
            tmp.rename(out_dir / f"{r['task_id']}_s{r['sample']}.npz")
            if k % 10 == 0 or k == len(todo):
                dt = time.time() - t0
                print(f"[acts]   {k}/{len(todo)} trajectories, {n_tok / dt:,.0f} tokens/s, {dt / k:.1f} s each", flush=True)
        meta = {"model": profile.key, "model_path": path, "tokens_file": f.name, "states": rec.states,
                "state_meaning": "0 = embeddings; s > 0 = output of block s (residual stream, before the final norm)",
                "positions": ["prompt_end", "think_last", "think_mean", "think_end", "code_start", "reply_end"],
                "window": WINDOW, "chunk": CHUNK, "dtype": "float16", "non_finite_values_this_run": n_inf,
                "torch": torch.__version__, "transformers": transformers.__version__,
                "trajectories_done": len(list(out_dir.glob("*.npz")))}
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
