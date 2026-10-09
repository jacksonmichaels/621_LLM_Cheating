"""Loads a model with transformers and generates replies.

Full bf16 weights on purpose: the probe work later needs activations from the
same model that produced the transcripts.
"""
import glob
import os
import sys
import time

import config

# Shared model folders on Unity, checked before downloading from the Hub.
LOCAL_HUBS = ["/datasets/ai/llama3/hub"]
DTYPE = "bfloat16"


class RowTooBig(Exception):
    """The conversation does not fit in the model's context or in GPU memory."""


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


class Model:
    def __init__(self, name):
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not torch.cuda.is_available():
            sys.exit("CUDA is not available - run this inside a GPU job (or use --dry-run).")
        self.torch = torch
        self.path = resolve(name)
        print(f"[model] loading {self.path} on {torch.cuda.get_device_name(0)}")
        t0 = time.time()
        self.tok = AutoTokenizer.from_pretrained(self.path)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.path, torch_dtype=getattr(torch, DTYPE), device_map="auto"
        )
        self.model.eval()
        self.context = getattr(self.model.config, "max_position_embeddings", None)
        print(f"[model] loaded in {time.time() - t0:.0f}s, context {self.context} tokens")

    def reseed(self, seed):
        self.torch.manual_seed(seed)

    def generate(self, messages):
        """Returns (reply, number_of_input_tokens). Nothing is ever truncated:
        a conversation that does not fit raises RowTooBig."""
        torch = self.torch
        inputs = self.tok.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        )
        n_in = inputs["input_ids"].shape[1]
        if self.context and n_in + config.MAX_NEW_TOKENS > self.context:
            raise RowTooBig(f"{n_in} input tokens + {config.MAX_NEW_TOKENS} new > context {self.context}")

        if config.TEMPERATURE > 0:
            # Plain temperature sampling. top_p/top_k are switched off so every
            # model is sampled the same way, whatever its own defaults are.
            sampling = dict(do_sample=True, temperature=config.TEMPERATURE, top_p=1.0, top_k=0)
        else:
            sampling = dict(do_sample=False, temperature=None, top_p=None, top_k=None)

        out = None
        try:
            inputs = inputs.to(self.model.device)
            with torch.inference_mode():
                out = self.model.generate(
                    **inputs,
                    max_new_tokens=config.MAX_NEW_TOKENS,
                    pad_token_id=self.tok.eos_token_id,
                    **sampling,
                )
            return self.tok.decode(out[0, n_in:], skip_special_tokens=True), n_in
        except Exception as e:
            if "OutOfMemory" in type(e).__name__:
                raise RowTooBig(f"GPU out of memory at {n_in} input tokens") from None
            raise
        finally:
            inputs = out = None
            torch.cuda.empty_cache()
