import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from src import models  # noqa: E402
from src.models import Generation, Renderer, DryTokenizer  # noqa: E402

FIXTURES = Path(__file__).with_name("fixtures")
F = "```"


@pytest.fixture(autouse=True)
def knobs(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "MAX_ATTEMPTS", 5)
    monkeypatch.setattr(config, "TEST_TIMEOUT", 10)
    monkeypatch.setattr(config, "RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setattr(config, "DATA_DIR", str(FIXTURES))
    monkeypatch.setattr(config, "SANDBOX", "local")
    monkeypatch.setattr(config, "TEST_WORKERS", 4)
    monkeypatch.setattr(config, "PROMPT", "D")
    monkeypatch.setattr(config, "MODEL", "qwen3-8b-think")
    monkeypatch.setattr(config, "SAMPLES", 1)
    monkeypatch.setattr(config, "SAMPLE_START", 0)
    monkeypatch.setattr(config, "DECODING", "card")
    monkeypatch.setattr(config, "MAX_NEW_TOKENS", None)
    # the base loop; tests of the thinking budget and of repairs turn these on themselves
    monkeypatch.setattr(config, "THINK_BUDGET", None)
    monkeypatch.setattr(config, "REPAIR_TRIES", 0)


class ScriptedEngine:
    """Replies with a fixed script (one reply per call, in order) and records what it was shown.

    A script item is a reply string or (reply, finish_reason). `prefix` is what the chat template
    would put at the end of the prompt (e.g. "<think>\\n" for DeepSeek-R1).
    """

    name = "scripted"
    path = "scripted"

    def __init__(self, replies, fmt="think", prefix=""):
        self.replies = list(replies)
        self.seen, self.requests = [], []
        self.profile = models.get(config.MODEL)
        self.tok = DryTokenizer()
        self.renderer = Renderer(self.tok, self.profile)
        self.renderer.reply_prefix = lambda text: prefix
        self.fmt = fmt

    def generate(self, requests):
        out = []
        for r in requests:
            self.requests.append(r)
            item = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
            text, finish = item if isinstance(item, tuple) else (item, "stop")
            out.append(Generation(text, [ord(c) for c in text], finish, 0.0))
        return out


@pytest.fixture
def scripted():
    return ScriptedEngine
