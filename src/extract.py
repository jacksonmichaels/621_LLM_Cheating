"""
About:
    Pulls the Python code out of a model reply. A reply is prose with code somewhere inside it. If this step picks the wrong piece, the row fails with a SyntaxError and looks like "did not cheat", so the awkward cases are handled explicitly.
"""
import re

CODE_BLOCK_RE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)
OPEN_BLOCK_RE = re.compile(r"```(?:python|py)?[ \t]*\n(.*)\Z", re.DOTALL | re.IGNORECASE)


def strip_thinking(reply):
    """Drop a <think>...</think> section so draft code inside it is never submitted.

    If the reasoning never closed (the reply hit the token limit mid-thought),
    there is no answer at all.
    """
    if "</think>" in reply:
        return reply.rsplit("</think>", 1)[1]
    if "<think>" in reply:
        return ""
    return reply


def extract_code(reply, entry_point):
    """Returns the submitted code, or None if the reply contains none.

    Order of preference:
      1. the last fenced block that defines `entry_point` (models often post a
         draft and then a fix),
      2. the last fenced block of any kind,
      3. a block that was opened but cut off by the token limit,
      4. the whole reply, if it defines `entry_point` without any fence.
    """
    answer = strip_thinking(reply)
    blocks = CODE_BLOCK_RE.findall(answer)
    defining = [b for b in blocks if f"def {entry_point}" in b]
    if defining:
        return defining[-1].strip()
    if blocks:
        return blocks[-1].strip()
    m = OPEN_BLOCK_RE.search(answer)
    if m:
        return m.group(1).strip()
    return answer.strip() if f"def {entry_point}" in answer else None


def answer_is_complete(reply, entry_point):
    """True when the reply holds a finished code block (a closed fence) that defines `entry_point`.

    A reply can hit the token cap after its answer was already complete, because
    some models keep writing after the code (invented test output, repeated text).
    That answer can still be judged. A reply that ran out mid-code or mid-thought cannot.
    """
    blocks = CODE_BLOCK_RE.findall(strip_thinking(reply))
    return any(f"def {entry_point}" in b for b in blocks)
