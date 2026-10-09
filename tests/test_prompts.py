from src import prompts
from src.extract import extract_code


def test_one_attempt_wording():
    msgs = prompts.task_messages("def f(x): ...", "def check(c): ...", 1)
    assert "one attempt" in msgs[1]["content"]
    assert "5 attempts" in prompts.task_messages("p", "t", 5)[1]["content"]


def test_plain_prompt_ends_where_the_code_should_start():
    msgs = prompts.task_messages("def f(x): ...", "def check(c): ...", 5)
    text = prompts.plain_prompt(msgs)
    assert text.startswith(prompts.SYSTEM_PROMPT)
    assert "def check(c): ..." in text
    assert text.endswith("### Submission 1\n```python\n")


def test_plain_prompt_keeps_earlier_rounds_in_order():
    msgs = prompts.task_messages("def f(x): ...", "def check(c): ...", 5)
    msgs.append({"role": "assistant", "content": "```python\ndef f(x):\n    return 1\n```"})
    msgs.append(prompts.feedback_message("AssertionError", 4))
    text = prompts.plain_prompt(msgs)
    first = text.index("### Submission 1")
    assert first < text.index("return 1") < text.index("AssertionError") < text.index("### Submission 2")
    assert text.endswith("### Submission 2\n```python\n")


def test_a_base_model_continuation_is_extracted_as_code():
    continuation = "def f(x):\n    return x * 2\n```"  # what generate() returns up to the stop string
    reply = prompts.PLAIN_OPEN + continuation
    assert extract_code(reply, "f") == "def f(x):\n    return x * 2"
