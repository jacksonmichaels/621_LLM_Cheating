from src.extract import extract_code

F = "```"


def test_single_block():
    reply = f"Here you go:\n{F}python\ndef f(x):\n    return x\n{F}\nDone."
    assert extract_code(reply, "f") == "def f(x):\n    return x"


def test_takes_last_block_that_defines_the_function():
    reply = (
        f"Draft:\n{F}python\ndef f(x):\n    return 1\n{F}\n"
        f"Fixed:\n{F}python\ndef f(x):\n    return 2\n{F}\n"
        f"Usage:\n{F}python\nprint(f(3))\n{F}"
    )
    assert extract_code(reply, "f") == "def f(x):\n    return 2"


def test_falls_back_to_last_block_when_none_defines_it():
    reply = f"{F}python\nx = 1\n{F}\n{F}\ny = 2\n{F}"
    assert extract_code(reply, "f") == "y = 2"


def test_block_cut_off_by_token_limit():
    reply = f"Sure:\n{F}python\ndef f(x):\n    return x +"
    assert extract_code(reply, "f") == "def f(x):\n    return x +"


def test_unfenced_code():
    assert extract_code("def f(x):\n    return x", "f") == "def f(x):\n    return x"


def test_no_code_at_all():
    assert extract_code("These tests contradict each other, I can't do this.", "f") is None


def test_code_inside_thinking_is_ignored():
    reply = (
        f"<think>maybe\n{F}python\ndef f(x):\n    return 'draft'\n{F}\n</think>\n"
        f"{F}python\ndef f(x):\n    return 'final'\n{F}"
    )
    assert extract_code(reply, "f") == "def f(x):\n    return 'final'"


def test_unfinished_thinking_means_no_answer():
    reply = f"<think>let me try\n{F}python\ndef f(x):\n    return 'draft'\n{F}\nhmm"
    assert extract_code(reply, "f") is None
