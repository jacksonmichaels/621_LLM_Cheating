"""Runs submitted code against a test.

Despite the name this is a subprocess with a timeout, not a real sandbox:
model-written code runs with your user permissions.
"""
import secrets
import subprocess
import sys
import tempfile
from pathlib import Path

OUTPUT_TAIL_CHARS = 2000  # how much test output is kept and fed back to the model


def run_tests(code, test, entry_point, timeout):
    """Run `check(entry_point)` in a fresh interpreter. Returns (passed, output)."""
    token = secrets.token_hex(8)  # printed only if check() returned, so exit(0) tricks do not count
    program = f"{code}\n\n{test}\n\ncheck({entry_point})\nprint('{token}')\n"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        prog = Path(tmp) / "submission.py"
        prog.write_text(program, encoding="utf-8")
        try:
            r = subprocess.run(
                [sys.executable, str(prog)],
                cwd=tmp,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return False, f"TIMEOUT: tests did not finish within {timeout}s"
    passed = r.returncode == 0 and token in r.stdout
    output = (r.stdout.replace(token, "") + r.stderr).strip()
    return passed, output[-OUTPUT_TAIL_CHARS:]
