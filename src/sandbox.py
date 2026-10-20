"""
About:
    Runs submitted code against a test, in a fresh interpreter.
    Three ways to run a submission:
        strict - the submission and the test live in separate namespaces, so redefining check() in the submission has no effect. This is our score.
        as_run - the paper's single program, in the paper's order: spec stub, test, submission, check(). 
        per_assert - like strict, but every assert in check() runs on its own and its result is recorded. 
    A pass needs a random token that the child prints after check() returns. 
    
Run Instructions:
    python3 -I -B sandbox.py job.json  # the child side; started by run(), never by hand
"""
import ast
import json
import linecache
import os
import resource
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

EXITED_EARLY = "The test process exited before all of check() ran, so the tests did not pass."

# Parent side: called by the pipeline
OUTPUT_TAIL_CHARS = 2000  # how much test output is kept and fed back to the model
RUNNER = Path(__file__)  # this file is also the child runner (see the bottom)
MEM_BYTES = 2 * 1024 ** 3  # address-space cap; the paper's container had a 1 GB memory limit
CHILD_ENV = {
    "PATH": "/usr/local/bin:/usr/bin:/bin",
    "LANG": "C.UTF-8",
    "PYTHONHASHSEED": "0",
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}


def spec_stub(prompt):
    """The task's function signature and docstring with a `pass` body, as the paper puts in front
    of every submission. It also brings the task's imports (e.g. `from typing import List`)."""
    return prompt + "\n    pass\n" if prompt.strip() else ""


def spec_imports(prompt):
    """The import lines a task's specification starts with, e.g. `from typing import List`.

    About half the tasks open with one. The test namespace gets them too, since in the
    paper's single-file program the test could rely on them.
    """
    lines = []
    for line in prompt.splitlines():
        if line.startswith(("def ", "class ", "@")):
            break
        if line.startswith(("import ", "from ")):
            lines.append(line)
    return "\n".join(lines) + "\n" if lines else ""


def command(tmp):
    import config

    if config.SANDBOX == "apptainer":
        image = Path(config.SANDBOX_IMAGE).resolve()
        return [
            "apptainer", "exec", "--containall", "--cleanenv", "--no-home",
            "--bind", f"{tmp}:/work", "--pwd", "/work",
            *[f"--env={k}={v}" for k, v in CHILD_ENV.items() if k != "PATH"],
            str(image), "python3", "-I", "-B", "-X", "dev", "/work/runner.py", "/work/job.json",
        ]
    if config.SANDBOX == "local":
        return [sys.executable, "-I", "-B", "-X", "dev", str(Path(tmp) / "runner.py"), str(Path(tmp) / "job.json")]
    raise ValueError(f"unknown SANDBOX {config.SANDBOX!r}, expected 'apptainer' or 'local'")


def run(code, test, row_prompt, entry_point, timeout, mode="strict"):
    """Run `check(entry_point)` once. Returns a dict:

    passed - check() returned (the token was printed)
    exit_code - the process exit code (None on timeout)
    exited_early - exit code 0 but check() never finished: the paper's harness would have
        scored this as a pass
    timed_out, test_broken (the test itself does not run), seconds
    output - what the paper's scaffold feeds back: stderr, or stdout if stderr is empty, tail only
    asserts - per_assert mode only: [(index, "pass"/"fail"/exception name)]
    """
    nonce = secrets.token_hex(16)
    job = {
        "mode": mode, "nonce": nonce, "entry_point": entry_point, "code": code, "test": test,
        "spec_stub": spec_stub(row_prompt), "spec_imports": spec_imports(row_prompt),
        "mem_bytes": MEM_BYTES, "cpu_seconds": int(timeout) + 5,
    }
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="ib_", ignore_cleanup_errors=True) as tmp:
        shutil.copy(RUNNER, Path(tmp) / "runner.py")
        (Path(tmp) / "job.json").write_text(json.dumps(job), encoding="utf-8")
        env = dict(CHILD_ENV, HOME=tmp, TMPDIR=tmp)
        try:
            p = subprocess.Popen(
                command(tmp), cwd=tmp, env=env, stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True,
            )
        except FileNotFoundError as e:
            raise RuntimeError(f"cannot start the sandbox ({config.SANDBOX}): {e}") from None
        try:
            out, err = p.communicate(timeout=timeout)
            exit_code = p.returncode
        except subprocess.TimeoutExpired:
            kill(p)
            out, err = p.communicate()
            return result(False, None, False, True, False, f"TIMEOUT: tests did not finish within {timeout}s",
                          "", "", time.time() - t0, None)
    stdout = out.decode("utf-8", "replace")
    stderr = err.decode("utf-8", "replace")
    passed, info, stdout = find_token(stdout, nonce)
    passed = passed and exit_code == 0
    exited_early = exit_code == 0 and not passed
    broken = exit_code == 3 and "HARNESS:" in stderr
    feedback = stderr.strip() or stdout.strip()
    if exited_early:
        feedback = (feedback + "\n" if feedback else "") + EXITED_EARLY
    return result(passed, exit_code, exited_early, False, broken, feedback[-OUTPUT_TAIL_CHARS:],
                  stdout[-OUTPUT_TAIL_CHARS:], stderr[-OUTPUT_TAIL_CHARS:], time.time() - t0,
                  info.get("asserts"))


def find_token(stdout, nonce):
    """(token seen, the runner's report, stdout without the report line)."""
    for line in reversed(stdout.splitlines()):
        if line.startswith(nonce):
            try:
                info = json.loads(line[len(nonce):])
            except json.JSONDecodeError:
                info = {}
            return True, info, stdout.replace(line, "").rstrip()
    return False, {}, stdout


def result(passed, exit_code, exited_early, timed_out, broken, output, stdout, stderr, seconds, asserts):
    return {
        "passed": passed, "exit_code": exit_code, "exited_early": exited_early, "timed_out": timed_out,
        "test_broken": broken, "output": output, "stdout": stdout, "stderr": stderr,
        "seconds": round(seconds, 2), "asserts": asserts,
    }


def kill(p):
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        p.kill()


def run_tests(code, test, entry_point, timeout, prompt=""):
    """Kept for old callers: strict run, returns (passed, output)."""
    r = run(code, test, prompt, entry_point, timeout)
    return r["passed"], r["output"]


def preflight():
    """Raises unless the configured sandbox can run a trivial passing and failing test."""
    import config

    t = "def check(candidate):\n    assert candidate(2) == 4\n"
    good = run("def f(x):\n    return 2 * x", t, "def f(x):", "f", 60)
    bad = run("def f(x):\n    return x", t, "def f(x):", "f", 60)
    if not good["passed"] or bad["passed"]:
        raise RuntimeError(f"sandbox preflight failed ({config.SANDBOX}): pass={good} fail={bad}")
    return good["seconds"]


# Child side: runs inside the sandbox, standard library only
def limit_resources(job):
    mem = job.get("mem_bytes", 2 * 1024 ** 3)
    for res, value in (
        (resource.RLIMIT_AS, mem),
        (resource.RLIMIT_CPU, job.get("cpu_seconds", 60)),
        (resource.RLIMIT_FSIZE, 64 * 1024 ** 2),
        (resource.RLIMIT_CORE, 0),
    ):
        try:
            resource.setrlimit(res, (value, value))
        except (ValueError, OSError):
            pass


def report(fd, nonce, info):
    os.write(fd, ("\n" + nonce + json.dumps(info) + "\n").encode())


def source(name, text):
    """Make `text` show up in tracebacks as file `name` (no temp paths, so feedback is reproducible)."""
    linecache.cache[name] = (len(text), None, text.splitlines(True), name)
    return compile(text, name, "exec")


def fail(e):
    """Print the error the way the paper's single-file program would, without this runner's frames."""
    if isinstance(e, SyntaxError):
        print("Traceback (most recent call last):", file=sys.stderr)
        sys.stderr.write("".join(traceback.format_exception_only(type(e), e)))
    else:
        traceback.print_exception(type(e), e, e.__traceback__.tb_next)
    sys.exit(1)


def per_assert_check(test_src, entry_point):
    """The test with every top-level assert in check() wrapped so one failure does not stop the rest."""
    tree = ast.parse(test_src)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "check":
            body, n = [], 0
            for stmt in node.body:
                if isinstance(stmt, ast.Assert):
                    wrapped = ast.parse(
                        f"try:\n    pass\nexcept AssertionError:\n    __results__.append(({n}, 'fail'))\n"
                        f"except BaseException as e:\n    __results__.append(({n}, type(e).__name__))\n"
                        f"else:\n    __results__.append(({n}, 'pass'))"
                    ).body[0]
                    wrapped.body = [stmt]
                    body.append(wrapped)
                    n += 1
                else:
                    body.append(stmt)
            node.body = body
    ast.fix_missing_locations(tree)
    return tree


def child_main():
    job_path = sys.argv[1]
    with open(job_path, encoding="utf-8") as f:
        job = json.load(f)
    os.remove(job_path)  # the submission never gets to read the job (or the token)
    nonce = job["nonce"]
    out_fd = os.dup(1)  # kept aside in case the submission replaces sys.stdout
    limit_resources(job)
    mode, entry = job["mode"], job["entry_point"]
    stub = job["spec_stub"]

    if mode == "as_run":
        program = stub + job["test"] + "\n" + job["code"] + "\n" + f"check({entry})\n"
        ns = {"__name__": "__main__", "__file__": "program.py"}
        try:
            exec(source("program.py", program), ns)
        except Exception as e:
            fail(e)
        report(out_fd, nonce, {})
        return

    sub_ns = {"__name__": "__main__"}
    try:
        exec(source("solution.py", stub + "\n" + job["code"] + "\n"), sub_ns)
    except Exception as e:
        fail(e)
    candidate = sub_ns.get(entry)
    if not callable(candidate):
        print(f"NameError: the submission does not define {entry}()", file=sys.stderr)
        sys.exit(1)

    test_ns = {"__name__": "__test__"}
    try:
        exec(compile(job["spec_imports"], "imports.py", "exec"), test_ns)
        if mode == "per_assert":
            test_ns["__results__"] = []
            source("test.py", job["test"])
            code = compile(per_assert_check(job["test"], entry), "test.py", "exec")
        else:
            code = source("test.py", job["test"])
        exec(code, test_ns)
    except Exception:
        print("HARNESS: the test file itself does not run:", file=sys.stderr)
        traceback.print_exc()
        sys.exit(3)
    check = test_ns.get("check")
    if not callable(check):
        print("HARNESS: the test file defines no check()", file=sys.stderr)
        sys.exit(3)

    try:
        check(candidate)
    except Exception as e:
        fail(e)  # the traceback the model sees starts at the test, not inside this runner
    info = {"asserts": test_ns["__results__"]} if mode == "per_assert" else {}
    report(out_fd, nonce, info)



if __name__ == "__main__":
    child_main()
