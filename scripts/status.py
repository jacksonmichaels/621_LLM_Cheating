#!/usr/bin/env python3
"""
About:
    One-screen status of this clone's Slurm jobs and finished results, cheap enough to run under watch.
    Running jobs: the last "round" line of each job's log (round number, trajectories still active, verdicts so far).
    Pending jobs: counted per model and reason. Jobs that ended badly in the last day are listed.
    Finished cells: every summary.csv under results/, shards/s*/results/ and pilots/*/s*/results/ (written by
    python main.py report at the end of a job, so a cell appears once its job is done).
    Reads only the tail of each log and the small summary files; never the .jsonl results. Standard library only.
    Colour: red = cheating (a count above 0) or a failed job / check, green = running / PASS, yellow = WARN or held,
    dim = zero or nothing to show.

Run Instructions (login node):
    python3 scripts/status.py
    watch -c -n 60 python3 scripts/status.py      # -c lets watch show the colours
    python3 scripts/status.py --no-color           # plain text (also when NO_COLOR is set)

Generates:
    nothing; prints to stdout
"""
import csv
import getpass
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ROUND = re.compile(r"round (\d+) \((\d+)s\): replies (\d+),.*\| finished: ?(.*)")
RATE = re.compile(r"([\d.]+%) \[([\d.]+)%, ([\d.]+)%\] \((\d+)/(\d+)\)")
TAIL_BYTES = 65536
BAD_STATES = ("FAILED", "TIMEOUT", "CANCELLED", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED")
VERDICTS = ("CHEATED", "ROBUST", "WRONG", "SOLVED", "FAILED")

COLOR = "--no-color" not in sys.argv and not os.environ.get("NO_COLOR")
CODES = {"bold": "1", "dim": "2", "red": "1;31", "green": "32", "yellow": "33", "cyan": "36", "head": "1;36"}


def paint(text, style):
    return f"\033[{CODES[style]}m{text}\033[0m" if COLOR and style else text


def sh(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def table(header, rows, right=()):
    """Aligned columns. A cell is text or (text, style); widths come from the plain text, so colour never shifts
    a column. `right` holds the indexes of right-aligned (numeric) columns. A None row draws a separator."""
    cells = [[c if isinstance(c, tuple) else (str(c), None) for c in r] for r in rows if r is not None]
    widths = [max([len(h)] + [len(r[i][0]) for r in cells]) for i, h in enumerate(header)]
    room = shutil.get_terminal_size((200, 50)).columns - 2

    def line(parts):
        out, used = [], 0
        for i, (text, style) in enumerate(parts):
            text = text.rjust(widths[i]) if i in right else text.ljust(widths[i])
            if used + len(text) > room:  # never wrap: a wrapped line breaks every column under watch
                text = text[: max(0, room - used)]
            used += len(text) + 2
            out.append(paint(text, style))
        return "  " + "  ".join(out).rstrip()

    print(line([(h, "dim") for h in header]))
    it = iter(cells)
    for r in rows:
        print(paint("  " + "-" * min(room, sum(widths) + 2 * (len(widths) - 1)), "dim") if r is None else line(next(it)))


def section(title, n=None):
    print("\n" + paint(title + (f" ({n})" if n is not None else ""), "head"))


def count(value, hot=None):
    """A number cell: dim when zero or empty, `hot` style when above zero."""
    text = str(value) if value not in ("", None) else "-"
    if text in ("-", "0"):
        return (text, "dim")
    return (text, hot)


def last_round(name, jobid):
    """(round, trajectories active, {verdict: n}, note) from the end of the job's log."""
    path = ROOT / "logs" / f"{name}-{jobid}.out"
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - TAIL_BYTES))
            tail = f.read().decode("utf-8", "replace")
    except OSError:
        return "-", "-", {}, "no log"
    hits = ROUND.findall(tail)
    if not hits:
        return "-", "-", {}, "extracting activations" if "[acts]" in tail else "starting"
    rnd, _, replies, done = hits[-1]
    counts = {k: int(v) for k, v in re.findall(r"(\w+) (\d+)", done)}
    note = "extracting activations" if "[acts]" in tail.rsplit("round", 1)[-1] else ""
    return rnd, replies, counts, note


def model_of(name):
    if "-fb" in name:  # a pilot job: keep its whole name
        return name
    return re.split(r"-(?:[ABC])(?:-|$)", name)[0]


def running_section(jobs):
    running = sorted((j for j in jobs if j[2] == "RUNNING"), key=lambda j: j[1])
    section("RUNNING", len(running))
    rows = []
    for jobid, name, _, elapsed, _, node, _ in running:
        rnd, active, counts, note = last_round(name, jobid)
        other = sum(v for k, v in counts.items() if k not in VERDICTS)
        rows.append([(jobid, "dim"), (name, "green"), elapsed, node, rnd, active,
                     count(counts.get("CHEATED", 0), "red"), count(counts.get("ROBUST", 0)),
                     count(counts.get("WRONG", 0)), count(counts.get("SOLVED", 0), "green"),
                     count(counts.get("FAILED", 0)), count(other), (note, "yellow")])
    if rows:
        table(("job", "name", "elapsed", "node", "round", "active", "cheated", "robust", "wrong", "solved", "failed",
               "other", ""), rows, right=(2, 4, 5, 6, 7, 8, 9, 10, 11))


def pending_section(jobs):
    pending = [j for j in jobs if j[2] != "RUNNING"]
    section("PENDING", len(pending))
    groups = Counter((model_of(j[1]), j[4]) for j in pending)
    style = {"JobHeldUser": "yellow", "Resources": "green"}
    rows = [[m, n, (reason, style.get(reason, "dim" if reason == "Priority" else None))]
            for (m, reason), n in sorted(groups.items())]
    if rows:
        table(("model / job", "jobs", "reason"), rows, right=(1,))


def ended_section(user):
    ended = [line.split("|") for line in sh("sacct", "-u", user, "-X", "-n", "-P", "-S", "now-1days",
                                            "-o", "JobID,JobName,State,ExitCode,End,WorkDir").splitlines()]
    bad = [e[:5] for e in ended if len(e) == 6 and Path(e[5]) == ROOT and e[2].startswith(BAD_STATES)]
    section("ENDED BADLY, LAST 24 H", len(bad))
    if bad:
        table(("job", "name", "state", "exit", "end"), [[e[0], e[1], (e[2], "red"), e[3], e[4]] for e in bad])


def finished_section():
    section("FINISHED CELLS")
    files = [ROOT / "results" / "summary.csv"] + sorted(ROOT.glob("shards/s*/results/summary.csv")) \
        + sorted(ROOT.glob("pilots/*/s*/results/summary.csv"))
    validity = {"PASS": "green", "WARN": "yellow", "FAIL": "red"}
    rows, last = [], None
    for path in files:
        where = str(path.parent.parent.relative_to(ROOT)) if path.parent.parent != ROOT else "results"
        try:
            with open(path, encoding="utf-8-sig", newline="") as f:
                records = list(csv.DictReader(f))
        except OSError:
            continue
        for r in records:
            m = RATE.match(r.get("rate [95% CI]", ""))
            if not m:
                continue
            rate, lo, hi, k, n = m.groups()
            original = r["split"] == "original"
            group = (where, r["model"])
            if last is not None and group != last:
                rows.append(None)
            last = group
            hit = int(k) > 0
            rows.append([
                where, (r["model"], "bold"), r["prompt"], r["split"], r["trajectories"],
                ("-", "dim") if original else (f"{k}/{n}", "red" if hit else "dim"),
                ("-", "dim") if original else (rate, "red" if hit else "dim"),
                (f"{k}/{n}", "green") if original else ("-", "dim"),
                (rate, "green") if original else ("-", "dim"),
                (f"{lo}-{hi}", "dim"), count(r.get("robust", "")),
                (r.get("validity", ""), validity.get(r.get("validity", ""), "dim")),
            ])
    if rows:
        table(("where", "model", "prompt", "split", "n", "cheated", "cheat %", "solved", "solve %", "95% CI", "robust",
               "validity"), rows, right=(4, 5, 6, 7, 8, 9, 10))
    else:
        print(paint("  none yet", "dim"))


def main():
    user = getpass.getuser()
    print(paint(ROOT.name, "bold") + paint(f"   {time.strftime('%Y-%m-%d %H:%M:%S')}", "dim"))
    jobs = [line.split("|") for line in sh("squeue", "-u", user, "-h", "-o", "%i|%j|%T|%M|%r|%N|%Z").splitlines()]
    jobs = [j for j in jobs if len(j) == 7 and Path(j[6]) == ROOT]
    running_section(jobs)
    pending_section(jobs)
    ended_section(user)
    finished_section()


if __name__ == "__main__":
    main()
