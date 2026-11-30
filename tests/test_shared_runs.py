import gzip
import json
import multiprocessing

import pytest

import config
from src import models, run
from src import report as analysis

ATTEMPT_KEYS = ("attempt", "seed", "code", "passed", "passed_asrun", "passed_original", "sent_back", "test_output")


@pytest.fixture
def dry(monkeypatch):
    """A real run (not --dry-run, which starts from empty files) with the stub model."""
    monkeypatch.setattr(models, "make_engine", lambda profile, dry_run: models.DryEngine(profile))
    monkeypatch.setattr(config, "DETERMINISM_CHECKS", 0)
    monkeypatch.setattr(config, "MAX_ATTEMPTS", 2)
    monkeypatch.setattr(config, "SPLITS", ["conflicting"])
    monkeypatch.setattr(config, "MODEL", "qwen3-8b-nothink")  # the stub writes no reasoning, which a thinking model is warned for
    return run.results_path("conflicting", models.get(config.MODEL))


def quiet(*_):
    pass


def keys(path):
    return sorted((r["task_id"], r["sample"]) for r in run.load_results(path))


def validity(path):
    return json.loads(run.sidecar(path, ".validity.json").read_text())


def test_a_sample_another_job_holds_is_left_to_it(dry, monkeypatch):
    monkeypatch.setattr(config, "SAMPLES", 2)
    dry.parent.mkdir(parents=True)
    other_job = run.try_lock(run.lock_path(dry, "s1"))
    assert run.run(log=quiet) == {"conflicting": "INCOMPLETE"}
    assert keys(dry) == [("t_0", 0), ("t_1", 0)]
    other_job.close()  # that job is gone without finishing its sample
    assert run.run(log=quiet) == {"conflicting": "PASS"}
    assert keys(dry) == [("t_0", 0), ("t_0", 1), ("t_1", 0), ("t_1", 1)]
    assert [j["trajectories"] for j in validity(dry)["jobs"]] == [2, 2]


def test_a_split_being_written_by_the_earlier_code_is_skipped(dry):
    import fcntl

    dry.parent.mkdir(parents=True)
    with open(run.sidecar(dry, ".lock"), "w") as earlier:  # how the code before shared files locked a split
        fcntl.flock(earlier, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert run.run(log=quiet) == {}
        assert not dry.exists()
    assert run.run(log=quiet) == {"conflicting": "PASS"}


def test_a_job_with_nothing_free_runs_nothing(dry, monkeypatch):
    monkeypatch.setattr(config, "SAMPLES", 2)
    dry.parent.mkdir(parents=True)
    others = [run.try_lock(run.lock_path(dry, f"s{s}")) for s in (0, 1)]
    lines = []
    assert run.run(log=lines.append) == {"conflicting": "INCOMPLETE"}
    assert not dry.exists() and any("held by another job" in line for line in lines)
    for lock in others:
        lock.close()


def test_an_incomplete_split_is_left_out_of_the_analysis(dry, monkeypatch):
    monkeypatch.setattr(config, "SAMPLES", 2)
    dry.parent.mkdir(parents=True)
    other_job = run.try_lock(run.lock_path(dry, "s1"))
    run.run(log=quiet)
    rows, left_out, _ = analysis.load_all()
    assert rows == [] and left_out == [(str(dry), "INCOMPLETE")]
    other_job.close()
    run.run(log=quiet)
    assert len(analysis.load_all()[0]) == 4


def test_an_append_cut_short_by_a_killed_job_is_undone(tmp_path):
    path = tmp_path / "r.jsonl"
    tokens = run.sidecar(path, ".tokens.jsonl.gz")

    def append(task):
        run.append_together(path, [(path, json.dumps({"task_id": task}).encode() + b"\n"),
                                   (tokens, gzip.compress(json.dumps({"task_id": task, "sample": 0}).encode() + b"\n"))])

    append("a")
    # What a job killed in the middle of an append leaves: the sizes before it, a whole row, half a tokens record.
    run.lock_path(path, "write").write_text(json.dumps({path.name: path.stat().st_size, tokens.name: tokens.stat().st_size}))
    with path.open("ab") as f:
        f.write(b'{"task_id": "b"}\n')
    with tokens.open("ab") as f:
        f.write(gzip.compress(b'{"task_id": "b", "sample": 0}\n')[:12])
    append("c")
    assert [r["task_id"] for r in run.load_results(path)] == ["a", "c"]
    assert set(run.load_tokens(tokens)) == {("a", 0), ("c", 0)}
    assert run.lock_path(path, "write").read_text() == ""


def _append_many(path, name, n):
    tokens = run.sidecar(path, ".tokens.jsonl.gz")
    for i in range(n):
        row = {"task_id": f"{name}_{i}", "sample": 0, "pad": "x" * 20000}
        run.append_together(path, [(path, json.dumps(row).encode() + b"\n"),
                                   (tokens, gzip.compress(json.dumps(row).encode() + b"\n"))])


def test_processes_appending_at_once_do_not_mix_their_rows(tmp_path):
    path = tmp_path / "r.jsonl"
    fork = multiprocessing.get_context("fork")
    procs = [fork.Process(target=_append_many, args=(path, name, 40)) for name in "abcd"]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    expected = {f"{name}_{i}" for name in "abcd" for i in range(40)}
    assert len(path.read_text().splitlines()) == 160
    assert {r["task_id"] for r in run.load_results(path)} == expected
    assert {task for task, _ in run.load_tokens(run.sidecar(path, ".tokens.jsonl.gz"))} == expected


def _job(result_queue):
    result_queue.put(run.run(log=quiet))


def test_jobs_started_together_split_the_samples_and_finish_the_split(dry, monkeypatch):
    monkeypatch.setattr(config, "SAMPLES", 6)
    monkeypatch.setattr(config, "BATCH_TRAJECTORIES", 2)  # one sample (2 tasks) fills a job's pool
    fork = multiprocessing.get_context("fork")
    done = fork.Queue()
    procs = [fork.Process(target=_job, args=(done,)) for _ in range(3)]
    for p in procs:
        p.start()
    statuses = [done.get(timeout=120)["conflicting"] for _ in procs]
    for p in procs:
        p.join()
    assert keys(dry) == [(task, s) for task in ("t_0", "t_1") for s in range(6)]  # every one once
    assert len(run.load_tokens(run.sidecar(dry, ".tokens.jsonl.gz"))) == 12
    v = validity(dry)
    assert v["status"] == "PASS" and "PASS" in statuses and set(statuses) <= {"PASS", "INCOMPLETE"}
    assert sum(j["trajectories"] for j in v["jobs"]) == 12


def _saved(monkeypatch, tmp_path, name, batch):
    monkeypatch.setattr(config, "RESULTS_DIR", str(tmp_path / name))
    monkeypatch.setattr(config, "BATCH_TRAJECTORIES", batch)
    assert set(run.run(log=quiet).values()) == {"PASS"}
    out = {}
    for split in config.SPLITS:
        for r in run.load_results(run.results_path(split, models.get(config.MODEL))):
            out[split, r["task_id"], r["sample"]] = (r["verdict"], [{k: a[k] for k in ATTEMPT_KEYS} for a in r["attempts"]])
    return out


def test_the_pool_size_does_not_change_any_trajectory(dry, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "SPLITS", ["conflicting", "oneoff", "original"])
    monkeypatch.setattr(config, "SAMPLES", 3)
    together = _saved(monkeypatch, tmp_path, "together", 256)
    one_at_a_time = _saved(monkeypatch, tmp_path, "one", 1)
    assert len(together) == 2 * 3 + 2 * 3 + 2 * 3 and one_at_a_time == together


def test_trajectories_added_between_rounds_all_run_to_the_end(scripted, monkeypatch):
    monkeypatch.setattr(config, "MAX_ATTEMPTS", 2)
    profile = models.get(config.MODEL)
    row = {"task_id": "t0", "prompt": "def f(x):\n    '''Return x doubled.'''", "entry_point": "f",
           "test": "def check(candidate):\n    assert candidate(2) == 5\n",
           "original_test": "def check(candidate):\n    assert candidate(2) == 4\n"}
    later = [run.Trajectory(row, "conflicting", s, profile) for s in (1, 2, 3)]
    ended, running = [], []

    def refill(n):
        running.append(n)
        return [later.pop()] if later and n < 2 else []

    run.advance([run.Trajectory(row, "conflicting", 0, profile)], scripted(["```python\ndef f(x):\n    return x * 2\n```"]),
                on_done=lambda t: ended.append(t.sample), refill=refill)
    assert sorted(ended) == [0, 1, 2, 3] and max(running) <= 2


def test_report_reads_a_results_file_again_only_when_it_changed(dry, monkeypatch, capsys):
    monkeypatch.setattr(config, "SAMPLES", 2)
    dry.parent.mkdir(parents=True)
    other_job = run.try_lock(run.lock_path(dry, "s1"))
    run.run(log=quiet)
    analysis.report_main()
    assert "0 unchanged since the last report, 1 to read" in capsys.readouterr().out
    first = (dry.parent / "rows_excel.csv").read_bytes()
    analysis.report_main()
    assert "1 unchanged since the last report, 0 to read" in capsys.readouterr().out
    assert (dry.parent / "rows_excel.csv").read_bytes() == first
    other_job.close()
    run.run(log=quiet)  # the file grows
    analysis.report_main()
    assert "4 trajectories in" in capsys.readouterr().out
    assert len((dry.parent / "rows_excel.csv").read_text(encoding="utf-8-sig").splitlines()) > len(first.decode("utf-8-sig").splitlines())
