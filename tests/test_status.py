"""Tasks left as "running" by a job which was killed are found and marked as failed."""

import os
import signal
import socket
import subprocess
import sys
import time

import pytest
from conftest import SRC, TESTS

import harmony.status
from harmony.harmonize import harmonize
from harmony.harmonize import main as harmonize_main
from harmony.status import KILLED, write_completion
from harmony.status import main as status_main
from harmony.utils import read_status, read_yaml, write_status


@pytest.fixture
def dead_pid():
    process = subprocess.Popen([sys.executable, "-c", "pass"])
    process.wait()
    return process.pid


@pytest.fixture
def squeue(tmp_path, monkeypatch):
    """Put a stand-in squeue on the PATH which lists the given job ids, or fails."""

    def install(*job_ids, fails=False):
        script = tmp_path / "bin" / "squeue"
        script.parent.mkdir(exist_ok=True)
        lines = ["exit 1"] if fails else [f"echo {job_id}" for job_id in job_ids]
        script.write_text("\n".join(["#!/bin/bash", 'echo "$@" > "$0.args"', *lines]) + "\n")
        os.chmod(script, 0o755)
        monkeypatch.setenv("PATH", f"{script.parent}:{os.environ['PATH']}")
        return script

    return install


def running(out, task, **record):
    write_status(out, task, status="running", start_time="2026-12-09T10:00:00", **record)


def states(out):
    return {name: record["status"] for name, record in write_completion(out)["tasks"].items()}


## On the computer which ran the job


def test_dead_process_is_marked_failed(make_config, out, dead_pid, capsys):
    harmonize(make_config())
    running(out, "good/SN0", hostname=socket.gethostname(), pid=dead_pid)
    running(out, "good/SN1", hostname=socket.gethostname(), pid=os.getpid())
    assert status_main(["--output_directory", str(out)]) == 0
    printed = capsys.readouterr().out
    assert f"FAILED good/SN0 [-]: {KILLED}" in printed
    assert printed.splitlines()[1].split() == ["good", "2", "1", "0", "1"]

    # the status file itself is corrected, and keeps what the task had recorded
    record = read_status(out, "good/SN0")
    assert record == {
        "task": "good/SN0",
        "status": "failed",
        "start_time": "2026-12-09T10:00:00",
        "hostname": socket.gethostname(),
        "pid": dead_pid,
        "error": KILLED,
    }
    assert read_status(out, "good/SN1")["status"] == "running"
    completion = read_yaml(out / "harmony_task_completion.yaml")
    assert completion["tasks"]["good/SN0"]["error"] == KILLED
    assert completion["summary"]["good"] == {"pending": 2, "running": 1, "success": 0, "failed": 1}


def test_other_computer_cannot_be_checked(make_config, out, dead_pid):
    harmonize(make_config())
    running(out, "good/SN0", hostname="some-other-computer", pid=dead_pid)
    running(out, "good/SN1")  # written by hand, nothing to check
    assert states(out)["good/SN0"] == states(out)["good/SN1"] == "running"
    assert read_status(out, "good/SN0")["status"] == "running"


def test_a_really_killed_job(make_config, out):
    harmonize(make_config({"good": {"sleep": 60}}, tasks_per_job=4))
    process = subprocess.Popen(
        [sys.executable, "-m", "harmony.launch", "--output_directory", out, "--pipeline", "good"]
        + ["--job", "0"],
        env={**os.environ, "PYTHONPATH": f"{SRC}:{TESTS}"},
    )
    deadline = time.time() + 30
    while read_status(out, "good/SN0")["status"] != "running" and time.time() < deadline:
        time.sleep(0.05)
    assert read_status(out, "good/SN0")["pid"] == process.pid
    assert states(out)["good/SN0"] == "running"  # still alive, left alone

    process.send_signal(signal.SIGKILL)  # no chance to report, like an out of memory kill
    process.wait(timeout=30)
    assert read_status(out, "good/SN0")["status"] == "running"
    assert states(out) == {
        "good/SN0": "failed",
        "good/SN1": "pending",
        "good/SN2": "pending",
        "good/SN3": "pending",
    }
    assert read_status(out, "good/SN0")["error"] == KILLED


def test_harmonize_marks_killed_tasks_and_reruns_them(make_config, out, dead_pid, capsys):
    config = make_config()
    harmonize(config)
    running(out, "good/SN2", hostname=socket.gethostname(), pid=dead_pid)
    write_status(out, "good/SN0", status="success")
    harmonize_main(["--config", str(config)])
    printed = capsys.readouterr().out
    assert f"FAILED good/SN2 [-]: {KILLED}" in printed and "WARNING" not in printed
    assert read_yaml(out / "jobs" / "good.yaml") == [["good/SN1"], ["good/SN2"], ["good/SN3"]]


def test_a_task_which_finished_meanwhile_is_not_overwritten(
    make_config, out, dead_pid, monkeypatch
):
    harmonize(make_config())
    running(out, "good/SN0", hostname=socket.gethostname(), pid=dead_pid)

    def finishes_first(record, slurm_jobs):
        write_status(out, "good/SN0", status="success")  # reported just before its job ended
        return True

    monkeypatch.setattr(harmony.status, "_is_dead", finishes_first)
    assert states(out)["good/SN0"] == "success"
    assert read_status(out, "good/SN0") == {"task": "good/SN0", "status": "success"}


## Slurm jobs


def test_slurm_job_no_longer_in_the_queue(make_config, out, squeue):
    harmonize(make_config())
    script = squeue("1234_0", "1234_[2-9]", "777")
    # the pid of a job on a compute node says nothing here, slurm is asked instead
    running(out, "good/SN0", slurm_job="1234_0", hostname=socket.gethostname(), pid=os.getpid())
    running(out, "good/SN1", slurm_job="1234_1", hostname=socket.gethostname(), pid=os.getpid())
    running(out, "good/SN2", slurm_job="999_0", hostname="nid001234", pid=1)
    assert states(out) == {
        "good/SN0": "running",
        "good/SN1": "failed",
        "good/SN2": "failed",
        "good/SN3": "pending",
    }
    assert read_status(out, "good/SN1")["error"] == KILLED
    assert read_status(out, "good/SN1")["slurm_job"] == "1234_1"
    assert (script.parent / "squeue.args").read_text().split() == [
        "--me",
        "--noheader",
        "--format=%i",
    ]


def test_empty_slurm_queue(make_config, out, squeue):
    harmonize(make_config())
    squeue()
    running(out, "good/SN0", slurm_job="1234_0")
    assert states(out)["good/SN0"] == "failed"


def test_slurm_cannot_be_asked(make_config, out, squeue, monkeypatch, tmp_path):
    harmonize(make_config())
    running(out, "good/SN0", slurm_job="1234_0", hostname=socket.gethostname(), pid=1)
    squeue(fails=True)
    assert states(out)["good/SN0"] == "running"
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))  # no squeue at all
    assert states(out)["good/SN0"] == "running"
    assert read_status(out, "good/SN0")["status"] == "running"


def test_slurm_is_only_asked_when_needed(make_config, out, squeue, dead_pid):
    harmonize(make_config())
    script = squeue()
    write_status(out, "good/SN0", status="success", slurm_job="1234_0")
    write_status(out, "good/SN1", status="failed", slurm_job="1234_1", error="ValueError: bad")
    running(out, "good/SN2", hostname=socket.gethostname(), pid=dead_pid)
    assert list(states(out).values()) == ["success", "failed", "failed", "pending"]
    assert not (script.parent / "squeue.args").exists()
