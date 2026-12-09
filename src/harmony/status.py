"""
Report which tasks have finished and update harmony_task_completion.yaml:
~$ python -m harmony.status --output_directory path/to/output
"""

import argparse
import os
import socket
import subprocess
import sys
from pathlib import Path

from .utils import (
    COMPLETION_FILE,
    STATES,
    TASKS_FILE,
    collect_status,
    read_status,
    read_yaml,
    status_file,
    write_yaml,
)

KILLED = "Killed: the job ended while the task was running (out of memory, walltime, node failure?)"


def _slurm_jobs() -> set | None:
    """Ids of my jobs in the slurm queue (<array job>_<index>), None if slurm cannot be asked."""
    try:
        squeue = subprocess.run(
            ["squeue", "--me", "--noheader", "--format=%i"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return set(squeue.stdout.split())


def _is_dead(record: dict, slurm_jobs: set | None) -> bool:
    """True only if the process which was running the task is known to be gone."""
    if record.get("slurm_job"):
        return slurm_jobs is not None and record["slurm_job"] not in slurm_jobs
    if record.get("pid") and record.get("hostname") == socket.gethostname():
        # ponytail: a recycled pid would look alive, the task then just stays "running"
        try:
            os.kill(record["pid"], 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            pass
    return False


def mark_killed(output_directory, status: dict):
    """
    A task whose job was killed outright never gets to report, and is left as
    "running". Mark as failed the running tasks whose job is gone, in their
    status files and in `status`. Jobs that cannot be checked from here (other
    computer, no slurm) are left as running.
    """
    running = [name for name, record in status.items() if record["status"] == "running"]
    if not any(status[name].get("slurm_job") for name in running):
        slurm_jobs = None
    else:
        slurm_jobs = _slurm_jobs()
    for name in running:
        if _is_dead(status[name], slurm_jobs):
            # read again: the job may have reported and ended normally since the first read
            status[name] = read_status(output_directory, name)
            if status[name]["status"] == "running":
                status[name].update(status="failed", error=KILLED)
                write_yaml(status_file(output_directory, name), status[name])


def write_completion(output_directory) -> dict:
    """
    Gather the status files of all tasks into harmony_task_completion.yaml,
    after marking the tasks of killed jobs as failed.
    Returns {"summary": {pipeline: {state: count}}, "tasks": {task: status record}}.
    """
    out = Path(output_directory)
    tasks = read_yaml(out / TASKS_FILE)
    completion: dict = {"summary": {}, "tasks": collect_status(out)}
    mark_killed(out, completion["tasks"])
    for name, record in completion["tasks"].items():
        counts = completion["summary"].setdefault(tasks[name]["pipeline"], dict.fromkeys(STATES, 0))
        counts[record["status"]] += 1
    write_yaml(out / COMPLETION_FILE, completion)
    return completion


def report(completion) -> str:
    width = max(map(len, ["pipeline", *completion["summary"]]))
    lines = [f"{'pipeline':<{width}}" + "".join(f"{state:>9}" for state in STATES)]
    for pipeline, counts in completion["summary"].items():
        lines.append(f"{pipeline:<{width}}" + "".join(f"{counts[state]:>9}" for state in STATES))
    for name, record in completion["tasks"].items():
        if record["status"] == "failed":
            lines.append(f"FAILED {name} [{record.get('failed_step', '-')}]: {record['error']}")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Summarize the status of harmony tasks")
    parser.add_argument("--output_directory", default=".")
    args = parser.parse_args(argv)
    print(report(write_completion(args.output_directory)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
