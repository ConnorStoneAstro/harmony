"""
Report which tasks have finished and update harmony_task_completion.yaml:
~$ python -m harmony.status --output_directory path/to/output
"""

import argparse
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

from .utils import (
    COMPLETION_FILE,
    KILLED,
    STATES,
    TASKS_FILE,
    collect_status,
    read_status,
    read_yaml,
    status_file,
    write_yaml,
)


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


def _canfar_sessions() -> set | None:
    """Names of my CANFAR sessions which have not ended, None if CANFAR cannot be asked."""
    try:
        ps = subprocess.run(
            ["canfar", "ps", "--all", "--output", "json"],
            capture_output=True,
            text=True,
            check=True,
        )
        sessions = json.loads(ps.stdout)
        # a session which ended is listed for an hour, any other status may still be running
        ended = ("Completed", "Succeeded", "Error", "Failed")
        return {s.get("name") for s in sessions if s.get("status") not in ended}
    except (OSError, subprocess.CalledProcessError, ValueError, AttributeError):
        return None


# key of a status record which names the job in a queue: how to ask which of them are left
QUEUES = {"slurm_job": _slurm_jobs, "canfar_session": _canfar_sessions}


def _is_dead(record: dict, queued: dict) -> bool:
    """True only if the process which was running the task is known to be gone."""
    for key in QUEUES:
        if record.get(key):
            return queued[key] is not None and record[key] not in queued[key]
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
    computer, no slurm or canfar client) are left as running.
    """
    running = [name for name, record in status.items() if record["status"] == "running"]
    queued = {  # only ask the queues which the running tasks are in
        key: ask() if any(status[name].get(key) for name in running) else None
        for key, ask in QUEUES.items()
    }
    for name in running:
        if _is_dead(status[name], queued):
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
