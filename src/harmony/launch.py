"""
Run tasks inside the environment of their pipeline, called by the job scripts:
~$ python -m harmony.launch --output_directory path/to/output --pipeline pipeline1 --job 0
or by hand, which is the easy way to debug a single task:
~$ python -m harmony.launch --output_directory path/to/output --task pipeline1/SN1 --force
"""

import argparse
import inspect
import os
import signal
import socket
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

from .packet.harmony_packet import Packet
from .utils import (
    CONFIG_FILE,
    KILLED,
    TASKS_FILE,
    read_status,
    read_yaml,
    resolve_import,
    write_status,
)


def build_steps(config, pipeline) -> list:
    """[(step name, step object)] for a pipeline, each built as `constructor(**settings)`."""
    return [
        (name, resolve_import(config[name]["constructor"])(**(config[name].get("settings") or {})))
        for name in config["steps"][pipeline]
    ]


def run_task(context: dict, steps: list, record: dict):
    """
    Run the steps in order. `context` starts as the task entries, each step gets
    the entries its `run` asks for by name and may add a packet to it.
    """
    record["step_durations"] = {}
    for name, step in steps:
        record["failed_step"] = name
        start = time.perf_counter()
        parameters = inspect.signature(step.run).parameters
        missing = [
            p
            for p, spec in parameters.items()
            if p not in context
            and spec.default is spec.empty
            and spec.kind not in (spec.VAR_POSITIONAL, spec.VAR_KEYWORD)
        ]
        if missing:
            raise TypeError(
                f"Step {name!r} asks for {missing}, but only {sorted(context)} are available"
            )
        result = step.run(**{p: context[p] for p in parameters if p in context})
        if isinstance(result, Packet):
            context[result.packet_key] = result
        elif result is not None:
            raise TypeError(
                f"Step {name!r} returned a {type(result).__name__}, steps return a Packet or None"
            )
        record["step_durations"][name] = round(time.perf_counter() - start, 3)
    del record["failed_step"]


def _terminated(signum, frame):
    # slurm and CANFAR send SIGTERM before killing a job, raise so the task gets marked as failed
    sys.exit("terminated by SIGTERM (walltime limit or cancelled job)")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run harmony tasks in the current environment")
    parser.add_argument("--output_directory", required=True)
    parser.add_argument("--pipeline", help="with --job: pipeline whose job list is used")
    parser.add_argument("--job", type=int, help="index into jobs/<pipeline>.yaml")
    parser.add_argument("--task", nargs="+", help="task names to run instead of a job")
    parser.add_argument("--force", action="store_true", help="rerun tasks which succeeded")
    args = parser.parse_args(argv)
    if not args.task and (args.pipeline is None or args.job is None):
        parser.error("give either --task, or both --pipeline and --job")

    out = Path(args.output_directory)
    config = read_yaml(out / CONFIG_FILE)
    tasks = read_yaml(out / TASKS_FILE)
    names = args.task or read_yaml(out / "jobs" / f"{args.pipeline}.yaml")[args.job]
    unknown = [name for name in names if name not in tasks]
    if unknown:
        parser.error(f"tasks {unknown} are not in {out / TASKS_FILE}")
    signal.signal(signal.SIGTERM, _terminated)

    steps = {}  # built once per pipeline, shared by all the tasks of this job
    failed = False
    session = os.environ.get("HARMONY_CANFAR_SESSION")
    for name in names:
        previous = read_status(out, name)
        if not args.force and previous["status"] == "success":
            print(f"[harmony] {name}: already complete, skipping", flush=True)
            continue
        if (
            session
            and previous.get("canfar_session") == session
            and previous["status"] != "pending"
        ):
            # CANFAR started this job again (it was killed, e.g. out of memory): a task
            # which was running then would take the job down again, so it is not repeated
            if previous["status"] == "running":
                kept = {k: v for k, v in previous.items() if k != "task"}
                write_status(out, name, **{**kept, "status": "failed", "error": KILLED})
            print(
                f"[harmony] {name}: not repeated, this job ran it before it restarted", flush=True
            )
            failed = True
            continue
        print(f"[harmony] {name}: start", flush=True)
        slurm_ids = map(os.environ.get, ("SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID"))
        record: dict[str, Any] = {
            "status": "running",
            "start_time": datetime.now().isoformat(timespec="seconds"),
            "hostname": socket.gethostname(),
            "pid": os.getpid(),
            "slurm_job": "_".join(filter(None, slurm_ids)) or None,
            "canfar_session": os.environ.get("HARMONY_CANFAR_SESSION"),
        }
        write_status(out, name, **record)
        start = time.perf_counter()
        try:
            pipeline = tasks[name]["pipeline"]
            if pipeline not in steps:
                steps[pipeline] = build_steps(config, pipeline)
            run_task({"task_name": name, **tasks[name]}, steps[pipeline], record)
            record["status"] = "success"
        except BaseException as e:
            failed = True
            record.update(
                status="failed", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()
            )
            traceback.print_exc()
            if not isinstance(e, Exception):  # killed, the status is written then we stop
                raise
        finally:
            record["end_time"] = datetime.now().isoformat(timespec="seconds")
            record["duration"] = round(time.perf_counter() - start, 3)
            write_status(out, name, **record)
            print(f"[harmony] {name}: {record['status']}", flush=True)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
