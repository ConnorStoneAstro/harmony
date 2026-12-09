"""
Report which tasks have finished and update harmony_task_completion.yaml:
~$ python -m harmony.status --output_directory path/to/output
"""

import argparse
import sys
from pathlib import Path

from .utils import COMPLETION_FILE, STATES, TASKS_FILE, collect_status, read_yaml, write_yaml


def write_completion(output_directory) -> dict:
    """
    Gather the status files of all tasks into harmony_task_completion.yaml.
    Returns {"summary": {pipeline: {state: count}}, "tasks": {task: status record}}.
    """
    out = Path(output_directory)
    tasks = read_yaml(out / TASKS_FILE)
    completion = {"summary": {}, "tasks": collect_status(out)}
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
