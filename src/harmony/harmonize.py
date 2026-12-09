"""
Build the tasks and the job scripts for a config file:
~$ python -m harmony.harmonize --config path/to/settings.yaml
then start the jobs with the harmony_run.sh written to the output directory.
Calling it again builds jobs for only the tasks which have not succeeded yet.
"""

import argparse
import sys
from pathlib import Path

from .status import report, write_completion
from .utils import CONFIG_FILE, TASKS_FILE, load_config, resolve_import, write_yaml


def harmonize(config_path, rerun: bool = False) -> dict:
    """Returns the completion record, see `harmony.status.write_completion`."""
    config = load_config(config_path)
    if rerun:
        config["job_builder"]["rerun"] = True
    out = Path(config["output_directory"])
    write_yaml(out / CONFIG_FILE, config)

    tasks = resolve_import(config["task_builder"]["constructor"])(config)
    unknown = {str(t.get("pipeline")) for t in tasks.values()} - set(config["steps"])
    if unknown:
        raise ValueError(f"The task builder made tasks for unknown pipelines: {sorted(unknown)}")
    write_yaml(out / TASKS_FILE, tasks)

    resolve_import(config["job_builder"]["constructor"])(config)
    return write_completion(out)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build harmony tasks and job scripts")
    parser.add_argument("--config", required=True, help="path to the yaml config file")
    parser.add_argument("--rerun", action="store_true", help="also rerun tasks which succeeded")
    args = parser.parse_args(argv)
    completion = harmonize(args.config, rerun=args.rerun)
    print(report(completion))
    out = Path(load_config(args.config)["output_directory"])
    if any(counts["running"] for counts in completion["summary"].values()):
        print(
            "WARNING: some tasks are marked as running. If their jobs were killed they are "
            "included in the new jobs, if they are still active wait for them and harmonize again."
        )
    print(f"Start the jobs with: {out / 'harmony_run.sh'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
