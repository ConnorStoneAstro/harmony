import importlib
import os
import re
from pathlib import Path

import yaml

TASKS_FILE = "harmony_tasks.yaml"
COMPLETION_FILE = "harmony_task_completion.yaml"
CONFIG_FILE = "harmony_config_snapshot.yaml"  # resolved copy of the user config, read by the jobs
STATES = ("pending", "running", "success", "failed")
KILLED = "Killed: the job ended while the task was running (out of memory, walltime, node failure?)"


def resolve_import(dotted: str):
    mod, _, attr = dotted.rpartition(".")
    if not mod:
        raise ValueError(f"Expected an import dot path like 'package.module.Name', got {dotted!r}")
    return getattr(importlib.import_module(mod), attr)


def read_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def write_yaml(path, data):
    """Write atomically, so that a concurrent reader never sees a partial file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w") as f:
        yaml.safe_dump(data, f, default_flow_style=False, sort_keys=False)
    os.replace(tmp, path)


## Configuration


def load_config(path) -> dict:
    """Read and check a harmony config file, `output_directory` is made absolute (default: cwd)."""
    config = read_yaml(path)
    if not isinstance(config, dict):
        raise TypeError(f"{path} is not a harmony config (expected a yaml mapping)")
    for section in ("task_builder", "job_builder", "steps"):
        if not isinstance(config.get(section), dict):
            raise TypeError(f"The config needs a '{section}' section (a yaml mapping)")
    for builder in ("task_builder", "job_builder"):
        if not config[builder].get("constructor"):
            raise ValueError(f"The config needs '{builder}: constructor:' (an import dot path)")
    for pipeline, steps in config["steps"].items():
        if not re.fullmatch(r"[\w.-]+", str(pipeline)):
            raise ValueError(
                f"Pipeline name {pipeline!r} is used in file names, "
                "use only letters, numbers, '_', '-' and '.'"
            )
        if not isinstance(steps, list) or not steps:
            raise ValueError(f"Pipeline {pipeline!r} must be a list of step names")
        for step in steps:
            if not isinstance(config.get(step), dict) or not config[step].get("constructor"):
                raise ValueError(
                    f"Pipeline {pipeline!r} uses step {step!r}, "
                    f"but the config has no '{step}: constructor:' entry"
                )
    config["output_directory"] = str(Path(config.get("output_directory") or Path.cwd()).resolve())
    return config


def per_pipeline(value, pipeline, pipelines):
    """A job_builder option is either shared by all pipelines, or a dict keyed by pipeline name."""
    if isinstance(value, dict) and value and set(value) <= set(pipelines):
        return value.get(pipeline)
    return value


## Task status, one small file per task so that concurrent jobs never write to the same file


def status_file(output_directory, task: str) -> Path:
    return Path(output_directory) / "status" / f"{task}.yaml"


def read_status(output_directory, task: str) -> dict:
    path = status_file(output_directory, task)
    return read_yaml(path) if path.exists() else {"task": task, "status": "pending"}


def write_status(output_directory, task: str, **record):
    write_yaml(status_file(output_directory, task), {"task": task, **record})


def collect_status(output_directory) -> dict:
    """Status record of every task in harmony_tasks.yaml, in the same order."""
    tasks = read_yaml(Path(output_directory) / TASKS_FILE)
    return {task: read_status(output_directory, task) for task in tasks}
