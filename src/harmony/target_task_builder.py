import csv
import re
from pathlib import Path

REQUIRED = ("target", "ra", "dec", "band", "t0", "t1")


def _value(text: str):
    for convert in (int, float):
        try:
            return convert(text)
        except ValueError:
            pass
    return text


def target_task_builder(config) -> dict:
    """
    Task builder for data which is read on demand (harmony.RubinButlerLoader)
    rather than from one file per task: one task per (pipeline, row of a table
    of targets), named "<pipeline>/<target>".

    `task_builder: targets:` is a csv file with a header and the columns
    `target` (a unique name, used in file names: one band of one object),
    `ra`, `dec` (deg), `band`, `t0` and `t1` (mjd, the window which holds the
    transient). Every column, also any further one, is an entry of the task
    and so available by name to the `run` method of the steps.
    """
    path = config["task_builder"].get("targets")
    if not path:
        raise ValueError("The target task builder needs 'task_builder: targets:' (a csv file)")
    with open(Path(path).expanduser(), newline="") as f:
        rows = [row for row in csv.DictReader(f) if any((v or "").strip() for v in row.values())]
    if not rows:
        raise ValueError(f"No targets in {path}")
    missing = [column for column in REQUIRED if column not in rows[0]]
    if missing:
        raise ValueError(f"{path} needs the columns {list(REQUIRED)}, it has no {missing}")
    names = [row["target"].strip() for row in rows]
    bad = [name for name in names if not re.fullmatch(r"[\w.-]+", name)]
    if bad:
        raise ValueError(
            f"Targets are used in file names, use only letters, numbers, '_', '-' and '.': {bad[:5]}"
        )
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(f"Tasks are named by target, these are not unique: {repeated[:5]}")

    results = Path(config["output_directory"]) / "results"
    tasks = {}
    for row in rows:
        entries = {key: _value(value.strip()) for key, value in row.items() if key}
        entries["target"] = row["target"].strip()
        entries["band"] = row["band"].strip()
        for key in ("ra", "dec", "t0", "t1"):
            entries[key] = float(entries[key])
        for pipeline in config["steps"]:
            tasks[f"{pipeline}/{entries['target']}"] = {
                "pipeline": pipeline,
                **entries,
                "save_path": str(results / pipeline / f"{entries['target']}.h5"),
            }
    # pipelines in the order of the config, each over all the targets
    return {
        name: tasks[name]
        for pipeline in config["steps"]
        for name in tasks
        if tasks[name]["pipeline"] == pipeline
    }
