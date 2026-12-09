from collections import Counter
from pathlib import Path


def task_builder(config) -> dict:
    """
    Default task builder: one task per (pipeline, data file), named
    "<pipeline>/<data file stem>". Every entry of a task is available by name to
    the `run` method of the steps, a custom task builder only needs to return
    the same kind of dict with a "pipeline" entry in each task.
    """
    data = config["task_builder"].get("data") or {}
    given = [k for k in ("paths_list", "paths_file", "paths_dir") if data.get(k) is not None]
    if len(given) != 1:
        raise ValueError(
            f"Exactly one of paths_list, paths_file, or paths_dir must be specified, got {given}"
        )

    # Get the data paths
    if given == ["paths_list"]:
        data_paths = data["paths_list"]
    elif given == ["paths_file"]:
        with open(data["paths_file"], "r") as f:
            lines = [line.strip() for line in f]
        data_paths = [line for line in lines if line and not line.startswith("#")]
    else:
        files = Path(data["paths_dir"]).glob(data.get("pattern") or "*")
        data_paths = sorted(p for p in files if p.is_file())
    data_paths = [Path(p).expanduser().resolve() for p in data_paths]

    if not data_paths:
        raise ValueError(f"No data files found from {given[0]}: {data[given[0]]}")
    missing = [str(p) for p in data_paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} data files do not exist, e.g. {missing[:5]}")
    repeated = [stem for stem, n in Counter(p.stem for p in data_paths).items() if n > 1]
    if repeated:
        raise ValueError(f"Tasks are named by data file stem, these are not unique: {repeated[:5]}")

    # Make the list of tasks, cross of pipelines and data
    results = Path(config["output_directory"]) / "results"
    return {
        f"{pipeline}/{path.stem}": {
            "pipeline": pipeline,
            "data_path": str(path),
            "save_path": str(results / pipeline / f"{path.stem}.h5"),
        }
        for pipeline in config["steps"]
        for path in data_paths
    }
