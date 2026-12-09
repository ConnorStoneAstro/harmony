from pathlib import Path

import pytest
import yaml

import harmony
from harmony.utils import (
    collect_status,
    load_config,
    per_pipeline,
    read_status,
    read_yaml,
    resolve_import,
    write_status,
    write_yaml,
)

MINIMAL = """
task_builder:
  constructor: harmony.task_builder
job_builder:
  constructor: harmony.bash_job_builder
steps:
  pipeline1: [load_data]
load_data:
  constructor: harmony.DataLoader
"""


def write(tmp_path, text):
    path = tmp_path / "config.yaml"
    path.write_text(text)
    return path


def edit(tmp_path, change):
    config = yaml.safe_load(MINIMAL)
    change(config)
    return write(tmp_path, yaml.safe_dump(config))


## load_config


def test_shipped_example_config_is_valid():
    config = load_config(Path(harmony.__file__).parent / "harmony_config.yaml")
    assert config["steps"] == {
        "pipeline1": ["load_data", "light_curve_fitter", "zeropoint_calibration", "save_result"]
    }
    assert config["job_builder"]["resources"]["pipeline1"]["time"] == "01:00:00"
    assert config["task_builder"]["data"]["paths_dir"] is None
    for step in config["steps"]["pipeline1"]:
        resolve_import(config[step]["constructor"])
    resolve_import(config["task_builder"]["constructor"])
    resolve_import(config["job_builder"]["constructor"])


def test_output_directory_defaults_to_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert load_config(write(tmp_path, MINIMAL))["output_directory"] == str(tmp_path.resolve())


def test_output_directory_is_made_absolute(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = load_config(write(tmp_path, MINIMAL + "output_directory: runs/first\n"))
    assert config["output_directory"] == str(tmp_path.resolve() / "runs" / "first")


def test_config_is_plain_yaml(tmp_path):
    text = MINIMAL + "a: null\nb: None\nc: 12:00:00\nd: '12:00:00'\ne: [1, 0.5, true]\n"
    config = load_config(write(tmp_path, text))
    assert yaml.safe_load(text).items() <= config.items()
    assert config["a"] is None and config["b"] == "None"
    assert config["c"] == 43200 and config["d"] == "12:00:00"


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda c: c.pop("steps"), "needs a 'steps' section"),
        (lambda c: c.pop("task_builder"), "needs a 'task_builder' section"),
        (lambda c: c.update(job_builder=None), "needs a 'job_builder' section"),
        (lambda c: c["job_builder"].pop("constructor"), "job_builder: constructor"),
        (lambda c: c["steps"].update(pipeline1=["load_data", "fit"]), "uses step 'fit'"),
        (lambda c: c["load_data"].pop("constructor"), "load_data: constructor"),
        (lambda c: c["steps"].update(pipeline1="load_data"), "must be a list"),
        (lambda c: c["steps"].update(pipeline1=[]), "must be a list"),
        (lambda c: c["steps"].update({"my pipeline": ["load_data"]}), "used in file names"),
        (lambda c: c["steps"].update({"a/b": ["load_data"]}), "used in file names"),
    ],
)
def test_invalid_configs(tmp_path, change, message):
    with pytest.raises((TypeError, ValueError), match=message):
        load_config(edit(tmp_path, change))


def test_not_a_mapping(tmp_path):
    with pytest.raises(TypeError, match="not a harmony config"):
        load_config(write(tmp_path, "- just\n- a list\n"))


## per_pipeline


def test_per_pipeline():
    pipelines = ["a", "b"]
    assert per_pipeline("env.sh", "a", pipelines) == "env.sh"
    assert per_pipeline(None, "a", pipelines) is None
    assert per_pipeline({"a": 1, "b": 2}, "b", pipelines) == 2
    assert per_pipeline({"a": 1}, "b", pipelines) is None  # pipeline left out, use the default
    # a dict which is not keyed by pipeline is a shared value, e.g. slurm resources
    assert per_pipeline({"qos": "regular"}, "a", pipelines) == {"qos": "regular"}
    assert per_pipeline({"a": {"qos": "debug"}}, "a", pipelines) == {"qos": "debug"}
    assert per_pipeline({}, "a", pipelines) == {}


## resolve_import


def test_resolve_import():
    assert resolve_import("harmony.DataLoader") is harmony.DataLoader
    assert resolve_import("harmony.task_builder") is harmony.task_builder
    assert resolve_import("harmony.step.data_loader.DataLoader") is harmony.DataLoader
    with pytest.raises(ValueError, match="import dot path"):
        resolve_import("DataLoader")
    with pytest.raises(ModuleNotFoundError):
        resolve_import("not_a_package.Thing")
    with pytest.raises(AttributeError):
        resolve_import("harmony.NotAThing")


## yaml and status files


def test_write_yaml_is_clean_and_ordered(tmp_path):
    path = tmp_path / "sub" / "file.yaml"
    write_yaml(path, {"b": 1, "a": {"z": [1, 2], "y": None}})
    write_yaml(path, {"b": 2, "a": {"z": [1, 2], "y": "12:00:00"}})
    assert [p.name for p in path.parent.iterdir()] == ["file.yaml"]
    assert list(read_yaml(path)) == ["b", "a"]
    assert read_yaml(path)["a"]["y"] == "12:00:00"


def test_status_files(tmp_path):
    write_yaml(tmp_path / "harmony_tasks.yaml", {"p/SN0": {}, "p/SN1": {}, "q/SN0": {}})
    assert read_status(tmp_path, "p/SN0") == {"task": "p/SN0", "status": "pending"}
    write_status(tmp_path, "p/SN1", status="running")
    write_status(tmp_path, "p/SN1", status="failed", error="ValueError: bad")
    write_status(tmp_path, "q/SN0", status="success")
    assert (tmp_path / "status" / "p" / "SN1.yaml").is_file()
    status = collect_status(tmp_path)
    assert list(status) == ["p/SN0", "p/SN1", "q/SN0"]
    assert [record["status"] for record in status.values()] == ["pending", "failed", "success"]
    assert status["p/SN1"] == {"task": "p/SN1", "status": "failed", "error": "ValueError: bad"}
