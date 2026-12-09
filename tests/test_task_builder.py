from pathlib import Path

import pytest
from conftest import NAMES

from harmony import task_builder
from harmony.harmonize import harmonize
from harmony.utils import read_yaml


def config_for(out, pipelines=("codeA", "codeB"), **data):
    return {
        "output_directory": str(out),
        "task_builder": {"data": data},
        "steps": {p: ["load_data"] for p in pipelines},
    }


def test_tasks_are_the_cross_of_pipelines_and_data(data_dir, out):
    tasks = task_builder(config_for(out, paths_dir=str(data_dir)))
    assert list(tasks) == [f"{p}/{n}" for p in ("codeA", "codeB") for n in NAMES]
    assert tasks["codeB/SN2"] == {
        "pipeline": "codeB",
        "data_path": str(data_dir.resolve() / "SN2.h5"),
        "save_path": str(out / "results" / "codeB" / "SN2.h5"),
    }


def test_paths_dir_is_sorted_filtered_and_skips_directories(data_dir, out):
    (data_dir / "notes.txt").write_text("not data")
    (data_dir / "subdir.h5").mkdir()
    (data_dir / "AAA.h5").write_bytes((data_dir / "SN0.h5").read_bytes())
    tasks = task_builder(config_for(out, ["p"], paths_dir=str(data_dir), pattern="*.h5"))
    assert list(tasks) == ["p/AAA", "p/SN0", "p/SN1", "p/SN2", "p/SN3"]
    everything = task_builder(config_for(out, ["p"], paths_dir=str(data_dir)))
    assert "p/notes" in everything and "p/subdir" not in everything


def test_paths_list_keeps_the_given_order(data_dir, out):
    paths = [str(data_dir / "SN3.h5"), str(data_dir / "SN1.h5")]
    assert list(task_builder(config_for(out, ["p"], paths_list=paths))) == ["p/SN3", "p/SN1"]


def test_paths_file_skips_blank_lines_and_comments(data_dir, out, tmp_path):
    listing = tmp_path / "paths.txt"
    listing.write_text(f"# my supernovae\n{data_dir / 'SN2.h5'}\n\n  {data_dir / 'SN0.h5'}  \n")
    tasks = task_builder(config_for(out, ["p"], paths_file=str(listing)))
    assert list(tasks) == ["p/SN2", "p/SN0"]


def test_relative_paths_are_made_absolute(data_dir, out, monkeypatch):
    monkeypatch.chdir(data_dir)
    tasks = task_builder(config_for(out, ["p"], paths_list=["SN1.h5"]))
    assert tasks["p/SN1"]["data_path"] == str(data_dir.resolve() / "SN1.h5")


@pytest.mark.parametrize(
    "data",
    [
        {},
        {"paths_list": None, "paths_file": None, "paths_dir": None},
        {"paths_list": ["a.h5"], "paths_dir": "somewhere"},
        {"paths_list": ["a.h5"], "paths_file": "list.txt", "paths_dir": "somewhere"},
    ],
)
def test_exactly_one_source_of_paths(out, data):
    with pytest.raises(ValueError, match="Exactly one of"):
        task_builder(config_for(out, **data))


def test_no_data_section(out):
    config = config_for(out)
    del config["task_builder"]["data"]
    with pytest.raises(ValueError, match="Exactly one of"):
        task_builder(config)


def test_no_data_found(out, tmp_path, data_dir):
    with pytest.raises(ValueError, match="No data files"):
        task_builder(config_for(out, paths_dir=str(tmp_path / "empty")))
    with pytest.raises(ValueError, match="No data files"):
        task_builder(config_for(out, paths_dir=str(data_dir), pattern="*.fits"))
    with pytest.raises(ValueError, match="No data files"):
        task_builder(config_for(out, paths_list=[]))


def test_missing_data_file(out, data_dir):
    paths = [str(data_dir / "SN0.h5"), str(data_dir / "SN9.h5")]
    with pytest.raises(FileNotFoundError, match="SN9.h5"):
        task_builder(config_for(out, paths_list=paths))


def test_repeated_stems_are_rejected(out, data_dir, tmp_path):
    other = tmp_path / "other" / "SN1.h5"
    other.parent.mkdir()
    other.write_bytes((data_dir / "SN1.h5").read_bytes())
    with pytest.raises(ValueError, match=r"not unique: \['SN1'\]"):
        task_builder(config_for(out, paths_list=[str(data_dir / "SN1.h5"), str(other)]))


## Through harmonize


def test_harmonize_writes_the_tasks_file(make_config, out, data_dir):
    harmonize(make_config({"good": None, "other": None}))
    tasks = read_yaml(out / "harmony_tasks.yaml")
    assert list(tasks) == [f"{p}/{n}" for p in ("good", "other") for n in NAMES]
    assert Path(tasks["other/SN3"]["data_path"]) == data_dir.resolve() / "SN3.h5"


def test_tasks_are_stable_when_data_is_added(make_config, out, data_dir):
    harmonize(make_config())
    before = read_yaml(out / "harmony_tasks.yaml")
    (data_dir / "SN00.h5").write_bytes((data_dir / "SN0.h5").read_bytes())
    harmonize(make_config())
    after = read_yaml(out / "harmony_tasks.yaml")
    assert set(after) - set(before) == {"good/SN00"}
    assert all(after[name] == before[name] for name in before)


def test_custom_task_builder(make_config, out):
    config_path = make_config()
    config_path.write_text(
        config_path.read_text().replace("harmony.task_builder", "fitters.custom_task_builder")
    )
    harmonize(config_path)
    assert list(read_yaml(out / "harmony_tasks.yaml")) == ["good/only"]
    assert read_yaml(out / "jobs" / "good.yaml") == [["good/only"]]


def test_task_builder_with_unknown_pipeline(make_config):
    config_path = make_config()
    config_path.write_text(
        config_path.read_text().replace("harmony.task_builder", "fitters.bad_task_builder")
    )
    with pytest.raises(ValueError, match="unknown pipelines: \\['not_a_pipeline'\\]"):
        harmonize(config_path)
