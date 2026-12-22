import pytest
import yaml

from harmony import target_task_builder
from harmony.harmonize import harmonize
from harmony.utils import read_yaml

TARGETS = """target,ra,dec,band,t0,t1,diaObjectId,redshift
sn1_r,150.5,2.25,r,60800,60900.5,123456789012345678,0.31
sn1_g,150.5,2.25,g,60800,60900.5,123456789012345678,0.31
sn2_r,10.0,-45.0,r,60850,60950,223456789012345678,0.1
"""


@pytest.fixture
def config(tmp_path):
    (tmp_path / "targets.csv").write_text(TARGETS)
    return {
        "output_directory": str(tmp_path / "out"),
        "task_builder": {
            "constructor": "harmony.target_task_builder",
            "targets": str(tmp_path / "targets.csv"),
        },
        "job_builder": {"constructor": "harmony.bash_job_builder", "tasks_per_job": 2},
        "steps": {"codeA": ["fit"], "codeB": ["fit"]},
        "fit": {"constructor": "fitters.SumFitter"},
    }


def test_one_task_per_pipeline_and_target(config, tmp_path):
    tasks = target_task_builder(config)
    assert list(tasks) == [
        f"{p}/{t}" for p in ("codeA", "codeB") for t in ("sn1_r", "sn1_g", "sn2_r")
    ]
    assert tasks["codeB/sn1_g"] == {
        "pipeline": "codeB",
        "target": "sn1_g",
        "ra": 150.5,
        "dec": 2.25,
        "band": "g",
        "t0": 60800.0,
        "t1": 60900.5,
        "diaObjectId": 123456789012345678,  # further columns are entries of the task too
        "redshift": 0.31,
        "save_path": str(tmp_path / "out" / "results" / "codeB" / "sn1_g.h5"),
    }


def test_harmonize_with_targets(config, tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    harmonize(path)
    out = tmp_path / "out"
    assert read_yaml(out / "harmony_tasks.yaml")["codeA/sn2_r"]["dec"] == -45.0
    assert read_yaml(out / "jobs" / "codeA.yaml") == [
        ["codeA/sn1_r", "codeA/sn1_g"],
        ["codeA/sn2_r"],
    ]


def test_errors(config, tmp_path):
    targets = tmp_path / "targets.csv"
    targets.write_text(TARGETS + "sn1_r,1,2,r,3,4,5,6\n")
    with pytest.raises(ValueError, match=r"not unique: \['sn1_r'\]"):
        target_task_builder(config)
    targets.write_text(TARGETS.replace("sn2_r", "sn2/r"))
    with pytest.raises(ValueError, match=r"used in file names.*\['sn2/r'\]"):
        target_task_builder(config)
    targets.write_text(TARGETS.replace(",t1,", ",end,"))
    with pytest.raises(ValueError, match=r"it has no \['t1'\]"):
        target_task_builder(config)
    targets.write_text("target,ra,dec,band,t0,t1\n")
    with pytest.raises(ValueError, match="No targets"):
        target_task_builder(config)
    del config["task_builder"]["targets"]
    with pytest.raises(ValueError, match="needs 'task_builder: targets:'"):
        target_task_builder(config)
