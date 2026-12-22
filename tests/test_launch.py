import os
import signal
import subprocess
import sys
import time

import numpy as np
import pytest
from conftest import NAMES, SRC, TESTS, make_data_packet
from fitters import SumFitter

from harmony import DataLoader, DataPacket, ResultPacket, SaveResult, Step, ZeropointCalibration
from harmony.harmonize import harmonize
from harmony.launch import build_steps, main, run_task
from harmony.utils import read_status, write_status


def launch(out, *args):
    return main(["--output_directory", str(out), *args])


## Running jobs


def test_job_runs_the_whole_pipeline(make_config, out, data_dir):
    harmonize(make_config({"good": {"scale": 2.0}}, tasks_per_job=4))
    assert launch(out, "--pipeline", "good", "--job", "0") == 0
    for name in NAMES:
        data = DataPacket.load(data_dir / f"{name}.h5")
        result = ResultPacket.load(out / "results" / "good" / f"{name}.h5")
        # the settings from the config reached the fitter
        np.testing.assert_allclose(result.point_source_flux[0], 2.0 * data.data.sum(axis=(1, 2)))
        status = read_status(out, f"good/{name}")
        assert status["status"] == "success"
        assert list(status["step_durations"]) == [
            "load_data",
            "fit_good",
            "zeropoint_calibration",
            "save_result",
        ]
        assert "failed_step" not in status and "error" not in status
        assert status["duration"] >= 0 and status["start_time"] <= status["end_time"]
        assert status["hostname"] and status["slurm_job"] is None


def test_steps_are_built_once_per_job(make_config, out):
    harmonize(make_config(tasks_per_job=4))
    launch(out, "--pipeline", "good", "--job", "0")
    assert (SumFitter.instances, SumFitter.runs) == (1, 4)


def test_job_index_selects_its_tasks(make_config, out):
    harmonize(make_config(tasks_per_job=3))
    assert launch(out, "--pipeline", "good", "--job", "1") == 0
    states = [read_status(out, f"good/{name}")["status"] for name in NAMES]
    assert states == ["pending", "pending", "pending", "success"]


def test_a_failed_task_is_recorded_and_the_job_continues(make_config, out, capsys):
    harmonize(make_config({"good": {"fail_on": ["SN1"]}}, tasks_per_job=4))
    assert launch(out, "--pipeline", "good", "--job", "0") == 1
    states = [read_status(out, f"good/{name}")["status"] for name in NAMES]
    assert states == ["success", "failed", "success", "success"]
    failed = read_status(out, "good/SN1")
    assert failed["error"] == "RuntimeError: fit diverged"
    assert failed["failed_step"] == "fit_good"
    assert 'raise RuntimeError("fit diverged")' in failed["traceback"]
    assert list(failed["step_durations"]) == ["load_data"]
    assert not (out / "results" / "good" / "SN1.h5").exists()
    assert "fit diverged" in capsys.readouterr().err  # also in the job log


def test_successful_tasks_are_skipped_unless_forced(make_config, out, capsys):
    harmonize(make_config(tasks_per_job=4))
    launch(out, "--pipeline", "good", "--job", "0")
    assert launch(out, "--pipeline", "good", "--job", "0") == 0
    assert SumFitter.runs == 4
    assert "good/SN0: already complete, skipping" in capsys.readouterr().out
    assert launch(out, "--pipeline", "good", "--job", "0", "--force") == 0
    assert SumFitter.runs == 8


def test_failed_tasks_are_retried(make_config, out):
    harmonize(make_config({"good": {"fail_on": ["SN2"]}}, tasks_per_job=4))
    launch(out, "--pipeline", "good", "--job", "0")
    harmonize(make_config(tasks_per_job=4))  # the "bug" is fixed
    assert launch(out, "--pipeline", "good", "--job", "0") == 0
    assert SumFitter.runs == 5
    status = read_status(out, "good/SN2")
    assert status["status"] == "success" and "error" not in status and "traceback" not in status


def test_run_named_tasks(make_config, out):
    harmonize(make_config({"good": None, "other": {"scale": 3.0}}))
    assert launch(out, "--task", "good/SN2", "other/SN0") == 0
    done = sorted(p.relative_to(out / "results").as_posix() for p in out.glob("results/*/*.h5"))
    assert done == ["good/SN2.h5", "other/SN0.h5"]
    assert SumFitter.instances == 2  # one fitter per pipeline


def test_slurm_job_id_is_recorded(make_config, out, monkeypatch):
    harmonize(make_config())
    monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "1234")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "7")
    launch(out, "--task", "good/SN0")
    assert read_status(out, "good/SN0")["slurm_job"] == "1234_7"


def test_canfar_session_is_recorded(make_config, out, monkeypatch):
    harmonize(make_config())
    launch(out, "--task", "good/SN0")
    assert read_status(out, "good/SN0")["canfar_session"] is None
    monkeypatch.setenv("HARMONY_CANFAR_SESSION", "harmony-good-20261214-120000-3")
    launch(out, "--task", "good/SN1")
    assert read_status(out, "good/SN1")["canfar_session"] == "harmony-good-20261214-120000-3"


def test_a_restarted_canfar_job_does_not_repeat_its_tasks(make_config, out, monkeypatch, capsys):
    """CANFAR runs a headless command again when its session was killed."""
    harmonize(make_config({"good": {"fail_on": ["SN1"]}}, tasks_per_job=4))
    monkeypatch.setenv("HARMONY_CANFAR_SESSION", "fits-1")
    # the first attempt: SN0 succeeded, SN1 failed and the job was killed during SN2
    write_status(out, "good/SN0", status="success", canfar_session="fits-1")
    write_status(out, "good/SN1", status="failed", error="fit diverged", canfar_session="fits-1")
    write_status(out, "good/SN2", status="running", canfar_session="fits-1", pid=1)
    assert launch(out, "--pipeline", "good", "--job", "0") == 1
    assert SumFitter.runs == 1  # only SN3
    assert [read_status(out, f"good/{name}")["status"] for name in NAMES] == [
        "success",
        "failed",
        "failed",
        "success",
    ]
    assert read_status(out, "good/SN1")["error"] == "fit diverged"
    assert read_status(out, "good/SN2")["error"].startswith("Killed")
    assert "good/SN2: not repeated" in capsys.readouterr().out
    # another session (a new harmonize) runs them again
    monkeypatch.setenv("HARMONY_CANFAR_SESSION", "fits-again-1")
    launch(out, "--pipeline", "good", "--job", "0")
    assert read_status(out, "good/SN2")["status"] == "success"


def test_bad_settings_fail_the_task(make_config, out):
    harmonize(make_config({"good": {"not_a_setting": 1}}))
    assert launch(out, "--task", "good/SN0") == 1
    status = read_status(out, "good/SN0")
    assert status["status"] == "failed" and "not_a_setting" in status["error"]
    assert "failed_step" not in status


def test_unimportable_step_fails_the_task(make_config, out):
    config_path = make_config()
    config_path.write_text(config_path.read_text().replace("fitters.SumFitter", "nowhere.Fitter"))
    harmonize(config_path)
    assert launch(out, "--task", "good/SN0") == 1
    assert "ModuleNotFoundError" in read_status(out, "good/SN0")["error"]


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["--pipeline", "good"],
        ["--job", "0"],
        ["--task", "good/SN9"],
        ["--task", "good/SN0", "typo"],
    ],
)
def test_bad_arguments(make_config, out, args):
    harmonize(make_config())
    with pytest.raises(SystemExit) as error:
        launch(out, *args)
    assert error.value.code == 2
    assert not (out / "status").exists()


## run_task


class Recorder(Step):
    def __init__(self):
        self.seen = None

    def run(self, task_name, data_path, pipeline, save_path, data_packet=None, **extra):
        self.seen = {
            "task_name": task_name,
            "data_path": data_path,
            "pipeline": pipeline,
            "save_path": save_path,
            "data_packet": data_packet,
            "extra": extra,
        }


class Returns(Step):
    def __init__(self, value):
        self.value = value

    def run(self):
        return self.value


def test_run_arguments_are_filled_by_name(tmp_path):
    make_data_packet().save(tmp_path / "SN.h5")
    context = {
        "task_name": "p/SN",
        "pipeline": "p",
        "data_path": tmp_path / "SN.h5",
        "save_path": "x",
    }
    first, second = Recorder(), Recorder()
    run_task(context, [("first", first), ("load", DataLoader()), ("second", second)], {})
    assert first.seen["data_packet"] is None and first.seen["extra"] == {}
    assert isinstance(second.seen["data_packet"], DataPacket)
    assert second.seen["task_name"] == "p/SN" and second.seen["data_path"] == tmp_path / "SN.h5"


def test_step_asking_for_something_unavailable(tmp_path):
    record = {}
    with pytest.raises(TypeError, match=r"Step 'save' asks for \['result_packet'\], but only"):
        run_task({"save_path": tmp_path / "r.h5"}, [("save", SaveResult())], record)
    assert record["failed_step"] == "save"


def test_step_returning_something_else():
    with pytest.raises(TypeError, match="Step 'odd' returned a dict"):
        run_task({}, [("odd", Returns({"flux": 1.0}))], {})


def test_a_returned_packet_replaces_the_earlier_one(tmp_path):
    def result(flux):
        return ResultPacket(
            point_source_flux=[[flux]],
            point_source_flux_uncertainty=[[1.0]],
            point_source_position=[[0.0, 0.0]],
        )

    steps = [("fit", Returns(result(1.0))), ("refit", Returns(result(2.0))), ("save", SaveResult())]
    record = {}
    run_task({"save_path": tmp_path / "r.h5"}, steps, record)
    assert ResultPacket.load(tmp_path / "r.h5").point_source_flux == 2.0
    assert list(record["step_durations"]) == ["fit", "refit", "save"]


def test_zeropoint_calibration_passes_the_result_through():
    result = ResultPacket(
        point_source_flux=np.ones((1, 3)),
        point_source_flux_uncertainty=np.ones((1, 3)),
        point_source_position=np.zeros((1, 2)),
    )
    assert ZeropointCalibration().run(make_data_packet(), result) is result


def test_build_steps():
    config = {
        "steps": {"p": ["load", "fit"], "q": ["load"]},
        "load": {"constructor": "harmony.DataLoader", "settings": None},
        "fit": {"constructor": "fitters.SumFitter", "settings": {"scale": 5}},
    }
    (load_name, load), (fit_name, fit) = build_steps(config, "p")
    assert (load_name, fit_name) == ("load", "fit")
    assert isinstance(load, DataLoader) and isinstance(fit, SumFitter) and fit.scale == 5
    assert len(build_steps(config, "q")) == 1


## In a real process


def test_no_warnings_when_run_as_a_module(make_config, out):
    harmonize(make_config())
    for module, args in [("launch", ["--task", "good/SN0"]), ("status", [])]:
        done = subprocess.run(
            [sys.executable, "-W", "error", "-m", f"harmony.{module}", "--output_directory", out]
            + args,
            env={**os.environ, "PYTHONPATH": f"{SRC}:{TESTS}"},
            capture_output=True,
            text=True,
            check=False,
        )
        assert done.returncode == 0, done.stderr
    assert read_status(out, "good/SN0")["status"] == "success"


def test_a_terminated_job_marks_its_task_as_failed(make_config, out):
    harmonize(make_config({"good": {"sleep": 60}}, tasks_per_job=4))
    process = subprocess.Popen(
        [sys.executable, "-m", "harmony.launch", "--output_directory", out]
        + ["--pipeline", "good", "--job", "0"],
        env={**os.environ, "PYTHONPATH": f"{SRC}:{TESTS}"},
        stderr=subprocess.DEVNULL,
    )
    deadline = time.time() + 30
    while read_status(out, "good/SN0")["status"] != "running" and time.time() < deadline:
        time.sleep(0.05)
    process.send_signal(signal.SIGTERM)
    assert process.wait(timeout=30) != 0
    status = read_status(out, "good/SN0")
    assert status["status"] == "failed" and "SIGTERM" in status["error"]
    assert read_status(out, "good/SN1")["status"] == "pending"  # the job stopped
