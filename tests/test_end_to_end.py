"""Build with harmonize, then really execute the generated scripts."""

import os

import numpy as np
from conftest import NAMES, run_script

from harmony import DataPacket, ResultPacket
from harmony.harmonize import harmonize
from harmony.harmonize import main as harmonize_main
from harmony.status import main as status_main
from harmony.utils import read_status, read_yaml, write_status

FAKE_SBATCH = """#!/bin/bash
# Stand-in for sbatch: run every element of the array, one after another
last=$(sed -n 's/^#SBATCH --array=0-\\([0-9]*\\).*/\\1/p' "$1")
for i in $(seq 0 "$last"); do
    log=$(sed -n 's/^#SBATCH --output=//p' "$1" | sed "s/%A/42/; s/%a/$i/")
    SLURM_ARRAY_JOB_ID=42 SLURM_ARRAY_TASK_ID=$i bash "$1" > "$log" 2>&1
done
exit 0  # submitting succeeded, whatever the jobs did
"""


def states(out, pipeline):
    return [read_status(out, f"{pipeline}/{name}")["status"] for name in NAMES]


def test_bash_run(make_config, out, data_dir, capsys):
    harmonize(make_config({"codeA": {"scale": 1.0}, "codeB": {"scale": 10.0}}, max_parallel=2))
    done = run_script(out / "harmony_run.sh")
    assert done.returncode == 0, done.stderr
    for name in NAMES:
        truth = DataPacket.load(data_dir / f"{name}.h5").data.sum(axis=(1, 2))
        a = ResultPacket.load(out / "results" / "codeA" / f"{name}.h5")
        b = ResultPacket.load(out / "results" / "codeB" / f"{name}.h5")
        np.testing.assert_allclose(a.point_source_flux[0], truth)
        np.testing.assert_allclose(b.point_source_flux[0], 10 * truth)
        assert a.fitter_flags == {"in_env": True}  # env_source was sourced by the job
    assert states(out, "codeA") == states(out, "codeB") == ["success"] * 4
    log = (out / "logs" / "codeA" / "job_2.out").read_text()
    assert "[harmony] codeA/SN2: start" in log and "[harmony] codeA/SN2: success" in log

    assert status_main(["--output_directory", str(out)]) == 0
    printed = capsys.readouterr().out.splitlines()
    assert printed[0].split() == ["pipeline", "pending", "running", "success", "failed"]
    assert printed[1].split() == ["codeA", "0", "0", "4", "0"]
    assert printed[2].split() == ["codeB", "0", "0", "4", "0"]
    completion = read_yaml(out / "harmony_task_completion.yaml")
    assert completion["summary"]["codeB"] == {"pending": 0, "running": 0, "success": 4, "failed": 0}
    assert list(completion["tasks"]) == list(read_yaml(out / "harmony_tasks.yaml"))
    assert completion["tasks"]["codeA/SN3"]["status"] == "success"


def test_failures_are_reported_then_rerun(make_config, out, capsys):
    config = make_config({"good": None, "bad": {"fail_on": ["SN1", "SN3"]}}, max_parallel=4)
    harmonize(config)
    done = run_script(out / "harmony_run.sh")
    assert done.returncode == 123  # xargs: some job failed, but all of them ran
    assert states(out, "good") == ["success"] * 4
    assert states(out, "bad") == ["success", "failed", "success", "failed"]
    assert "RuntimeError: fit diverged" in (out / "logs" / "bad" / "job_1.out").read_text()

    status_main(["--output_directory", str(out)])
    printed = capsys.readouterr().out
    assert "FAILED bad/SN1 [fit_bad]: RuntimeError: fit diverged" in printed
    assert "FAILED bad/SN3 [fit_bad]: RuntimeError: fit diverged" in printed
    summary = read_yaml(out / "harmony_task_completion.yaml")["summary"]
    assert summary["bad"] == {"pending": 0, "running": 0, "success": 2, "failed": 2}

    # fix the fitter, harmonize again: only the two failed tasks are run
    first_results = (out / "results" / "bad" / "SN0.h5").stat().st_mtime_ns
    harmonize(make_config({"good": None, "bad": None}, max_parallel=4))
    assert read_yaml(out / "jobs" / "bad.yaml") == [["bad/SN1"], ["bad/SN3"]]
    assert (out / "jobs" / "harmony_jobs.txt").read_text().count("\n") == 2
    assert run_script(out / "harmony_run.sh").returncode == 0
    assert states(out, "bad") == ["success"] * 4
    assert (out / "results" / "bad" / "SN0.h5").stat().st_mtime_ns == first_results

    harmonize(make_config({"good": None, "bad": None}))
    done = run_script(out / "harmony_run.sh")
    assert done.returncode == 0 and "nothing to run" in done.stdout


def test_bash_limits_the_number_of_parallel_jobs(make_config, out, tmp_path):
    trace = tmp_path / "trace"
    settings = {"sleep": 0.5, "trace_dir": str(trace)}
    harmonize(make_config({"a": settings, "b": settings}, max_parallel=2))
    assert run_script(out / "harmony_run.sh").returncode == 0
    spans = [tuple(map(float, p.read_text().split())) for p in trace.iterdir()]
    assert len(spans) == 8
    most = max(sum(s <= start < e for s, e in spans) for start, _ in spans)
    assert most == 2


def test_bash_run_in_a_directory_with_spaces(make_config, tmp_path):
    out = tmp_path / "my runs" / "it's a test"
    harmonize(make_config(output=out, tasks_per_job=2))
    done = run_script(out / "harmony_run.sh")
    assert done.returncode == 0, done.stderr
    assert states(out, "good") == ["success"] * 4
    assert sorted(p.name for p in (out / "logs" / "good").iterdir()) == ["job_0.out", "job_1.out"]


def test_broken_environment_fails_the_job(make_config, out, env_source):
    harmonize(make_config())
    env_source.write_text("return 3\n")
    assert run_script(out / "harmony_run.sh").returncode == 123
    assert states(out, "good") == ["pending"] * 4


def test_slurm_run_with_a_stand_in_sbatch(make_config, out, tmp_path):
    sbatch = tmp_path / "bin" / "sbatch"
    sbatch.parent.mkdir()
    sbatch.write_text(FAKE_SBATCH)
    os.chmod(sbatch, 0o755)
    harmonize(
        make_config(
            {"codeA": None, "codeB": {"fail_on": ["SN3"]}},
            constructor="harmony.slurm_array_job_builder",
            tasks_per_job=3,
            resources={"qos": "debug", "time": "00:10:00"},
        )
    )
    done = run_script(out / "harmony_run.sh", path=f"{sbatch.parent}:/usr/bin:/bin")
    assert done.returncode == 0, done.stderr
    assert states(out, "codeA") == ["success"] * 4
    assert states(out, "codeB") == ["success", "success", "success", "failed"]
    assert read_status(out, "codeA/SN1")["slurm_job"] == "42_0"
    assert read_status(out, "codeA/SN3")["slurm_job"] == "42_1"
    assert "[harmony] codeA/SN3: success" in (out / "logs" / "codeA" / "42_1.out").read_text()
    assert ResultPacket.load(out / "results" / "codeA" / "SN3.h5").fitter_flags == {"in_env": True}


def test_harmonize_command(make_config, out, capsys):
    config = make_config({"good": None, "other": None})
    assert harmonize_main(["--config", str(config)]) == 0
    printed = capsys.readouterr().out
    assert f"Start the jobs with: {out / 'harmony_run.sh'}" in printed
    assert "WARNING" not in printed
    for name in ("harmony_config_snapshot.yaml", "harmony_tasks.yaml", "harmony_run.sh"):
        assert (out / name).is_file()
    assert read_yaml(out / "harmony_task_completion.yaml")["summary"]["good"]["pending"] == 4
    snapshot = read_yaml(out / "harmony_config_snapshot.yaml")
    assert snapshot["output_directory"] == str(out) and snapshot["fit_other"]["settings"] is None

    write_status(out, "good/SN0", status="running")
    harmonize_main(["--config", str(config)])
    assert "WARNING: some tasks are marked as running" in capsys.readouterr().out

    for name in NAMES:
        write_status(out, f"good/{name}", status="success")
    harmonize_main(["--config", str(config), "--rerun"])
    assert len(read_yaml(out / "jobs" / "good.yaml")) == 4
