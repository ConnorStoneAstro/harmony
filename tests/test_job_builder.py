import os
import re
import subprocess

import pytest
from conftest import NAMES

from harmony.harmonize import harmonize
from harmony.utils import read_yaml, write_status

SLURM = "harmony.slurm_array_job_builder"


def slurm_script(out, pipeline="good"):
    return (out / "jobs" / f"{pipeline}.slurm").read_text().splitlines()


def assert_valid_bash(path):
    subprocess.run(["bash", "-n", str(path)], check=True)


## Splitting tasks into jobs


def test_one_task_per_job_by_default(make_config, out):
    harmonize(make_config())
    assert read_yaml(out / "jobs" / "good.yaml") == [[f"good/{name}"] for name in NAMES]


def test_tasks_per_job(make_config, out):
    harmonize(make_config(tasks_per_job=3))
    assert read_yaml(out / "jobs" / "good.yaml") == [
        ["good/SN0", "good/SN1", "good/SN2"],
        ["good/SN3"],
    ]


def test_tasks_per_job_for_each_pipeline(make_config, out):
    harmonize(make_config({"good": None, "other": None}, tasks_per_job={"other": 4}))
    assert len(read_yaml(out / "jobs" / "good.yaml")) == 4
    assert len(read_yaml(out / "jobs" / "other.yaml")) == 1


def test_only_unfinished_tasks_get_jobs(make_config, out):
    config = make_config({"good": None, "other": None}, tasks_per_job=2)
    harmonize(config)
    write_status(out, "good/SN0", status="success")
    write_status(out, "good/SN1", status="failed", error="ValueError: bad")
    write_status(out, "good/SN2", status="running")  # killed by the walltime limit
    for name in NAMES:
        write_status(out, f"other/{name}", status="success")
    os.remove(out / "jobs" / "other.yaml")
    harmonize(config)
    assert read_yaml(out / "jobs" / "good.yaml") == [["good/SN1", "good/SN2"], ["good/SN3"]]
    assert not (out / "jobs" / "other.yaml").exists()
    assert (out / "jobs" / "harmony_jobs.txt").read_text().count("\n") == 2
    assert "other" not in (out / "jobs" / "harmony_jobs.txt").read_text()


def test_rerun_includes_finished_tasks(make_config, out):
    config = make_config()
    harmonize(config)
    for name in NAMES:
        write_status(out, f"good/{name}", status="success")
    harmonize(config, rerun=True)
    assert len(read_yaml(out / "jobs" / "good.yaml")) == 4
    assert '--job "$1" --force' in (out / "jobs" / "good.sh").read_text()
    harmonize(config)
    assert "nothing to run" in (out / "harmony_run.sh").read_text()


def test_rerun_from_the_config(make_config, out):
    harmonize(make_config(constructor=SLURM, rerun=True))
    assert slurm_script(out)[-1].endswith("--job $SLURM_ARRAY_TASK_ID --force")


def test_missing_env_source(make_config, tmp_path):
    with pytest.raises(FileNotFoundError, match="env_source for pipeline 'good'"):
        harmonize(make_config(env_source=str(tmp_path / "nowhere.sh")))


## Slurm


def test_slurm_script(make_config, out, env_source):
    harmonize(make_config(constructor=SLURM))
    lines = slurm_script(out)
    assert lines == [
        "#!/bin/bash",
        "#SBATCH --job-name=harmony_good",
        "#SBATCH --array=0-3",
        f"#SBATCH --output={out}/logs/good/%A_%a.out",
        "",
        f"source {env_source} || exit 1",
        (
            f"python -m harmony.launch --output_directory {out} --pipeline good "
            "--job $SLURM_ARRAY_TASK_ID"
        ),
    ]
    assert (out / "logs" / "good").is_dir()  # slurm does not create the log directory
    assert_valid_bash(out / "jobs" / "good.slurm")


def test_slurm_options(make_config, out):
    harmonize(
        make_config(
            constructor=SLURM,
            tasks_per_job=2,
            max_concurrent=5,
            slurm_account="m1234",
            job_name="fits",
            resources={"qos": "regular", "gpus-per-task": "1:A100", "C": "gpu", "exclusive": None},
        )
    )
    lines = slurm_script(out)
    assert "#SBATCH --array=0-1%5" in lines
    assert "#SBATCH --account=m1234" in lines
    assert "#SBATCH --job-name=fits" in lines
    assert "#SBATCH --qos=regular" in lines
    assert "#SBATCH --gpus-per-task=1:A100" in lines
    assert "#SBATCH -C gpu" in lines
    assert "#SBATCH --exclusive" in lines
    assert lines.index("") > max(i for i, line in enumerate(lines) if line.startswith("#SBATCH"))


def test_slurm_options_for_each_pipeline(make_config, out, tmp_path, env_source):
    gpu_env = tmp_path / "gpu_env.sh"
    gpu_env.write_text("export GPU=1\n")
    harmony_config = make_config(
        {"cpu": None, "gpu": None},
        constructor=SLURM,
        env_source={"cpu": str(env_source), "gpu": str(gpu_env)},
        job_name={"gpu": "gpufit"},
        max_concurrent={"cpu": 20},
        slurm_account="m1234",
        resources={"cpu": {"qos": "shared"}, "gpu": {"qos": "regular", "gpus": 1}},
    )
    harmonize(harmony_config)
    cpu, gpu = slurm_script(out, "cpu"), slurm_script(out, "gpu")
    assert "#SBATCH --job-name=harmony_cpu" in cpu and "#SBATCH --job-name=gpufit" in gpu
    assert "#SBATCH --array=0-3%20" in cpu and "#SBATCH --array=0-3" in gpu
    assert "#SBATCH --qos=shared" in cpu and "#SBATCH --qos=regular" in gpu
    assert "#SBATCH --gpus=1" in gpu and not any("gpus" in line for line in cpu)
    assert f"source {env_source} || exit 1" in cpu and f"source {gpu_env} || exit 1" in gpu
    assert all("#SBATCH --account=m1234" in script for script in (cpu, gpu))
    assert (out / "harmony_run.sh").read_text().splitlines() == [
        "#!/bin/bash",
        f"sbatch {out}/jobs/cpu.slurm",
        f"sbatch {out}/jobs/gpu.slurm",
    ]
    assert os.access(out / "harmony_run.sh", os.X_OK)


def test_slurm_quoted_walltime(make_config, out):
    config_path = make_config(constructor=SLURM, resources={"time": "12:00:00"})
    assert "time: '12:00:00'" in config_path.read_text()
    harmonize(config_path)
    assert "#SBATCH --time=12:00:00" in slurm_script(out)


def test_slurm_without_env_source(make_config, out):
    harmonize(make_config(constructor=SLURM, env_source=None))
    assert not any(line.startswith("source") for line in slurm_script(out))


def test_slurm_nothing_to_run(make_config, out):
    config = make_config(constructor=SLURM)
    harmonize(config)
    for name in NAMES:
        write_status(out, f"good/{name}", status="success")
    harmonize(config)
    assert "sbatch" not in (out / "harmony_run.sh").read_text()
    assert "nothing to run" in (out / "harmony_run.sh").read_text()


## Bash


def test_bash_scripts(make_config, out, env_source):
    harmonize(make_config({"good": None, "other": None}, tasks_per_job=2, max_parallel=3))
    assert (out / "jobs" / "good.sh").read_text().splitlines() == [
        "#!/bin/bash",
        "# Run one job of pipeline good in its own environment: good.sh JOB_INDEX",
        "{",
        f"source {env_source} || exit 1",
        f'python -m harmony.launch --output_directory {out} --pipeline good --job "$1"',
        f'}} > {out}/logs/good/job_"$1".out 2>&1',
    ]
    assert (out / "jobs" / "harmony_jobs.txt").read_text().splitlines() == [
        f"{out}/jobs/good.sh 0",
        f"{out}/jobs/good.sh 1",
        f"{out}/jobs/other.sh 0",
        f"{out}/jobs/other.sh 1",
    ]
    assert (out / "harmony_run.sh").read_text().splitlines() == [
        "#!/bin/bash",
        f"xargs -P 3 -L 1 bash < {out}/jobs/harmony_jobs.txt",
    ]
    assert os.access(out / "harmony_run.sh", os.X_OK)
    for script in ("jobs/good.sh", "jobs/other.sh", "harmony_run.sh"):
        assert_valid_bash(out / script)
    assert (out / "logs" / "good").is_dir() and (out / "logs" / "other").is_dir()


def test_bash_runs_one_job_at_a_time_by_default(make_config, out):
    harmonize(make_config())
    assert "xargs -P 1 " in (out / "harmony_run.sh").read_text()


## CANFAR

CANFAR = "harmony.canfar_job_builder"
IMAGE = "images.canfar.net/skaha/astroml:24.07"


def canfar_name(out, pipeline="good"):
    """The session name of a pipeline, taken from harmony_run.sh: <job name>-<date>-<time>."""
    for line in (out / "harmony_run.sh").read_text().splitlines():
        if line.endswith(f"jobs/{pipeline}.sh"):
            return line.split()[line.split().index("--name") + 1]
    raise AssertionError(f"no session is created for {pipeline}")


def test_canfar_scripts(make_config, out, env_source):
    harmonize(make_config(constructor=CANFAR, image=IMAGE, tasks_per_job=2))
    name = canfar_name(out)
    assert re.fullmatch(r"harmony-good-\d{8}-\d{6}", name)
    assert (out / "harmony_run.sh").read_text().splitlines() == [
        "#!/bin/bash",
        f"canfar create --name {name} --replicas 2 headless {IMAGE} -- bash {out}/jobs/good.sh",
    ]
    log = f"{out}/logs/good/${{session}}_$job.out"
    assert (out / "jobs" / "good.sh").read_text().splitlines()[2:] == [
        f"session=${{HARMONY_SESSION:-{name}}}",
        "replicas=${HARMONY_REPLICAS:-2}",
        "job=$(( ${HARMONY_JOB_OFFSET:-0} + ${REPLICA_ID:-1} - 1 ))",
        "export HARMONY_CANFAR_SESSION=$session",
        '[ "$replicas" -gt 1 ] && export HARMONY_CANFAR_SESSION=$session-$REPLICA_ID',
        f'echo "harmony: the output of this job goes to {log}"',
        "{",
        f"source {env_source} || exit 1",
        f'python -m harmony.launch --output_directory {out} --pipeline good --job "$job"',
        f'}} >> "{log}" 2>&1',
        "exit 0",  # CANFAR runs a failed headless command again
    ]
    assert (out / "logs" / "good").is_dir()
    assert_valid_bash(out / "jobs" / "good.sh")
    assert_valid_bash(out / "harmony_run.sh")


def test_canfar_options_for_each_pipeline(make_config, out):
    harmonize(
        make_config(
            {"cpu_code": None, "gpu.code": None},
            constructor=CANFAR,
            env_source=None,
            tasks_per_job={"cpu_code": 4, "gpu.code": 1},
            image={"cpu_code": IMAGE, "gpu.code": "images.canfar.net/proj/fit:1.2"},
            job_name={"gpu.code": "gpufit"},
            resources={
                "cpu_code": {"cpu": 8, "memory": 32},
                "gpu.code": {"gpu": 1, "private": None},
            },
        )
    )
    cpu, gpu = canfar_name(out, "cpu_code"), canfar_name(out, "gpu.code")
    # session names only take letters, digits and hyphens
    assert cpu.startswith("harmony-cpu-code-2") and gpu.startswith("gpufit-2")
    run = (out / "harmony_run.sh").read_text().splitlines()[1:]
    assert run == [
        (
            f"canfar create --name {cpu} --replicas 1 --cpu 8 --memory 32 "
            f"headless {IMAGE} -- bash {out}/jobs/cpu_code.sh"
        ),
        (
            f"canfar create --name {gpu} --replicas 4 --gpu 1 --private "
            f"headless images.canfar.net/proj/fit:1.2 -- bash {out}/jobs/gpu.code.sh"
        ),
    ]
    # a single replica keeps the name of the session, several get -1, -2, ...
    script = (out / "jobs" / "cpu_code.sh").read_text()
    assert f"session=${{HARMONY_SESSION:-{cpu}}}\nreplicas=${{HARMONY_REPLICAS:-1}}\n" in script
    script = (out / "jobs" / "gpu.code.sh").read_text()
    assert f"session=${{HARMONY_SESSION:-{gpu}}}\nreplicas=${{HARMONY_REPLICAS:-4}}\n" in script
    assert "source" not in script


def test_canfar_batches(make_config, out):
    """With max_concurrent the jobs are submitted as one session after another."""
    harmonize(make_config(constructor=CANFAR, image=IMAGE, max_concurrent=3, resources={"gpu": 1}))
    run = (out / "harmony_run.sh").read_text()
    assert_valid_bash(out / "harmony_run.sh")
    lines = [
        line for line in run.splitlines() if line.startswith(("harmony_create ", "harmony_wait "))
    ]
    name = lines[0].split()[1].removesuffix("-b1")
    assert re.fullmatch(r"harmony-good-\d{8}-\d{6}", name)
    tail = f"--gpu 1 headless {IMAGE} -- bash {out}/jobs/good.sh"
    assert lines == [
        (
            f"harmony_create {name}-b1 canfar create --name {name}-b1 --replicas 3 --env HARMONY_SESSION={name}-b1 "
            f"--env HARMONY_REPLICAS=3 --env HARMONY_JOB_OFFSET=0 {tail}"
        ),
        f"harmony_wait {name}-b1",
        (
            f"harmony_create {name}-b2 canfar create --name {name}-b2 --replicas 1 --env HARMONY_SESSION={name}-b2 "
            f"--env HARMONY_REPLICAS=1 --env HARMONY_JOB_OFFSET=3 {tail}"
        ),
        f"harmony_wait {name}-b2",
    ]
    assert run.count("harmony_wait() {") == run.count("harmony_create() {") == 1
    # jobs which fit in one batch are one session, as without max_concurrent
    harmonize(make_config(constructor=CANFAR, image=IMAGE, max_concurrent=4))
    assert "harmony_wait" not in (out / "harmony_run.sh").read_text()
    with pytest.raises(ValueError, match="max_concurrent must be at least 1"):
        harmonize(make_config(constructor=CANFAR, image=IMAGE, max_concurrent=-1))


def test_canfar_rerun(make_config, out):
    harmonize(make_config(constructor=CANFAR, image=IMAGE, rerun=True))
    assert '--job "$job" --force\n' in (out / "jobs" / "good.sh").read_text()


def test_canfar_errors(make_config, out, tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="needs an `image` for pipeline 'good'"):
        harmonize(make_config(constructor=CANFAR))
    with pytest.raises(ValueError, match="letters, digits and hyphens: 'my_fits-"):
        harmonize(make_config(constructor=CANFAR, image=IMAGE, job_name="my_fits"))
    with pytest.raises(ValueError, match="No whitespace"):
        harmonize(make_config(constructor=CANFAR, image=IMAGE, output=tmp_path / "my runs"))
    monkeypatch.setattr("harmony.job_builder.CANFAR_MAX_REPLICAS", 3)
    with pytest.raises(ValueError, match="has 4 jobs.*at most 3 replicas: raise tasks_per_job"):
        harmonize(make_config(constructor=CANFAR, image=IMAGE))
    harmonize(make_config(constructor=CANFAR, image=IMAGE, max_concurrent=2))  # batches of 2 fit
    harmonize(make_config(constructor=CANFAR, image=IMAGE, tasks_per_job=2))  # 2 jobs fit


def test_canfar_nothing_to_run(make_config, out):
    config = make_config(constructor=CANFAR, image=IMAGE)
    harmonize(config)
    for name in NAMES:
        write_status(out, f"good/{name}", status="success")
    harmonize(config)
    assert "canfar" not in (out / "harmony_run.sh").read_text()
