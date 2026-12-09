import os
import shlex
from pathlib import Path

from .utils import TASKS_FILE, collect_status, per_pipeline, read_yaml, write_yaml


def _option(config, key, pipeline, default=None):
    value = per_pipeline(config["job_builder"].get(key), pipeline, config["steps"])
    return default if value is None else value


def plan_jobs(config) -> dict:
    """
    Split the tasks of each pipeline which have not succeeded yet (all of them if
    `rerun`) into jobs of `tasks_per_job` tasks. Job i of a pipeline runs the
    tasks in entry i of jobs/<pipeline>.yaml. Returns {pipeline: number of jobs},
    without the pipelines that have nothing left to do.
    """
    out = Path(config["output_directory"])
    tasks = read_yaml(out / TASKS_FILE)
    status = collect_status(out)
    rerun = config["job_builder"].get("rerun")
    njobs = {}
    for pipeline in config["steps"]:
        todo = [
            name
            for name, task in tasks.items()
            if task["pipeline"] == pipeline and (rerun or status[name]["status"] != "success")
        ]
        size = int(_option(config, "tasks_per_job", pipeline, 1))
        jobs = [todo[i : i + size] for i in range(0, len(todo), size)]
        if jobs:
            write_yaml(out / "jobs" / f"{pipeline}.yaml", jobs)
            (out / "logs" / pipeline).mkdir(parents=True, exist_ok=True)
            njobs[pipeline] = len(jobs)
    return njobs


def _job_body(config, pipeline, job) -> str:
    """Shell lines which enter the environment of a pipeline and run one of its jobs."""
    env_source = _option(config, "env_source", pipeline)
    source = ""
    if env_source:
        env_source = Path(env_source).expanduser().resolve()
        if not env_source.is_file():
            raise FileNotFoundError(f"env_source for pipeline {pipeline!r} not found: {env_source}")
        source = f"source {shlex.quote(str(env_source))} || exit 1\n"
    force = " --force" if config["job_builder"].get("rerun") else ""
    return (
        f"{source}python -m harmony.launch --output_directory "
        f"{shlex.quote(config['output_directory'])} --pipeline {pipeline} --job {job}{force}"
    )


def _write_run_script(config, lines):
    script = Path(config["output_directory"]) / "harmony_run.sh"
    lines = lines or ['echo "harmony: all tasks are complete, nothing to run"']
    script.write_text("#!/bin/bash\n" + "\n".join(lines) + "\n")
    os.chmod(script, 0o755)


def slurm_array_job_builder(config):
    """One slurm array job per pipeline, harmony_run.sh submits them all."""
    out = Path(config["output_directory"])
    run = []
    for pipeline, njobs in plan_jobs(config).items():
        throttle = _option(config, "max_concurrent", pipeline)
        lines = [
            "#!/bin/bash",
            f"#SBATCH --job-name={_option(config, 'job_name', pipeline, f'harmony_{pipeline}')}",
            f"#SBATCH --array=0-{njobs - 1}" + (f"%{throttle}" if throttle else ""),
            f"#SBATCH --output={out}/logs/{pipeline}/%A_%a.out",
        ]
        resources = dict(_option(config, "resources", pipeline, {}))
        if _option(config, "slurm_account", pipeline):
            resources["account"] = _option(config, "slurm_account", pipeline)
        for key, value in resources.items():
            flag = f"-{key}" if len(key) == 1 else f"--{key}"
            if value is None or value is True:  # e.g. `exclusive:` for #SBATCH --exclusive
                lines.append(f"#SBATCH {flag}")
            else:
                lines.append(f"#SBATCH {flag}{' ' if len(key) == 1 else '='}{value}")
        lines += ["", _job_body(config, pipeline, "$SLURM_ARRAY_TASK_ID")]
        script = out / "jobs" / f"{pipeline}.slurm"
        script.write_text("\n".join(lines) + "\n")
        run.append(f"sbatch {shlex.quote(str(script))}")
    _write_run_script(config, run)


def bash_job_builder(config):
    """
    For a personal computer: one bash script per pipeline, harmony_run.sh runs
    every job with at most `max_parallel` of them at once.
    """
    out = Path(config["output_directory"])
    jobs = []
    for pipeline, njobs in plan_jobs(config).items():
        log = shlex.quote(f"{out}/logs/{pipeline}/job_") + '"$1".out'
        body = _job_body(config, pipeline, '"$1"')
        script = out / "jobs" / f"{pipeline}.sh"
        script.write_text(
            "#!/bin/bash\n"
            f"# Run one job of pipeline {pipeline} in its own environment: {script.name} JOB_INDEX\n"
            f"{{\n{body}\n}} > {log} 2>&1\n"
        )
        jobs += [f"{shlex.quote(str(script))} {i}" for i in range(njobs)]
    if not jobs:
        return _write_run_script(config, [])
    job_list = out / "jobs" / "harmony_jobs.txt"
    job_list.write_text("\n".join(jobs) + "\n")
    max_parallel = int(config["job_builder"].get("max_parallel") or 1)
    # xargs exits with 123 if any job failed, and keeps going after a failure
    _write_run_script(config, [f"xargs -P {max_parallel} -L 1 bash < {shlex.quote(str(job_list))}"])
