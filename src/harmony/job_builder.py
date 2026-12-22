import os
import re
import shlex
import time
from pathlib import Path

from .utils import TASKS_FILE, collect_status, per_pipeline, read_yaml, write_yaml

CANFAR_MAX_REPLICAS = 256  # most replicas the canfar client accepts for one session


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


CANFAR_WAIT = r"""harmony_count() {
    # how many sessions named $1 or $1-<replica> CANFAR has not finished; nothing if it does not answer
    canfar ps --all --output json 2>/dev/null | python3 -c '
import json, sys
ended = ("Completed", "Succeeded", "Error", "Failed")
names = [str(s.get("name")) for s in json.load(sys.stdin) if s.get("status") not in ended]
print(sum(name == sys.argv[1] or name.startswith(sys.argv[1] + "-") for name in names))
' "$1" 2>/dev/null
}

harmony_create() {
    # harmony_create NAME canfar create ...: run the command, and again if CANFAR refused it (at
    # most 5 times), unless the sessions NAME were made after all (a reply lost on the way back)
    local name=$1 attempt
    shift
    for attempt in 1 2 3 4 5; do
        echo "[$(date -u +%FT%TZ)] creating $name (attempt $attempt)"
        "$@" && return 0
        sleep "${HARMONY_POLL_SECONDS:-120}"
        if [ "$(harmony_count "$name")" -gt 0 ] 2>/dev/null; then return 0; fi
    done
    echo "[$(date -u +%FT%TZ)] could not create $name: its jobs did not run"
    return 1
}

harmony_wait() {
    # block until CANFAR has no session left with the name $1 or $1-<replica>
    local quiet=0 active
    sleep "${HARMONY_POLL_SECONDS:-120}"
    while [ "$quiet" -lt 2 ]; do  # twice in a row: a new session takes a moment to be listed
        active=$(harmony_count "$1")
        if [ "$active" = 0 ]; then quiet=$((quiet + 1)); else quiet=0; fi  # no answer: keep waiting
        if [ "$quiet" -lt 2 ]; then sleep "${HARMONY_POLL_SECONDS:-120}"; fi
    done
    echo "[$(date -u +%FT%TZ)] the sessions $1 have ended"
}"""


def canfar_job_builder(config):
    """
    For the CANFAR science platform: headless sessions with a replica for each
    job, harmony_run.sh creates them with the `canfar` client. `image` is the
    container image of a pipeline, `resources` are options of `canfar create`
    (cpu, memory, gpu, ...). Harmonize inside a CANFAR session, with the data
    and the output directory under /arc.

    Without `max_concurrent` all the jobs of a pipeline are one session. With
    it they are submitted `max_concurrent` at a time, as one session after
    another: harmony_run.sh waits for the jobs of a session to end before it
    creates the next, so it has to stay running until the last one is done.
    """
    out = Path(config["output_directory"])
    stamp = time.strftime("%Y%m%d-%H%M%S")  # sessions of a new harmonize call get new names
    run = []
    for pipeline, njobs in plan_jobs(config).items():
        image = _option(config, "image", pipeline)
        if not image:
            raise ValueError(f"The canfar job builder needs an `image` for pipeline {pipeline!r}")
        batch = int(_option(config, "max_concurrent", pipeline) or njobs)
        if batch < 1:
            raise ValueError(f"max_concurrent must be at least 1, got {batch}")
        if min(batch, njobs) > CANFAR_MAX_REPLICAS:
            raise ValueError(
                f"Pipeline {pipeline!r} has {njobs} jobs, a CANFAR session has at most "
                f"{CANFAR_MAX_REPLICAS} replicas: raise tasks_per_job or set max_concurrent"
            )
        default = re.sub(r"[^A-Za-z0-9-]", "-", f"harmony-{pipeline}")
        name = f"{_option(config, 'job_name', pipeline, default)}-{stamp}"
        if not re.fullmatch(r"[A-Za-z0-9-]+", name):
            raise ValueError(f"CANFAR session names are letters, digits and hyphens: {name!r}")
        script = out / "jobs" / f"{pipeline}.sh"
        if re.search(r"\s", f"{script}{image}"):
            raise ValueError(
                f"No whitespace in the output directory or image for CANFAR: {script}, {image}"
            )
        log = f"{out}/logs/{pipeline}/${{session}}_$job.out"
        body = _job_body(config, pipeline, '"$job"')
        script.write_text(
            "#!/bin/bash\n"
            f"# Run one job of pipeline {pipeline} in a CANFAR headless session: "
            "replica i runs job offset + i - 1\n"
            f"session=${{HARMONY_SESSION:-{name}}}\n"
            f"replicas=${{HARMONY_REPLICAS:-{njobs}}}\n"
            "job=$(( ${HARMONY_JOB_OFFSET:-0} + ${REPLICA_ID:-1} - 1 ))\n"
            # the name CANFAR gives this replica, harmony.status asks for it to find killed jobs
            "export HARMONY_CANFAR_SESSION=$session\n"
            '[ "$replicas" -gt 1 ] && export HARMONY_CANFAR_SESSION=$session-$REPLICA_ID\n'
            f'echo "harmony: the output of this job goes to {log}"\n'
            f'{{\n{body}\n}} >> "{log}" 2>&1\n'
            # CANFAR runs a headless command again if it fails: the tasks report in their status files
            "exit 0\n"
        )
        options = "".join(
            f" --{key}" if value is None or value is True else f" --{key} {shlex.quote(str(value))}"
            for key, value in dict(_option(config, "resources", pipeline, {})).items()
        )
        if batch >= njobs:
            run.append(
                f"canfar create --name {name} --replicas {njobs}{options} "
                f"headless {image} -- bash {script}"
            )
            continue
        if CANFAR_WAIT not in run:
            run.insert(0, CANFAR_WAIT)
        for i, offset in enumerate(range(0, njobs, batch), start=1):
            replicas = min(batch, njobs - offset)
            session = f"{name}-b{i}"
            run.append(
                f"harmony_create {session} "
                f"canfar create --name {session} --replicas {replicas} --env HARMONY_SESSION={session} "
                f"--env HARMONY_REPLICAS={replicas} --env HARMONY_JOB_OFFSET={offset}{options} "
                f"headless {image} -- bash {script}"
            )
            run.append(f"harmony_wait {session}")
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
