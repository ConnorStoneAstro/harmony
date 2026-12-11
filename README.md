# harmony

Orchestrator for running several supernova light curve fitting codes on the same
datasets. Each code runs as its own jobs in its own environment; harmony builds
the list of tasks, writes the job scripts (slurm or plain bash), and tracks which
tasks finished and where their results are.

## Install

harmony must be installed in the environment you build the jobs from **and** in
the environment of every code that is run.

```bash
pip install -e /path/to/harmony
```

It needs `numpy`, `pyyaml` and `h5py`, python 3.11 or later.

## Quick start

1. Wrap your code in a `LightCurveFitter` (below) so it can be imported by a dot path.
2. Copy [src/harmony/harmony_config.yaml](src/harmony/harmony_config.yaml) and fill it in.
   It is plain yaml: unset options are `null`, and slurm times need quotes (`time: "12:00:00"`).
3. Build the tasks and job scripts, then start them:

```bash
python -m harmony.harmonize --config my_config.yaml
```

```bash
./harmony_run.sh
```

4. Check on them at any time:

```bash
python -m harmony.status --output_directory path/to/output
```

5. If some tasks failed or were killed, fix the problem and repeat step 3. Only
   the tasks which have not succeeded are put in the new jobs (`--rerun` to redo
   everything). Do not harmonize again while jobs are still queued or running,
   the job lists they read would change under them; use `harmony.status` instead.

## Wrapping a code

```python
import numpy as np
from harmony import LightCurveFitter, DataPacket, ResultPacket


class MyFitter(LightCurveFitter):
    def __init__(self, n_samples=100):  # `settings` from the config file
        self.n_samples = n_samples  # do slow one time setup here

    def run(self, data_packet: DataPacket) -> ResultPacket:  # called once per supernova
        flux, flux_err = my_code.fit(data_packet.data, data_packet.variance, data_packet.psf)
        return ResultPacket(
            point_source_flux=flux,  # (P, N)
            point_source_flux_uncertainty=flux_err,  # (P, N)
            point_source_position=np.array([data_packet.crval]),  # (P, 2)
        )
```

```yaml
steps:
  my_pipeline: [load_data, my_fitter, zeropoint_calibration, save_result]

my_fitter:
  constructor: my_package.MyFitter
  settings:
    n_samples: 500
```

A pipeline is a list of steps. Each step is built once per job as
`constructor(**settings)`, then its `run` method is called for every task of the
job. The arguments of `run` are filled in **by name** from:

| name | what it is |
| --- | --- |
| `data_path`, `save_path`, `pipeline` | the entries of the task in `harmony_tasks.yaml` |
| `task_name` | name of the task, `<pipeline>/<data file stem>` |
| `data_packet` | the `DataPacket` returned by `load_data` |
| `result_packet` | the `ResultPacket` returned by the fitter |

Table: names a step's `run` method can ask for. A step returns a packet (which is
stored under its `packet_key`, replacing an earlier one with the same key) or `None`.

`DataPacket` and `ResultPacket` list their fields and array shapes in
[data_packet.py](src/harmony/packet/data_packet.py) and
[result_packet.py](src/harmony/packet/result_packet.py). Shapes are checked when a
packet is created. Packets are saved as HDF5 with `packet.save(path)` and read
with `DataPacket.load(path)`.

`DataPacket` holds what every dataset provides. A dataset with more to offer has a
subclass, and a fitter is given whichever one the loader of the pipeline makes,
always under the name `data_packet`:

| class | adds to `DataPacket` | made by |
| --- | --- | --- |
| `DataPacket` | | `harmony.DataLoader` |
| `SurveyDataPacket` | instrumental zeropoint, gain, known point source fluxes, cutouts of nearby stars | `harmony.DataLoader` with `settings: {packet: harmony.SurveyDataPacket}` |
| `MockSceneDataPacket` | oversampled PSF and its oversampling factor, Moffat parameters of the PSF | `harmony.MockSceneLoader` |

Table: the data packets. `adds to DataPacket` are the fields only that class has,
`made by` is the `load_data` constructor which returns it. `harmony.DataLoader`
reads files saved with `packet.save(path)`, one packet per file, of the class
named by its `packet` setting. `harmony.MockSceneLoader` reads the data files of
the SMP challenge mock transient scenes as they are.

A fitter which only uses the `DataPacket` fields runs on every dataset. Use
`isinstance(data_packet, MockSceneDataPacket)` before reading the fields of a subclass.
[configs/nersc_mock_scenes_v1.yaml](configs/nersc_mock_scenes_v1.yaml) is a
config for the mock set on Perlmutter, to copy and fill in with your own fitter.
Data in yet another format needs its own loader: a `Step` whose
`run(self, data_path)` returns a `DataPacket` or a subclass of it.

`zeropoint_calibration` is not implemented yet, it passes the result through.

## Running on slurm or on your own computer

Set `job_builder: constructor:` to one of

- `harmony.slurm_array_job_builder`: one array job per pipeline, `harmony_run.sh`
  submits them with `sbatch`. `resources` holds any sbatch options,
  `max_concurrent` limits how many array elements run at once.
- `harmony.bash_job_builder`: bash scripts, `harmony_run.sh` runs them with at
  most `max_parallel` jobs at once (over all pipelines).

For both, `env_source` is a script that is sourced to enter the environment of a
pipeline, and `tasks_per_job` runs several tasks one after another in each job.
Every `job_builder` option can be a single value, or a dict with a value for each
pipeline.

To debug one task, run it by hand inside its environment:

```bash
python -m harmony.launch --output_directory path/to/output --task my_pipeline/SN2021abc --force
```

## What is written to the output directory

| path | content |
| --- | --- |
| `harmony_config_snapshot.yaml` | the config as it was read, this is what the jobs use |
| `harmony_tasks.yaml` | every task with its `pipeline`, `data_path` and `save_path` |
| `harmony_run.sh` | starts all the jobs |
| `jobs/<pipeline>.slurm` or `.sh` | job script of a pipeline |
| `jobs/<pipeline>.yaml` | the task names run by each job index |
| `logs/<pipeline>/` | output of each job (`<array job id>_<index>.out` or `job_<index>.out`) |
| `status/<pipeline>/<stem>.yaml` | status of one task, written by the task itself |
| `results/<pipeline>/<stem>.h5` | the saved `ResultPacket` |
| `harmony_task_completion.yaml` | all the statuses and their counts, updated by `harmony.status` and `harmony.harmonize` |

Table: files in the output directory. `<stem>` is the data file name without its extension.

A task status is `pending` (not started), `running`, `success` or `failed`; a
failed task records the step that failed, the error and its traceback, and a
finished task records the time taken by each step. Each task also records the computer, process id and slurm job it ran in.

A job which is killed outright (out of memory, node failure) cannot report, and
leaves its task as `running`. `harmony.status` and `harmony.harmonize` find these
and mark them `failed`: for slurm jobs by asking `squeue` whether the job is
still in the queue, otherwise by checking the process when called on the
computer which ran it. A task whose job cannot be checked from where you are
stays `running`.

## Development

```bash
pip install -e ".[dev]"
```

```bash
pre-commit install
```

After `pre-commit install`, every `git commit` runs ruff (lint and format) and
mypy on the changed files, with their default settings apart from a line length
of 100. Run them on everything with `pre-commit run --all-files`, and the tests with

```bash
python -m pytest
```
