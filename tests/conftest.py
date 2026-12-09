import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from fitters import SumFitter

from harmony import DataPacket

SRC = Path(__file__).parents[1] / "src"
TESTS = Path(__file__).parent
NAMES = ["SN0", "SN1", "SN2", "SN3"]


def make_data_packet(N=3, H=8, W=6, seed=0, **fields):
    rng = np.random.default_rng(seed)
    base = {
        "data": rng.normal(size=(N, H, W)),
        "variance": np.ones((N, H, W)),
        "mask": np.zeros((N, H, W), dtype=bool),
        "band": "r",
        "instrumental_zeropoint": np.full(N, 27.0),
        "instrumental_zeropoint_uncertainty": np.full(N, 0.01),
        "ab_zeropoint": np.full(N, 31.4),
        "ab_zeropoint_uncertainty": np.full(N, 0.01),
        "gain": np.ones(N),
        "mjd": 60000.0 + np.arange(N),
        "reference_image_flag": np.arange(N) == 0,
        "crval": np.array([150.0, 2.0]),
        "crpix": np.full((N, 2), 3.0),
        "CD": np.tile(5e-5 * np.eye(2), (N, 1, 1)),
    }
    return DataPacket(**{**base, **fields})


@pytest.fixture(autouse=True)
def reset_fitter_counters():
    SumFitter.instances = SumFitter.runs = 0


@pytest.fixture
def data_dir(tmp_path):
    path = tmp_path / "data"
    for seed, name in enumerate(NAMES):
        make_data_packet(seed=seed).save(path / f"{name}.h5")
    return path


@pytest.fixture
def env_source(tmp_path):
    """Script which enters the 'environment' of the test pipelines."""
    path = tmp_path / "env.sh"
    path.write_text(
        f'export PATH="{Path(sys.executable).parent}:$PATH"\n'
        f'export PYTHONPATH="{SRC}:{TESTS}"\n'
        "export HARMONY_TEST_ENV=1\n"
    )
    return path


@pytest.fixture
def out(tmp_path):
    return tmp_path / "out"


@pytest.fixture
def make_config(tmp_path, data_dir, env_source, out):
    """
    Write a config file with one pipeline per entry of `pipelines`, a dict of
    {pipeline name: SumFitter settings}. Other arguments are job_builder options.
    """

    def make(pipelines=None, constructor="harmony.bash_job_builder", output=out, **job_options):
        pipelines = {"good": None} if pipelines is None else pipelines
        config = {
            "output_directory": str(output),
            "task_builder": {
                "constructor": "harmony.task_builder",
                "data": {"paths_dir": str(data_dir), "pattern": "*.h5"},
            },
            "job_builder": {
                "constructor": constructor,
                "env_source": str(env_source),
                **job_options,
            },
            "steps": {
                p: ["load_data", f"fit_{p}", "zeropoint_calibration", "save_result"]
                for p in pipelines
            },
            "load_data": {"constructor": "harmony.DataLoader", "settings": None},
            "zeropoint_calibration": {"constructor": "harmony.ZeropointCalibration"},
            "save_result": {"constructor": "harmony.SaveResult"},
        }
        for p, settings in pipelines.items():
            config[f"fit_{p}"] = {"constructor": "fitters.SumFitter", "settings": settings}
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump(config, sort_keys=False))
        return path

    return make


def run_script(script, path="/usr/bin:/bin"):
    """Run a generated script from a bare environment, as a fresh shell or slurm would."""
    return subprocess.run(
        ["bash", str(script)],
        env={"PATH": path},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
