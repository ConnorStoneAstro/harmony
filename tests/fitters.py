"""Steps and builders used by the tests, imported by dot path like a collaborator's code would be."""

import os
import time
from pathlib import Path

import numpy as np

from harmony import LightCurveFitter, ResultPacket


class SumFitter(LightCurveFitter):
    """Stand-in for a real code: the flux is `scale` times the sum of each cutout."""

    instances = 0
    runs = 0

    def __init__(self, scale=1.0, fail_on=(), sleep=0.0, trace_dir=None):
        SumFitter.instances += 1
        self.scale = scale
        self.fail_on = fail_on
        self.sleep = sleep
        self.trace_dir = trace_dir

    def run(self, data_packet, task_name):
        SumFitter.runs += 1
        start = time.time()
        time.sleep(self.sleep)
        if task_name.split("/")[1] in self.fail_on:
            raise RuntimeError("fit diverged")
        if self.trace_dir:
            trace = Path(self.trace_dir) / f"{task_name.replace('/', '_')}.txt"
            trace.parent.mkdir(parents=True, exist_ok=True)
            trace.write_text(f"{start} {time.time()}")
        return ResultPacket(
            point_source_flux=self.scale * data_packet.data.sum(axis=(1, 2))[None],
            point_source_flux_uncertainty=np.sqrt(data_packet.variance.sum(axis=(1, 2)))[None],
            point_source_position=data_packet.crval[None],
            fitter_flags={"in_env": "HARMONY_TEST_ENV" in os.environ},
        )


def custom_task_builder(config):
    data = Path(config["task_builder"]["data"]["paths_dir"])
    out = Path(config["output_directory"])
    return {
        "good/only": {
            "pipeline": "good",
            "data_path": str(data / "SN0.h5"),
            "save_path": str(out / "custom" / "only.h5"),
        }
    }


def bad_task_builder(config):
    return {"task": {"pipeline": "not_a_pipeline"}}
