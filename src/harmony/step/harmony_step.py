from abc import ABC, abstractmethod
from typing import Any

from ..packet.harmony_packet import Packet


class Step(ABC):
    """
    One element of a pipeline. A step is built once per job as
    `constructor(**settings)` with the settings from the config file, then `run`
    is called once per task.

    The arguments of `run` are filled in by name from the entries of the task
    in harmony_tasks.yaml (`data_path`, `save_path`, `pipeline`), the
    `task_name`, and the packets returned by earlier steps under their
    `packet_key` (`data_packet`, `result_packet`). A returned packet replaces
    any earlier packet with the same key.
    """

    @abstractmethod
    def run(self, *args: Any, **kwargs: Any) -> Packet | None:
        pass
