from abc import abstractmethod

from ..packet.data_packet import DataPacket
from ..packet.result_packet import ResultPacket
from .harmony_step import Step


class LightCurveFitter(Step):
    """
    Thin wrapper giving a light curve fitting code a uniform interface. Subclass
    it, take the model specific settings as `__init__` arguments (they come from
    `settings` in the config file), and return the fit from `run`.
    """

    @abstractmethod
    def run(self, data_packet: DataPacket) -> ResultPacket:
        pass
