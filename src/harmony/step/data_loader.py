from ..packet.data_packet import DataPacket
from ..utils import resolve_import
from .harmony_step import Step


class DataLoader(Step):
    """
    Loads a saved data packet. `packet` is the import dot path of the class it
    was saved from: "harmony.DataPacket" or a subclass like "harmony.SurveyDataPacket".
    """

    def __init__(self, packet: str = "harmony.DataPacket"):
        self.packet: type[DataPacket] = resolve_import(packet)

    def run(self, data_path) -> DataPacket:
        return self.packet.load(data_path)
