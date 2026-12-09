from ..packet.data_packet import DataPacket
from .harmony_step import Step


class DataLoader(Step):
    def run(self, data_path) -> DataPacket:
        return DataPacket.load(data_path)
