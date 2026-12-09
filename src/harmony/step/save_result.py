from pathlib import Path

from ..packet.result_packet import ResultPacket
from .harmony_step import Step


class SaveResult(Step):
    def run(self, save_path: Path, result_packet: ResultPacket):
        result_packet.save(save_path)
