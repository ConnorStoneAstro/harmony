from ..packet.data_packet import DataPacket
from ..packet.result_packet import ResultPacket
from .harmony_step import Step


class ZeropointCalibration(Step):
    """
    NOT IMPLEMENTED: placeholder which passes the result through unchanged.

    Intended to turn the fitted nearby star fluxes and their calibration
    magnitudes into `zeropoint` and `zeropoint_uncertainty`, returning an
    updated packet with `dataclasses.replace(result_packet, zeropoint=...)`.
    """

    def run(self, data_packet: DataPacket, result_packet: ResultPacket) -> ResultPacket:
        return result_packet
