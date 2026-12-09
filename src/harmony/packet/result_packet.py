from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from .harmony_packet import Packet, array_field


@dataclass(frozen=True, eq=False, kw_only=True)
class ResultPacket(Packet):
    """
    P: number of point sources
    N: number of image cutouts
    S: number of nearby star cutouts (same order as in the DataPacket)
    B: number of posterior samples
    """

    packet_key: ClassVar[str] = "result_packet"

    point_source_flux: np.ndarray = array_field("P", "N")
    point_source_flux_uncertainty: np.ndarray = array_field("P", "N")
    point_source_position: np.ndarray = array_field("P", 2)  # ra dec

    point_source_flux_posterior_samples: np.ndarray | None = array_field(
        "P", "N", "B", optional=True
    )
    nearby_star_flux: np.ndarray | None = array_field("S", optional=True)
    nearby_star_flux_uncertainty: np.ndarray | None = array_field("S", optional=True)
    zeropoint: np.ndarray | None = array_field("N", optional=True)
    zeropoint_uncertainty: np.ndarray | None = array_field("N", optional=True)

    fitter_flags: dict[str, bool | int] | None = None
    chi_squared: float | None = None
    per_cutout_chi_squared: np.ndarray | None = array_field("N", optional=True)
