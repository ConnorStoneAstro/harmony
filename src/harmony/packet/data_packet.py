from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from .harmony_packet import Packet, array_field


@dataclass(frozen=True, eq=False, kw_only=True)
class DataPacket(Packet):
    """
    What every dataset gives a fitter. A dataset with more to offer has its own
    subclass (SurveyDataPacket, MockSceneDataPacket), which reaches a step under
    the same name, `data_packet`.

    N: number of image cutouts
    H: height of image cutouts (pix)
    W: width of image cutouts (pix)
    P: number of point sources
    Hp: height of PSF cutouts (pix, always odd)
    Wp: width of PSF cutouts (pix, always odd)
    """

    packet_key: ClassVar[str] = "data_packet"

    data: np.ndarray = array_field("N", "H", "W")
    variance: np.ndarray = array_field("N", "H", "W")
    mask: np.ndarray = array_field("N", "H", "W")
    band: str  # photometric band of all the cutouts, e.g. "r"

    ab_zeropoint: np.ndarray = array_field("N")
    ab_zeropoint_uncertainty: np.ndarray = array_field("N")
    mjd: np.ndarray = array_field("N")
    reference_image_flag: np.ndarray = array_field("N")  # bool, True = no transient

    crval: np.ndarray = array_field(2)  # ra dec
    crpix: np.ndarray = array_field("N", 2)  # 0 indexing, pixel loc of crval
    CD: np.ndarray = array_field("N", 2, 2)

    point_source_position: np.ndarray | None = array_field("P", 2, optional=True)  # ra dec
    psf: np.ndarray | None = array_field("N", "Hp", "Wp", optional=True)
    # sky left in each cutout: zero, with the uncertainty of the subtraction, if sky subtracted
    sky: np.ndarray | None = array_field("N", optional=True)
    sky_uncertainty: np.ndarray | None = array_field("N", optional=True)
    # sky level which was already subtracted from each cutout, per pixel in the units of `data`
    subtracted_sky: np.ndarray | None = array_field("N", optional=True)

    def __post_init__(self):
        super().__post_init__()
        if self.psf is not None and not (self.psf.shape[1] % 2 and self.psf.shape[2] % 2):
            raise ValueError(f"DataPacket.psf cutouts must have odd sizes, got {self.psf.shape}")
