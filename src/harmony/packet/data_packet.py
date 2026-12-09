from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from .harmony_packet import Packet, array_field


@dataclass(frozen=True, eq=False, kw_only=True)
class DataPacket(Packet):
    """
    N: number of image cutouts
    H: height of image cutouts (pix)
    W: width of image cutouts (pix)
    P: number of point sources
    S: number of nearby star cutouts (each belongs to one image, see nearby_star_data_index)
    Hp: height of PSF cutouts (pix, always odd)
    Wp: width of PSF cutouts (pix, always odd)
    Hs: height of nearby star cutouts (pix)
    Ws: width of nearby star cutouts (pix)
    """

    packet_key: ClassVar[str] = "data_packet"

    data: np.ndarray = array_field("N", "H", "W")
    variance: np.ndarray = array_field("N", "H", "W")
    mask: np.ndarray = array_field("N", "H", "W")
    band: str  # photometric band of all the cutouts, e.g. "r"

    instrumental_zeropoint: np.ndarray = array_field("N")
    instrumental_zeropoint_uncertainty: np.ndarray = array_field("N")
    ab_zeropoint: np.ndarray = array_field("N")
    ab_zeropoint_uncertainty: np.ndarray = array_field("N")
    gain: np.ndarray = array_field("N")
    mjd: np.ndarray = array_field("N")
    reference_image_flag: np.ndarray = array_field("N")  # bool, True = no transient

    crval: np.ndarray = array_field(2)  # ra dec
    crpix: np.ndarray = array_field("N", 2)  # 0 indexing, pixel loc of crval
    CD: np.ndarray = array_field("N", 2, 2)

    point_source_flux: np.ndarray | None = array_field("P", "N", optional=True)
    point_source_position: np.ndarray | None = array_field("P", 2, optional=True)  # ra dec

    psf: np.ndarray | None = array_field("N", "Hp", "Wp", optional=True)
    sky: np.ndarray | None = array_field("N", optional=True)
    sky_uncertainty: np.ndarray | None = array_field("N", optional=True)

    nearby_star_cutouts: np.ndarray | None = array_field("S", "Hs", "Ws", optional=True)
    nearby_star_variance: np.ndarray | None = array_field("S", "Hs", "Ws", optional=True)
    nearby_star_mask: np.ndarray | None = array_field("S", "Hs", "Ws", optional=True)
    nearby_star_positions: np.ndarray | None = array_field("S", 2, optional=True)  # ra dec
    # PSF wing corrected magnitude
    nearby_star_calibration_mag: np.ndarray | None = array_field("S", optional=True)
    nearby_star_calibration_mag_uncertainty: np.ndarray | None = array_field("S", optional=True)
    nearby_star_crval: np.ndarray | None = array_field("S", 2, optional=True)  # ra dec
    # 0 indexing, pixel loc of crval
    nearby_star_crpix: np.ndarray | None = array_field("S", 2, optional=True)
    nearby_star_CD: np.ndarray | None = array_field("S", 2, 2, optional=True)
    # index into the N images of the image each star cutout was taken from
    nearby_star_data_index: np.ndarray | None = array_field("S", optional=True)

    def __post_init__(self):
        super().__post_init__()
        if self.psf is not None and not (self.psf.shape[1] % 2 and self.psf.shape[2] % 2):
            raise ValueError(f"DataPacket.psf cutouts must have odd sizes, got {self.psf.shape}")
