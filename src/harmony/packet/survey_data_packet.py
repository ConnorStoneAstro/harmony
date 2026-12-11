from dataclasses import dataclass

import numpy as np

from .data_packet import DataPacket
from .harmony_packet import array_field


@dataclass(frozen=True, eq=False, kw_only=True)
class SurveyDataPacket(DataPacket):
    """
    Cutouts of a real survey: a DataPacket with the instrumental calibration and
    cutouts of nearby stars to calibrate the zeropoint with.

    S: number of nearby star cutouts (each belongs to one image, see nearby_star_data_index)
    Hs: height of nearby star cutouts (pix)
    Ws: width of nearby star cutouts (pix)
    """

    instrumental_zeropoint: np.ndarray = array_field("N")
    instrumental_zeropoint_uncertainty: np.ndarray = array_field("N")
    gain: np.ndarray = array_field("N")

    point_source_flux: np.ndarray | None = array_field("P", "N", optional=True)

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
