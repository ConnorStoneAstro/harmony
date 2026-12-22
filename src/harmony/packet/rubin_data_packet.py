from dataclasses import dataclass

import numpy as np

from .data_packet import DataPacket
from .harmony_packet import array_field


@dataclass(frozen=True, eq=False, kw_only=True)
class RubinDataPacket(DataPacket):
    """
    Cutouts of Rubin visit images of one band around one position, as
    harmony.RubinButlerLoader reads them from a Butler: a DataPacket with the
    visit each cutout comes from and the image quality the pipeline measured.

    - data, variance: nJy and nJy^2 per pixel (ab_zeropoint is 31.4), with the
      sky subtracted by the pipeline. Zero where the pipeline gives no finite
      value, such pixels are masked.
    - mask: True where a pixel is not to be used.
    - crval: the position that was asked for, crpix its pixel in each cutout.
    - reference_image_flag: True for the cutouts outside `transient_window`.
    - psf: the pipeline's PSF model at the position, on the pixels of the
      detector (an effective PSF), unit sum.
    - sky: 0. subtracted_sky: the sky level the pipeline subtracted.
    """

    transient_window: np.ndarray = array_field(2)  # mjd (TAI): start and end of the transient
    visit: np.ndarray = array_field("N")  # visit id of each cutout
    detector: np.ndarray = array_field("N")  # detector (CCD) of each cutout
    psf_fwhm: np.ndarray = array_field(
        "N"
    )  # arcsec, from the summary statistics of the visit image
    limiting_magnitude: np.ndarray = array_field("N")  # 5 sigma point source depth (AB mag), same
