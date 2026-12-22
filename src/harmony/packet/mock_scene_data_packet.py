from dataclasses import dataclass

import numpy as np

from .data_packet import DataPacket
from .harmony_packet import array_field


@dataclass(frozen=True, eq=False, kw_only=True)
class MockSceneDataPacket(DataPacket):
    """
    One of the SMP challenge mock transient scenes: a DataPacket with the PSF
    model on a finer grid and as the parameters of its Moffat profile. The new
    fields have the names and conventions of the mock files, see the README.md
    of the mock set.

    Hf: height of the oversampled PSF (Hp * psf_oversampling)
    Wf: width of the oversampled PSF (Wp * psf_oversampling)
    """

    # the PSF of `psf` on pixels psf_oversampling times finer, unit sum, same centre
    psf_oversampled: np.ndarray = array_field("N", "Hf", "Wf")
    psf_oversampling: int

    # psf(dc, dr) = A / (1 + (R / rd)^2)^n, with (dc, dr) the offset from the
    # centre in data pixels along columns and rows, and
    # R^2 = u^2 + (v / q)^2, u = dc sin(pa) - dr cos(pa), v = dc cos(pa) + dr sin(pa)
    psf_moffat_n: np.ndarray = array_field("N")  # Moffat index
    psf_moffat_rd_pix: np.ndarray = array_field("N")  # scale radius on the major axis, data pixels
    psf_moffat_q: np.ndarray = array_field("N")  # axis ratio, minor / major
    psf_moffat_pa_rad: np.ndarray = array_field("N")  # angle of the major axis from the row axis

    def __post_init__(self):
        super().__post_init__()
        if self.psf is not None:
            expected = tuple(self.psf_oversampling * size for size in self.psf.shape[1:])
            if self.psf_oversampled.shape[1:] != expected:
                raise ValueError(
                    f"MockSceneDataPacket.psf_oversampled has shape {self.psf_oversampled.shape}, "
                    f"expected {expected} pixels: psf_oversampling times the psf"
                )


@dataclass(frozen=True, eq=False, kw_only=True)
class MockSceneV2DataPacket(DataPacket):
    """
    One of the SMP challenge mock transient scenes of version 2 (file format 2):
    a DataPacket whose `psf` is the pipeline's PSF model of each cutout (the
    effective PSF on the data pixels; these mocks have no oversampled PSF and no
    Moffat profile), with what the pipeline reports about that model and the
    host surface brightness measured under the transient. The new fields have
    the names and conventions of the mock files, see the README.md of the mock set.
    """

    psf_fwhm_arcsec: np.ndarray = array_field("N")  # size the pipeline reports for the PSF model
    psf_n_stars: np.ndarray = array_field("N")  # number of stars the PSF model was fitted to

    # mean of the reference images in a circular aperture at the transient (its radius below),
    # with its uncertainty. A measurement on noisy images: it can be negative on a faint host
    host_sb_nJy_arcsec2: float
    host_sb_err_nJy_arcsec2: float
    host_sb_aperture_radius_arcsec: float
