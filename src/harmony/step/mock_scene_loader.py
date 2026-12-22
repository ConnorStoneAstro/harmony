from typing import Any

import h5py
import numpy as np

from ..packet.mock_scene_data_packet import MockSceneDataPacket, MockSceneV2DataPacket
from .harmony_step import Step


def _tangent_to_sky(x, y, ra0, dec0):
    """(ra, dec) in deg of a point x arcsec east and y arcsec north of (ra0, dec0) on its tangent plane."""
    xi, eta = np.deg2rad(x / 3600), np.deg2rad(y / 3600)
    ra0, dec0 = np.deg2rad(ra0), np.deg2rad(dec0)
    d = np.cos(dec0) - eta * np.sin(dec0)
    dec = np.arctan2(np.sin(dec0) + eta * np.cos(dec0), np.hypot(xi, d))
    return np.rad2deg(ra0 + np.arctan2(xi, d)) % 360, np.rad2deg(dec)


MOFFAT = ("psf_moffat_n", "psf_moffat_rd_pix", "psf_moffat_q", "psf_moffat_pa_rad")
HOST_SB = (
    "host_sb_nJy_arcsec2",
    "host_sb_err_nJy_arcsec2",
    "host_sb_aperture_radius_arcsec",
)


class MockSceneLoader(Step):
    """
    Loads a data file of the SMP challenge mock transient scenes: file format 1
    (e.g. mock_scenes_v1/data/mock_000.h5) as a MockSceneDataPacket, file format 2
    (mock_scenes_v2) as a MockSceneV2DataPacket. In both:

    - data, variance, mask, psf, mjd: as in the file. Flux is nJy per pixel,
      mask is True where a pixel is bad (data is nan there).
    - reference_image_flag: the `is_template` column.
    - ab_zeropoint: the file's zero point (31.4) for every cutout, with no
      uncertainty.
    - crval: the (ra_deg, dec_deg) of the mock, taken as the tangent point of
      its tangent plane. crpix is moved so that it is the pixel of crval in
      every cutout (the file has a different `crtan` per cutout instead), CD is
      in deg / pixel.
    - point_source_position: the one transient, at its input position.
    - sky: 0, the cutouts are sky subtracted. sky_uncertainty is the standard
      deviation of the residual sky: `sky_residual_fraction` of the sky level.
    - subtracted_sky: the sky level that was subtracted (`sky_level_nJy_pix`).

    Format 1 adds psf_oversampled, psf_oversampling and the psf_moffat_*
    parameters; format 2 (whose psf is a pipeline model of 25 x 25 pixels)
    adds psf_fwhm_arcsec, psf_n_stars and the measured host surface brightness
    (host_sb_*). All are as in the file, with the conventions of the mock
    set's README.md.
    """

    def run(self, data_path) -> MockSceneDataPacket | MockSceneV2DataPacket:
        with h5py.File(data_path, "r") as h5:
            attrs = dict(h5.attrs)
            epochs = {name: column[()] for name, column in h5["epochs"].items()}
            cd, crtan = h5["wcs/cd"][()], h5["wcs/crtan"][()]
            n = len(epochs["mjd"])
            band = attrs["band"]
            crval = np.array([attrs["ra_deg"], attrs["dec_deg"]])
            transient = _tangent_to_sky(
                attrs["transient_x_arcsec"], attrs["transient_y_arcsec"], *crval
            )
            common: dict[str, Any] = {
                "data": h5["image"][()],
                "variance": h5["variance"][()],
                "mask": h5["mask"][()],
                "band": band.decode() if isinstance(band, bytes) else band,
                "ab_zeropoint": np.full(n, attrs["zeropoint_ab_mag"]),
                "ab_zeropoint_uncertainty": np.zeros(n),
                "mjd": epochs["mjd"],
                "reference_image_flag": epochs["is_template"],
                "crval": crval,
                # (x, y) = cd @ (pixel - crpix) + crtan is zero at crpix - cd^-1 @ crtan
                "crpix": h5["wcs/crpix"][()] - np.linalg.solve(cd, crtan[..., None])[..., 0],
                "CD": cd / 3600,
                "point_source_position": np.array([transient]),
                "psf": h5["psf"][()],
                "sky": np.zeros(n),
                "sky_uncertainty": attrs["sky_residual_fraction"] * epochs["sky_level_nJy_pix"],
                "subtracted_sky": epochs["sky_level_nJy_pix"],
            }
            version = attrs.get("format_version", "1")
            if (version.decode() if isinstance(version, bytes) else str(version)).startswith("2"):
                host_sb: dict[str, Any] = {name: float(attrs[name]) for name in HOST_SB}
                return MockSceneV2DataPacket(
                    **common,
                    psf_fwhm_arcsec=epochs["psf_fwhm_arcsec"],
                    psf_n_stars=epochs["psf_n_stars"],
                    **host_sb,
                )
            return MockSceneDataPacket(
                **common,
                psf_oversampled=h5["psf_oversampled"][()],
                psf_oversampling=int(attrs["psf_oversampling"]),
                **{name: epochs[name] for name in MOFFAT},
            )
