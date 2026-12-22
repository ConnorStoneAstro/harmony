import dataclasses

import h5py
import numpy as np
import pytest

from harmony import DataPacket, MockSceneDataPacket, MockSceneLoader, MockSceneV2DataPacket
from harmony.harmonize import harmonize
from harmony.launch import main
from harmony.packet.result_packet import ResultPacket
from harmony.step.mock_scene_loader import MOFFAT

N, H, W = 4, 9, 7
TRANSIENT = np.array([0.3, -0.2])  # arcsec east, north of the tangent point


def write_mock(path, transient=TRANSIENT, seed=0):
    """A data file in the layout of mock_scenes_v1/data/mock_XXX.h5, with made up values."""
    rng = np.random.default_rng(seed)
    angle = rng.uniform(0, 2 * np.pi, N)
    # 0.2 arcsec pixels, rotated differently in each epoch, with the east axis flipped
    cd = 0.2 * np.array([[np.cos(angle), np.sin(angle)], [np.sin(angle), -np.cos(angle)]])
    cd = cd.transpose(2, 0, 1)
    crpix = np.tile([(W - 1) / 2, (H - 1) / 2], (N, 1))
    crtan = rng.normal(0, 0.1, (N, 2))
    # the file's own statement of where the transient is, from the documented WCS
    pixel = crpix + np.linalg.solve(cd, (transient - crtan)[..., None])[..., 0]
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as h5:
        h5.attrs.update(
            band="i",
            ra_deg=149.0,
            dec_deg=-36.5,
            zeropoint_ab_mag=31.4,
            sky_residual_fraction=0.01,
            psf_oversampling=np.int64(3),
            transient_x_arcsec=transient[0],
            transient_y_arcsec=transient[1],
        )
        h5["image"] = rng.normal(size=(N, H, W)).astype("float32")
        h5["variance"] = np.ones((N, H, W), dtype="float32")
        h5["mask"] = np.zeros((N, H, W), dtype=bool)
        h5["psf"] = np.full((N, 5, 5), 1 / 25)
        h5["psf_oversampled"] = np.full((N, 15, 15), 1 / 225)
        h5["epochs/mjd"] = 62000.0 + np.arange(N)
        h5["epochs/is_template"] = np.arange(N) < 2
        h5["epochs/sky_level_nJy_pix"] = 300.0 + np.arange(N)
        h5["epochs/transient_col"], h5["epochs/transient_row"] = pixel.T
        h5["epochs/five_sigma_depth_mag"] = np.full(N, 24.0)  # a column the packet does not take
        for i, name in enumerate(MOFFAT):
            h5[f"epochs/{name}"] = i + rng.uniform(size=N)
        h5["wcs/cd"], h5["wcs/crpix"], h5["wcs/crtan"] = cd, crpix, crtan
    return pixel


def write_mock_v2(path, **kwargs):
    """The same in the layout of mock_scenes_v2: a pipeline PSF model with its size and
    star count, no oversampled PSF or Moffat parameters, the measured host surface brightness."""
    pixel = write_mock(path, **kwargs)
    with h5py.File(path, "a") as h5:
        del h5["psf_oversampled"], h5.attrs["psf_oversampling"]
        for name in MOFFAT:
            del h5[f"epochs/{name}"]
        h5.attrs.update(
            format_version="2.0",
            host_sb_nJy_arcsec2=-12.5,  # a faint host can measure negative
            host_sb_err_nJy_arcsec2=40.0,
            host_sb_aperture_radius_arcsec=1.3,
            host_sb_mag_arcsec2=np.nan,  # an attribute the packet does not take
        )
        h5["epochs/psf_fwhm_arcsec"] = 0.9 + 0.1 * np.arange(N)
        h5["epochs/psf_n_stars"] = 100 + np.arange(N)
    return pixel


def test_fields(tmp_path):
    write_mock(tmp_path / "mock_000.h5")
    packet = MockSceneLoader().run(tmp_path / "mock_000.h5")
    with h5py.File(tmp_path / "mock_000.h5") as h5:
        np.testing.assert_array_equal(packet.data, h5["image"])
        np.testing.assert_array_equal(packet.psf, h5["psf"])
    assert packet.band == "i"
    assert packet.mask.dtype == bool
    np.testing.assert_array_equal(packet.mjd, 62000.0 + np.arange(N))
    np.testing.assert_array_equal(packet.reference_image_flag, [True, True, False, False])
    np.testing.assert_array_equal(packet.ab_zeropoint, 31.4)
    np.testing.assert_array_equal(packet.ab_zeropoint_uncertainty, 0)
    np.testing.assert_array_equal(packet.sky, 0)
    np.testing.assert_array_equal(packet.subtracted_sky, 300.0 + np.arange(N))
    np.testing.assert_allclose(packet.sky_uncertainty, 0.01 * packet.subtracted_sky)
    assert type(packet) is MockSceneDataPacket and isinstance(packet, DataPacket)


def test_psf_fields(tmp_path):
    write_mock(tmp_path / "mock_000.h5")
    packet = MockSceneLoader().run(tmp_path / "mock_000.h5")
    assert packet.psf.shape == (N, 5, 5) and packet.psf_oversampled.shape == (N, 15, 15)
    assert packet.psf_oversampling == 3 and type(packet.psf_oversampling) is int
    with h5py.File(tmp_path / "mock_000.h5") as h5:
        np.testing.assert_array_equal(packet.psf_oversampled, h5["psf_oversampled"])
        for i, name in enumerate(MOFFAT):
            np.testing.assert_array_equal(getattr(packet, name), h5["epochs"][name])
            assert ((getattr(packet, name) >= i) & (getattr(packet, name) < i + 1)).all()
    # the packet saves and loads like any other
    packet.save(tmp_path / "packet.h5")
    loaded = MockSceneDataPacket.load(tmp_path / "packet.h5")
    np.testing.assert_array_equal(loaded.psf_moffat_pa_rad, packet.psf_moffat_pa_rad)


def test_format_2(tmp_path):
    """A mock_scenes_v2 file gives a MockSceneV2DataPacket: the fields every mock has, read
    as from a format 1 file, and those of its own."""
    pixel = write_mock_v2(tmp_path / "v2" / "mock_000.h5")
    write_mock(tmp_path / "v1" / "mock_000.h5")
    packet = MockSceneLoader().run(tmp_path / "v2" / "mock_000.h5")
    first = MockSceneLoader().run(tmp_path / "v1" / "mock_000.h5")
    assert type(packet) is MockSceneV2DataPacket and isinstance(packet, DataPacket)
    assert type(first) is MockSceneDataPacket and not hasattr(packet, "psf_oversampled")
    for f in dataclasses.fields(DataPacket):
        np.testing.assert_array_equal(getattr(packet, f.name), getattr(first, f.name))
    np.testing.assert_allclose(packet.psf_fwhm_arcsec, 0.9 + 0.1 * np.arange(N))
    np.testing.assert_array_equal(packet.psf_n_stars, 100 + np.arange(N))
    assert (packet.host_sb_nJy_arcsec2, packet.host_sb_err_nJy_arcsec2) == (-12.5, 40.0)
    assert packet.host_sb_aperture_radius_arcsec == 1.3
    offset = (packet.point_source_position[0] - packet.crval) * [np.cos(np.deg2rad(-36.5)), 1]
    found = packet.crpix + np.linalg.solve(packet.CD, np.tile(offset, (N, 1))[..., None])[..., 0]
    np.testing.assert_allclose(found, pixel, atol=1e-5)
    packet.save(tmp_path / "packet.h5")
    loaded = MockSceneV2DataPacket.load(tmp_path / "packet.h5")
    for f in dataclasses.fields(MockSceneV2DataPacket):
        np.testing.assert_array_equal(getattr(packet, f.name), getattr(loaded, f.name))
    assert type(loaded.host_sb_nJy_arcsec2) is float
    with pytest.raises(TypeError, match="host_sb_nJy_arcsec2"):
        base = {f.name: getattr(first, f.name) for f in dataclasses.fields(DataPacket)}
        MockSceneV2DataPacket(**base)


def test_wcs(tmp_path):
    """The packet's (crval, crpix, CD) puts the transient on the pixel the file says it is on."""
    pixel = write_mock(tmp_path / "mock_000.h5")
    packet = MockSceneLoader().run(tmp_path / "mock_000.h5")
    np.testing.assert_array_equal(packet.crval, [149.0, -36.5])
    assert packet.point_source_position.shape == (1, 2)
    ra, dec = packet.point_source_position[0]
    # small offsets from crval: the tangent plane is flat to far better than the tolerance
    offset = np.array([(ra - 149.0) * np.cos(np.deg2rad(-36.5)), dec + 36.5])  # deg east, north
    np.testing.assert_allclose(offset * 3600, TRANSIENT, atol=1e-6)
    found = packet.crpix + np.linalg.solve(packet.CD, np.tile(offset, (N, 1))[..., None])[..., 0]
    np.testing.assert_allclose(found, pixel, atol=1e-5)


def test_transient_at_the_tangent_point(tmp_path):
    """As in mock_scenes_v1: crpix is then the transient's pixel in every cutout."""
    pixel = write_mock(tmp_path / "mock_000.h5", transient=np.zeros(2))
    packet = MockSceneLoader().run(tmp_path / "mock_000.h5")
    np.testing.assert_allclose(packet.point_source_position, [[149.0, -36.5]], atol=1e-12)
    np.testing.assert_allclose(packet.crpix, pixel, atol=1e-10)


def test_tangent_plane_far_from_the_tangent_point(tmp_path):
    """One degree north of (149, 89) on the tangent plane is the pole."""
    from harmony.step.mock_scene_loader import _tangent_to_sky

    _, dec = _tangent_to_sky(0.0, np.rad2deg(np.tan(np.deg2rad(1.0))) * 3600, 149.0, 89.0)
    assert dec == pytest.approx(90.0, abs=1e-6)
    ra, dec = _tangent_to_sky(np.rad2deg(np.tan(np.deg2rad(2.0))) * 3600, 0.0, 359.0, 0.0)
    assert (ra, dec) == pytest.approx((1.0, 0.0), abs=1e-9)


def test_pipeline_on_mock_files(make_config, out, tmp_path):
    for i in range(2):
        write_mock(tmp_path / "mocks" / f"mock_{i:03d}.h5", seed=i)
    config = make_config({"good": {"scale": 2.0}}, tasks_per_job=2)
    text = config.read_text().replace("harmony.DataLoader", "harmony.MockSceneLoader")
    config.write_text(text.replace(str(tmp_path / "data"), str(tmp_path / "mocks")))
    harmonize(config)
    assert main(["--output_directory", str(out), "--pipeline", "good", "--job", "0"]) == 0
    for i in range(2):
        with h5py.File(tmp_path / "mocks" / f"mock_{i:03d}.h5") as h5:
            expected = 2.0 * h5["image"][()].sum(axis=(1, 2))
        result = ResultPacket.load(out / "results" / "good" / f"mock_{i:03d}.h5")
        np.testing.assert_allclose(result.point_source_flux[0], expected, rtol=1e-5)
