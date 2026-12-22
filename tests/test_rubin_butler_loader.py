"""harmony.RubinButlerLoader against a stand-in for the Butler: no LSST software is needed."""

from types import SimpleNamespace

import numpy as np
import pytest
from astropy.coordinates import SkyCoord

from harmony import RubinButlerLoader, RubinDataPacket
from harmony.step import rubin_butler_loader
from harmony.step.rubin_butler_loader import local_cd, select_reference_images

RA, DEC, SCALE = 150.0, 2.0, 0.2 / 3600  # deg, deg / pixel
SIZE = 60  # side of the stand-in detectors


class Projection:
    """North up, east left: column = x0 - east / SCALE, row = y0 + north / SCALE."""

    def __init__(self, x0, y0):
        self.x0, self.y0 = x0, y0

    def sky_to_pixel(self, sky):
        east = (sky.ra.deg - RA) * np.cos(np.radians(DEC))
        return SimpleNamespace(x=self.x0 - east / SCALE, y=self.y0 + (sky.dec.deg - DEC) / SCALE)

    def pixel_to_sky(self, x, y):
        east, north = -(np.asarray(x) - self.x0) * SCALE, (np.asarray(y) - self.y0) * SCALE
        return SkyCoord(RA + east / np.cos(np.radians(DEC)), DEC + north, unit="deg")


class Mask:
    def __init__(self, planes):
        self.planes = planes
        self.schema = SimpleNamespace(names=list(planes))

    def get(self, plane):
        return self.planes[plane]


class Ref:
    def __init__(self, visit, mjd, component=None):
        self.visit, self.component = visit, component
        self.dataId = {"visit": visit, "detector": visit % 7}
        time = (
            SimpleNamespace(tai=SimpleNamespace(mjd=mjd - 0.0002)),
            SimpleNamespace(tai=SimpleNamespace(mjd=mjd + 0.0002)),
        )
        timespan = SimpleNamespace(begin=time[0], end=time[1])
        self.dataId = type(
            "DataId", (dict,), {"records": {"visit": SimpleNamespace(timespan=timespan)}}
        )(self.dataId)
        self.mjd = mjd

    def makeComponentRef(self, component):
        return Ref(self.visit, self.mjd, component)


class Butler:
    """Visit v has the target at pixel (30.3 + v, 29.6), seeing and depth which get worse with v."""

    def __init__(self, mjds, edge=(), masked=()):
        self.mjds, self.edge, self.masked, self.gets = dict(enumerate(mjds)), edge, masked, []

    def query_datasets(self, dataset, where, **kwargs):
        assert dataset == "visit_image" and "band = 'r'" in where
        assert f"POINT({RA!r}, {DEC!r})" in where
        return [Ref(visit, mjd) for visit, mjd in sorted(self.mjds.items(), key=lambda kv: kv[1])]

    def stats(self, visit):
        return SimpleNamespace(
            psfSigma=1.5 + 0.1 * visit,
            pixelScale=0.2,
            magLim=24.5 - 0.1 * visit,
            skyBg=100.0,
            zeroPoint=31.4,
        )

    def get(self, ref, parameters=None):
        self.gets.append((ref.visit, ref.component))
        x0 = (1.0 if ref.visit in self.edge else 30.3) + ref.visit
        if ref.component == "summary_stats":
            return self.stats(ref.visit)
        if ref.component == "sky_projection":
            return Projection(x0, 29.6)
        if ref.component == "bbox":
            return SimpleNamespace(
                x=SimpleNamespace(start=0, stop=SIZE), y=SimpleNamespace(start=0, stop=SIZE)
            )
        (xa, xb), (ya, yb) = parameters["bbox"]
        rows, columns = np.mgrid[ya:yb, xa:xb]
        image = (1000.0 * ref.visit + 100 * rows + columns).astype(np.float32)
        variance = np.full(image.shape, 4.0, dtype=np.float32)
        variance[0, 0] = np.nan
        bad = np.zeros(image.shape, dtype=bool)
        bad[1, 2] = True
        if ref.visit in self.masked:
            bad[:] = True
        kernel = np.ones((5, 5))
        return SimpleNamespace(
            image=SimpleNamespace(array=image),
            variance=SimpleNamespace(array=variance),
            mask=Mask({"BAD": bad, "DETECTED": np.ones(image.shape, dtype=bool)}),
            psf=SimpleNamespace(compute_kernel_image=lambda x, y: SimpleNamespace(array=kernel)),
            summary_stats=self.stats(ref.visit),
        )


@pytest.fixture
def loader(monkeypatch):
    monkeypatch.setattr(rubin_butler_loader, "_box", lambda x0, x1, y0, y1: ((x0, x1), (y0, y1)))

    def make(butler, **settings):
        made = RubinButlerLoader(size=9, **settings)
        made._butler = butler
        return made

    return make


TASK = {"target": "sn1_r", "ra": RA, "dec": DEC, "band": "r", "t0": 60010.0, "t1": 60020.0}
MJDS = [60000.0, 60001.0, 60002.0, 60003.0, 60012.0, 60015.0, 60030.0]  # visits 4 and 5 are inside


def test_packet(loader):
    packet = loader(Butler(MJDS)).run(**TASK)
    assert isinstance(packet, RubinDataPacket)
    assert list(packet.visit) == [0, 1, 2, 3, 4, 5, 6] and list(packet.detector) == [
        0,
        1,
        2,
        3,
        4,
        5,
        6,
    ]
    np.testing.assert_allclose(packet.mjd, MJDS)
    assert list(packet.reference_image_flag) == [True, True, True, True, False, False, True]
    assert packet.band == "r" and list(packet.transient_window) == [60010.0, 60020.0]
    np.testing.assert_allclose(packet.crval, [RA, DEC])
    np.testing.assert_allclose(packet.point_source_position, [[RA, DEC]])
    assert packet.data.shape == (7, 9, 9) and packet.psf.shape == (7, 5, 5)
    np.testing.assert_allclose(packet.psf.sum(axis=(1, 2)), 1)
    # visit 4: the target is at pixel (34.3, 29.6), the cutout is centred on pixel (34, 30)
    np.testing.assert_allclose(packet.crpix[4], [4.3, 3.6], atol=1e-9)
    assert packet.data[4, 4, 4] == 4000 + 100 * 30 + 34
    # the pixel of the target is where the WCS of the packet puts crval, and east is to the left
    np.testing.assert_allclose(packet.CD[4], [[-SCALE, 0], [0, SCALE]], rtol=1e-6, atol=1e-12)
    # masked: the plane BAD and the pixel without a variance, which is stored as zero
    assert packet.mask[4].sum() == 2 and packet.mask[4, 1, 2] and packet.mask[4, 0, 0]
    assert packet.variance[4, 0, 0] == 0 and packet.variance[4, 1, 1] == 4
    np.testing.assert_allclose(
        packet.psf_fwhm, 2.3548 * 0.2 * (1.5 + 0.1 * np.arange(7)), rtol=1e-4
    )
    np.testing.assert_allclose(packet.limiting_magnitude, 24.5 - 0.1 * np.arange(7))
    np.testing.assert_allclose(packet.subtracted_sky, 100.0)
    assert np.all(packet.ab_zeropoint == 31.4) and np.all(packet.sky == 0)


def test_reference_images_are_capped(loader):
    butler = Butler(MJDS)
    packet = loader(butler, max_reference_images=2).run(**TASK)
    assert list(packet.visit) == [0, 1, 4, 5]  # the two best of the five outside the window
    # the statistics are only read ahead for the candidates, the pixels only for the chosen
    assert sorted(v for v, c in butler.gets if c == "summary_stats") == [0, 1, 2, 3, 6]
    assert sorted(v for v, c in butler.gets if c is None) == [0, 1, 4, 5]
    assert list(loader(Butler(MJDS), max_reference_images=0).run(**TASK).visit) == [4, 5]
    assert len(loader(Butler(MJDS), max_reference_images=None).run(**TASK).visit) == 7


def test_unusable_visits_are_left_out(loader, capsys):
    packet = loader(Butler(MJDS, edge=[1], masked=[5])).run(**TASK)
    assert list(packet.visit) == [0, 2, 3, 4, 6]
    printed = capsys.readouterr().out
    assert "visit 1 detector 1 left out: the cutout crosses its edge" in printed
    assert "visit 5 detector 5 left out: 100% of the cutout is masked" in printed
    with pytest.raises(ValueError, match="no usable r cutout of sn1_r inside the window"):
        loader(Butler(MJDS, masked=[4, 5])).run(**TASK)
    with pytest.raises(ValueError, match="none of the 7 r visit images .* is inside the window"):
        loader(Butler(MJDS)).run(**{**TASK, "t0": 60040.0, "t1": 60050.0})
    with pytest.raises(ValueError, match="t0 < t1"):
        loader(Butler(MJDS)).run(**{**TASK, "t1": 60000.0})


def test_cache(loader, tmp_path):
    butler = Butler(MJDS)
    first = loader(butler, cache_directory=str(tmp_path)).run(**TASK)
    assert (tmp_path / "sn1_r.h5").is_file()
    again = loader(None, cache_directory=str(tmp_path)).run(**TASK)  # no Butler is asked
    np.testing.assert_array_equal(first.data, again.data)
    np.testing.assert_array_equal(first.reference_image_flag, again.reference_image_flag)
    with pytest.raises(ValueError, match="made for another position, band or window"):
        loader(None, cache_directory=str(tmp_path)).run(**{**TASK, "t1": 60021.0})


def test_select_reference_images():
    fwhm = np.array([1.0, 0.8, 1.2, 0.6])  # seeing ranks 2, 1, 3, 0
    depth = np.array([24.0, 24.4, 24.5, 23.0])  # depth ranks 2, 1, 0, 3
    # the deepest has the worst seeing and the sharpest is the shallowest: neither is kept
    assert list(select_reference_images(fwhm, depth, 2)) == [0, 1]
    assert list(select_reference_images(fwhm, depth, 3)) == [0, 1, 2]  # 2 and 3 tie: the earlier


def test_local_cd():
    def pixel_to_sky(x, y):  # rotated by 30 degrees, 0.2 arcsec pixels, about (100, 50)
        a = np.radians(30)
        east = SCALE * (np.cos(a) * (x - 100) - np.sin(a) * (y - 50))
        north = SCALE * (np.sin(a) * (x - 100) + np.cos(a) * (y - 50))
        return RA + east / np.cos(np.radians(DEC)), DEC + north

    cd = local_cd(pixel_to_sky, 100.0, 50.0, RA, DEC)
    expected = SCALE * np.array([[np.cos(np.radians(30)), -0.5], [0.5, np.cos(np.radians(30))]])
    np.testing.assert_allclose(cd, expected, rtol=1e-6)


def test_size_must_be_odd():
    with pytest.raises(ValueError, match="size must be odd"):
        RubinButlerLoader(size=10)
