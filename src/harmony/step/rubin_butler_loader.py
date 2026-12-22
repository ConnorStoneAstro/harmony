import contextlib
import logging
import os
from pathlib import Path

import numpy as np

from ..packet.rubin_data_packet import RubinDataPacket
from .harmony_step import Step

DP2_REPO = "https://data.lsst.cloud/api/butler/repo/dp2/butler.yaml"
DP2_COLLECTION = "LSSTCam/runs/DRP/DP2"
RUBIN_AB_ZEROPOINT = 31.4  # visit images are in nJy
# mask planes of a visit image whose pixels are not used
BAD_MASK_PLANES = (
    "BAD",
    "SATURATED",
    "SUSPECT",
    "INTERPOLATED",
    "COSMIC_RAY",
    "NO_DATA",
    "VIGNETTED",
    "UNMASKED_NAN",
)


def select_reference_images(psf_fwhm, limiting_magnitude, count: int) -> np.ndarray:
    """
    Indices (sorted) of the `count` best images: each image is ranked by its
    seeing and by its depth, and the images whose worse rank of the two is
    lowest are kept, so that a reference image is among the best in both
    (ties: the lower sum of the ranks, then the earlier image).
    """
    psf_fwhm, depth = np.asarray(psf_fwhm, dtype=float), np.asarray(limiting_magnitude, dtype=float)
    # rank 0 is the best, a nan ranks last
    ranks = np.array(
        [np.argsort(np.argsort(q, kind="stable"), kind="stable") for q in (psf_fwhm, -depth)]
    )
    return np.sort(np.lexsort((ranks.sum(0), ranks.max(0)))[: int(count)])


def local_cd(pixel_to_sky, x, y, ra, dec, step=0.5) -> np.ndarray:
    """
    CD matrix (deg / pixel, on the tangent plane at (ra, dec)) of an image about
    the pixel (x, y): (east, north) = CD @ (column offset, row offset).
    `pixel_to_sky(x, y)` maps arrays of pixel positions to (ra, dec) in degrees.
    """
    xs = x + step * np.array([1.0, -1.0, 0.0, 0.0])
    ys = y + step * np.array([0.0, 0.0, 1.0, -1.0])
    r, d = (np.radians(np.asarray(v, dtype=float)) for v in pixel_to_sky(xs, ys))
    r0, d0 = np.radians(ra), np.radians(dec)
    cosc = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(r - r0)  # gnomonic projection
    east = np.cos(d) * np.sin(r - r0) / cosc
    north = (np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(r - r0)) / cosc
    return np.degrees(
        np.array(
            [[east[0] - east[1], east[2] - east[3]], [north[0] - north[1], north[2] - north[3]]]
        )
    ) / (2 * step)


def _box(x0, x1, y0, y1):
    from lsst.images import Box, Interval

    return Box(x=Interval(x0, x1), y=Interval(y0, y1))


def _psf_fwhm(stats) -> float:
    return float(2 * np.sqrt(2 * np.log(2)) * stats.psfSigma * stats.pixelScale)


@contextlib.contextmanager
def _quiet_http():
    """The HTTP clients under a remote Butler log every request at INFO."""
    loggers = [logging.getLogger(name) for name in ("httpx", "fsspec")]
    levels = [logger.level for logger in loggers]
    for logger in loggers:
        logger.setLevel(logging.WARNING)
    try:
        yield
    finally:
        for logger, level in zip(loggers, levels):
            logger.setLevel(level)


class RubinButlerLoader(Step):
    """
    Reads the cutouts of a target from the `visit_image` datasets of a Rubin
    Butler as a RubinDataPacket. It needs the LSST Science Pipelines in the
    environment of the pipeline, and tasks with the entries `target`, `ra`,
    `dec` (deg, ICRS), `band`, `t0` and `t1` (mjd, the window which holds the
    transient), as harmony.target_task_builder makes them.

    Every visit of the band inside the window is read. The visits outside the
    window are the reference images, at most `max_reference_images` of them
    (the best by seeing and depth, see `select_reference_images`; null: all of
    them, 0: none). A visit is left out when the cutout does not fit in the
    detector or more than `max_masked_fraction` of its pixels are masked. The
    task fails if no visit is left inside the window.

    repo, collection: the Butler repository and collection (default: Data
        Preview 2 on the Butler server of the Rubin Science Platform)
    token_file: file holding an access token of the Rubin Science Platform with
        the read:image scope, for a Butler server (null: the environment
        already authenticates, e.g. BUTLER_RUBIN_ACCESS_TOKEN is set)
    size: side of the cutouts in pixels (odd), centred on the pixel of the target
    cache_directory: the packet of each target is saved here as <target>.h5 and
        read back instead of asking the Butler again (null: no cache)
    """

    def __init__(
        self,
        repo: str = DP2_REPO,
        collection: str = DP2_COLLECTION,
        token_file: str | None = None,
        size: int = 27,
        max_reference_images: int | None = 20,
        max_masked_fraction: float = 0.2,
        cache_directory: str | None = None,
    ):
        if size % 2 != 1:
            raise ValueError(f"size must be odd, got {size}")
        self.repo, self.collection, self.token_file = repo, collection, token_file
        self.size, self.max_reference_images = int(size), max_reference_images
        self.max_masked_fraction = float(max_masked_fraction)
        self.cache_directory = None if cache_directory is None else Path(cache_directory)
        self._butler = None

    @property
    def butler(self):
        if self._butler is None:  # made on the first task which is not in the cache
            from lsst.daf.butler import Butler

            if self.token_file is not None:
                token = Path(self.token_file).expanduser().read_text().strip()
                os.environ["BUTLER_RUBIN_ACCESS_TOKEN"] = token
            self._butler = Butler.from_config(self.repo, collections=self.collection)
        return self._butler

    def run(self, target, ra, dec, band, t0, t1) -> RubinDataPacket:
        ra, dec, t0, t1 = float(ra), float(dec), float(t0), float(t1)
        if not t0 < t1:
            raise ValueError(f"the window of {target} must have t0 < t1, got ({t0}, {t1})")
        cache = None if self.cache_directory is None else self.cache_directory / f"{target}.h5"
        if cache is not None and cache.exists():
            packet = RubinDataPacket.load(cache)
            same = (
                np.allclose(packet.crval, [ra, dec], rtol=0, atol=1e-7)
                and packet.band == band
                and np.allclose(packet.transient_window, [t0, t1], rtol=0, atol=1e-6)
            )
            if not same:
                raise ValueError(
                    f"{cache} was made for another position, band or window: remove it"
                )
            print(
                f"[RubinButlerLoader] {target}: {len(packet.mjd)} cutouts from {cache}", flush=True
            )
            return packet
        with _quiet_http():
            packet = self.collect(target, ra, dec, band, t0, t1)
        if cache is not None:
            packet.save(cache)
        return packet

    def collect(self, target, ra, dec, band, t0, t1) -> RubinDataPacket:
        import astropy.units as u
        from astropy.coordinates import SkyCoord

        def say(text):
            print(f"[RubinButlerLoader] {target}: {text}", flush=True)

        butler = self.butler
        refs = butler.query_datasets(
            "visit_image",
            collections=self.collection,
            limit=None,
            with_dimension_records=True,
            order_by=["visit.timespan.begin"],
            where=(
                f"band = '{band}' AND visit_detector_region.region OVERLAPS POINT({ra!r}, {dec!r})"
            ),
            explain=False,
        )
        spans = [ref.dataId.records["visit"].timespan for ref in refs]
        mjd = np.array([0.5 * (span.begin.tai.mjd + span.end.tai.mjd) for span in spans])
        inside = (mjd >= t0) & (mjd <= t1)
        if not inside.any():
            raise ValueError(
                f"none of the {len(refs)} {band} visit images which cover ra {ra}, dec {dec} "
                f"is inside the window ({t0}, {t1})"
            )
        outside = np.flatnonzero(~inside)
        limit = self.max_reference_images
        if limit is not None and len(outside) > limit:
            stats = [butler.get(refs[i].makeComponentRef("summary_stats")) for i in outside]
            best = select_reference_images(
                [_psf_fwhm(s) for s in stats], [float(s.magLim) for s in stats], limit
            )
            outside = outside[best]
        use = np.sort(np.concatenate([np.flatnonzero(inside), outside]))
        say(
            f"{len(refs)} {band} visit images cover the position, {int(inside.sum())} inside the "
            f"window and {len(outside)} of {int((~inside).sum())} outside it are read"
        )

        position = SkyCoord(ra * u.deg, dec * u.deg, frame="icrs")
        half = self.size // 2
        rows = []
        for i in use:
            ref = refs[i]
            visit, detector = int(ref.dataId["visit"]), int(ref.dataId["detector"])
            projection = butler.get(ref.makeComponentRef("sky_projection"))
            full = butler.get(ref.makeComponentRef("bbox"))
            xy = projection.sky_to_pixel(position)
            x, y = float(xy.x), float(xy.y)
            if not (np.isfinite(x) and np.isfinite(y)):
                say(f"visit {visit} detector {detector} left out: the position is not on it")
                continue
            ix, iy = int(np.round(x)), int(np.round(y))
            x0, x1, y0, y1 = ix - half, ix + half + 1, iy - half, iy + half + 1
            if x0 < full.x.start or x1 > full.x.stop or y0 < full.y.start or y1 > full.y.stop:
                say(f"visit {visit} detector {detector} left out: the cutout crosses its edge")
                continue
            cut = butler.get(ref, parameters={"bbox": _box(x0, x1, y0, y1)})
            data = np.array(cut.image.array, dtype=np.float32)
            variance = np.array(cut.variance.array, dtype=np.float32)
            mask = ~(np.isfinite(data) & np.isfinite(variance) & (variance > 0))
            for plane in BAD_MASK_PLANES:
                if plane in cut.mask.schema.names:
                    mask |= np.asarray(cut.mask.get(plane), dtype=bool)
            if mask.mean() > self.max_masked_fraction:
                say(
                    f"visit {visit} detector {detector} left out: "
                    f"{100 * mask.mean():.0f}% of the cutout is masked"
                )
                continue

            def pixel_to_sky(xs, ys, projection=projection):
                sky = projection.pixel_to_sky(x=xs, y=ys)
                return sky.ra.deg, sky.dec.deg

            psf = np.array(cut.psf.compute_kernel_image(x=x, y=y).array, dtype=np.float64)
            stats = cut.summary_stats
            rows.append(
                {
                    "data": np.where(np.isfinite(data), data, 0.0),
                    "variance": np.where(np.isfinite(variance), variance, 0.0),
                    "mask": mask,
                    "psf": psf / psf.sum(),
                    "crpix": (x - x0, y - y0),
                    "CD": local_cd(pixel_to_sky, x, y, ra, dec),
                    "mjd": mjd[i],
                    "reference_image_flag": not inside[i],
                    "visit": visit,
                    "detector": detector,
                    "psf_fwhm": _psf_fwhm(stats),
                    "limiting_magnitude": float(stats.magLim),
                    # skyBg is in the counts of the detector, zeroPoint the magnitude of one count
                    "subtracted_sky": float(
                        stats.skyBg * 10 ** (-0.4 * (stats.zeroPoint - RUBIN_AB_ZEROPOINT))
                    ),
                }
            )
        columns = {key: np.array([row[key] for row in rows]) for key in rows[0]} if rows else {}
        if not rows or columns["reference_image_flag"].all():
            raise ValueError(f"no usable {band} cutout of {target} inside the window ({t0}, {t1})")
        n = len(rows)
        say(
            f"{n} cutouts of {self.size} x {self.size} pixels, "
            f"{int(columns['reference_image_flag'].sum())} of them reference images"
        )
        return RubinDataPacket(
            band=str(band),
            ab_zeropoint=np.full(n, RUBIN_AB_ZEROPOINT),
            ab_zeropoint_uncertainty=np.zeros(n),
            crval=np.array([ra, dec]),
            point_source_position=np.array([[ra, dec]]),
            sky=np.zeros(n),
            transient_window=np.array([t0, t1]),
            **columns,
        )
