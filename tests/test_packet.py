import dataclasses

import h5py
import numpy as np
import pytest
from conftest import make_data_packet

from harmony import (
    DataLoader,
    DataPacket,
    MockSceneDataPacket,
    Packet,
    ResultPacket,
    SurveyDataPacket,
    array_field,
)


def make_result(P=2, N=3, **fields):
    base = {
        "point_source_flux": np.arange(P * N, dtype=float).reshape(P, N),
        "point_source_flux_uncertainty": np.ones((P, N)),
        "point_source_position": np.zeros((P, 2)),
    }
    return ResultPacket(**{**base, **fields})


def full_data_packet(N=3, S=5, P=2):
    return make_data_packet(
        N=N,
        cls=SurveyDataPacket,
        instrumental_zeropoint=np.full(N, 27.0),
        instrumental_zeropoint_uncertainty=np.full(N, 0.01),
        gain=np.ones(N),
        point_source_flux=np.ones((P, N)),
        point_source_position=np.zeros((P, 2)),
        psf=np.ones((N, 5, 7), dtype=np.float32),
        sky=np.zeros(N),
        sky_uncertainty=np.ones(N),
        subtracted_sky=np.full(N, 300.0),
        nearby_star_cutouts=np.ones((S, 4, 4)),
        nearby_star_variance=np.ones((S, 4, 4)),
        nearby_star_mask=np.zeros((S, 4, 4), dtype=bool),
        nearby_star_positions=np.zeros((S, 2)),
        nearby_star_calibration_mag=np.full(S, 18.0),
        nearby_star_calibration_mag_uncertainty=np.full(S, 0.02),
        nearby_star_crval=np.zeros((S, 2)),
        nearby_star_crpix=np.zeros((S, 2)),
        nearby_star_CD=np.zeros((S, 2, 2)),
        nearby_star_data_index=np.arange(S) % N,
    )


## Construction and validation


def test_optional_fields_default_to_none():
    packet = make_data_packet()
    assert packet.psf is None and packet.sky is None and packet.subtracted_sky is None
    assert make_result().zeropoint is None


def test_lists_become_arrays():
    result = make_result(P=1, N=2, point_source_position=[[150.0, 2.0]])
    assert isinstance(result.point_source_position, np.ndarray)
    assert result.point_source_position.shape == (1, 2)


def test_packets_are_keyword_only_and_frozen():
    with pytest.raises(TypeError):
        ResultPacket(np.ones((1, 2)), np.ones((1, 2)), np.zeros((1, 2)))
    with pytest.raises(dataclasses.FrozenInstanceError):
        make_result().zeropoint = np.ones(3)


def test_missing_required_field():
    with pytest.raises(TypeError, match="point_source_position"):
        ResultPacket(
            point_source_flux=np.ones((1, 2)), point_source_flux_uncertainty=np.ones((1, 2))
        )


def test_packet_key_is_not_a_field():
    assert DataPacket.packet_key == "data_packet" and ResultPacket.packet_key == "result_packet"
    assert "packet_key" not in {f.name for f in dataclasses.fields(ResultPacket)}


@pytest.mark.parametrize(
    "fields, message",
    [
        ({"point_source_flux_uncertainty": np.ones((2, 4))}, r"expected \(P=2, N=3\)"),  # N differs
        ({"point_source_flux": np.ones(3)}, r"shape \(3,\), expected \(P, N\)"),  # wrong ndim
        ({"point_source_position": np.zeros((2, 3))}, r"expected \(P=2, 2\)"),  # fixed size
        ({"zeropoint": np.ones(4)}, r"zeropoint has shape \(4,\), expected \(N=3\)"),
        ({"nearby_star_flux": np.ones(5), "nearby_star_flux_uncertainty": np.ones(6)}, "S=5"),
        ({"point_source_flux_posterior_samples": np.ones((2, 4, 10))}, "P=2, N=3, B"),
    ],
)
def test_result_shape_errors(fields, message):
    with pytest.raises(ValueError, match=message):
        make_result(**fields)


@pytest.mark.parametrize(
    "fields",
    [
        {"variance": np.ones((3, 8, 7))},  # W differs from data
        {"mjd": np.zeros(4)},  # N differs
        {"crval": np.zeros(3)},
        {"CD": np.zeros((3, 2, 3))},
        {"psf": np.ones((3, 4, 5))},  # even psf size
        {"psf": np.ones((3, 5, 4))},
    ],
)
def test_data_shape_errors(fields):
    with pytest.raises(ValueError):
        make_data_packet(**fields)


def test_nearby_star_fluxes_are_per_star_cutout():
    result = make_result(N=3, nearby_star_flux=np.ones(7), nearby_star_flux_uncertainty=np.ones(7))
    assert result.nearby_star_flux.shape == (7,)
    with pytest.raises(ValueError):
        make_result(N=3, nearby_star_flux=np.ones((7, 3)))


def test_custom_packet():
    @dataclasses.dataclass(frozen=True, eq=False, kw_only=True)
    class Residuals(Packet):
        packet_key = "residuals"
        images: np.ndarray = array_field("N", "H", "W")
        rms: np.ndarray = array_field("N", optional=True)

    assert Residuals(images=np.zeros((2, 3, 3))).rms is None
    with pytest.raises(ValueError):
        Residuals(images=np.zeros((2, 3, 3)), rms=np.zeros(3))


## Data packets of a dataset


def mock_fields(N=3, factor=3):
    return {
        "cls": MockSceneDataPacket,
        "N": N,
        "psf": np.ones((N, 5, 7), dtype=np.float32),
        "psf_oversampled": np.ones((N, 5 * factor, 7 * factor), dtype=np.float32),
        "psf_oversampling": factor,
        "psf_moffat_n": np.full(N, 3.0),
        "psf_moffat_rd_pix": np.full(N, 5.0),
        "psf_moffat_q": np.full(N, 0.9),
        "psf_moffat_pa_rad": np.full(N, 0.5),
    }


def test_dataset_packets_are_data_packets():
    """A fitter asks for `data_packet` and is given whichever one the loader made."""
    for packet in (full_data_packet(), make_data_packet(**mock_fields())):
        assert isinstance(packet, DataPacket) and packet.packet_key == "data_packet"
    base = {f.name for f in dataclasses.fields(DataPacket)}
    assert (
        "gain" not in base and "nearby_star_cutouts" not in base and "psf_oversampled" not in base
    )


def test_survey_packet_shape_errors():
    with pytest.raises(TypeError, match="gain"):
        make_data_packet(cls=SurveyDataPacket)  # the instrumental calibration is required
    with pytest.raises(ValueError, match="nearby_star_data_index"):
        dataclasses.replace(full_data_packet(S=5), nearby_star_data_index=np.zeros(4))
    with pytest.raises(ValueError, match="point_source_flux"):
        dataclasses.replace(full_data_packet(N=3), point_source_flux=np.ones((2, 4)))


def test_mock_scene_packet_shape_errors():
    packet = make_data_packet(**mock_fields())
    assert packet.psf_oversampled.shape == (3, 15, 21)
    with pytest.raises(ValueError, match="psf_moffat_q"):
        make_data_packet(**{**mock_fields(), "psf_moffat_q": np.ones(4)})
    with pytest.raises(ValueError, match="psf_oversampling times the psf"):
        make_data_packet(**{**mock_fields(), "psf_oversampling": 2})
    with pytest.raises(TypeError, match="psf_oversampling"):
        make_data_packet(**{k: v for k, v in mock_fields().items() if k != "psf_oversampling"})


def test_mock_scene_packet_round_trip(tmp_path):
    packet = make_data_packet(**mock_fields())
    packet.save(tmp_path / "packet.h5")
    loaded = MockSceneDataPacket.load(tmp_path / "packet.h5")
    for f in dataclasses.fields(MockSceneDataPacket):
        np.testing.assert_array_equal(getattr(packet, f.name), getattr(loaded, f.name))
    assert loaded.psf_oversampling == 3 and type(loaded.psf_oversampling) is int


def test_load_with_the_class_it_was_saved_from(tmp_path):
    full_data_packet().save(tmp_path / "survey.h5")
    with pytest.raises(ValueError, match="'gain'.*which a DataPacket does not have"):
        DataPacket.load(tmp_path / "survey.h5")
    with pytest.raises(ValueError, match="which a DataPacket does not have"):
        DataLoader().run(tmp_path / "survey.h5")
    loaded = DataLoader(packet="harmony.SurveyDataPacket").run(tmp_path / "survey.h5")
    assert type(loaded) is SurveyDataPacket and loaded.nearby_star_cutouts.shape == (5, 4, 4)
    # the other way round a required field is missing
    make_data_packet().save(tmp_path / "base.h5")
    assert type(DataLoader().run(tmp_path / "base.h5")) is DataPacket
    with pytest.raises(TypeError, match="gain"):
        SurveyDataPacket.load(tmp_path / "base.h5")


## Save and load


def test_data_packet_round_trip(tmp_path):
    packet = full_data_packet()
    packet.save(tmp_path / "packet.h5")
    loaded = SurveyDataPacket.load(tmp_path / "packet.h5")
    assert type(loaded) is SurveyDataPacket
    for f in dataclasses.fields(SurveyDataPacket):
        original, copy = getattr(packet, f.name), getattr(loaded, f.name)
        np.testing.assert_array_equal(original, copy)
        assert type(original) is type(copy), f.name
    assert loaded.mask.dtype == bool and loaded.psf.dtype == np.float32
    assert loaded.band == "r"


def test_band_is_required():
    fields = {f.name: getattr(make_data_packet(), f.name) for f in dataclasses.fields(DataPacket)}
    del fields["band"]
    with pytest.raises(TypeError, match="band"):
        DataPacket(**fields)


def test_result_packet_round_trip(tmp_path):
    result = make_result(
        point_source_flux_posterior_samples=np.ones((2, 3, 4)),
        fitter_flags={"converged": True, "n_iterations": 12},
        chi_squared=10.5,
        per_cutout_chi_squared=np.ones(3),
    )
    result.save(tmp_path / "result.h5")
    loaded = ResultPacket.load(tmp_path / "result.h5")
    np.testing.assert_array_equal(loaded.point_source_flux, result.point_source_flux)
    assert loaded.point_source_flux_posterior_samples.shape == (2, 3, 4)
    assert loaded.fitter_flags == {"converged": True, "n_iterations": 12}
    assert (
        loaded.fitter_flags["converged"] is True
        and type(loaded.fitter_flags["n_iterations"]) is int
    )
    assert loaded.chi_squared == 10.5 and type(loaded.chi_squared) is float


def test_none_fields_are_not_saved(tmp_path):
    make_result().save(tmp_path / "result.h5")
    with h5py.File(tmp_path / "result.h5") as h5:
        assert set(h5) == {
            "point_source_flux",
            "point_source_flux_uncertainty",
            "point_source_position",
        }
        assert h5.attrs["packet_key"] == "result_packet"
    loaded = ResultPacket.load(tmp_path / "result.h5")
    assert loaded.zeropoint is None and loaded.fitter_flags is None and loaded.chi_squared is None


def test_save_makes_directories_and_leaves_no_temporary_file(tmp_path):
    path = tmp_path / "a" / "b" / "result.h5"
    make_result().save(path)
    make_result().save(path)  # overwriting is fine
    assert [p.name for p in path.parent.iterdir()] == ["result.h5"]


def test_load_wrong_packet_type(tmp_path):
    make_result().save(tmp_path / "result.h5")
    with pytest.raises(ValueError, match="holds a 'result_packet', not a 'data_packet'"):
        DataPacket.load(tmp_path / "result.h5")


def test_load_checks_shapes(tmp_path):
    make_result().save(tmp_path / "result.h5")
    with h5py.File(tmp_path / "result.h5", "a") as h5:
        del h5["point_source_flux"]
        h5["point_source_flux"] = np.ones((2, 9))
    with pytest.raises(ValueError, match="expected"):
        ResultPacket.load(tmp_path / "result.h5")
