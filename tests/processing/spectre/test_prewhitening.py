import numpy as np
import xarray as xr
from mt_metadata.processing.fourier_coefficients import Decimation
from mt_metadata.processing.prewhitening import Prewhitening, PrewhiteningTypeEnum

from mth5.mth5 import MTH5
from mth5.processing.spectre.stft import run_ts_to_stft_scipy


def _time_series_dataset(values):
    return xr.Dataset(
        {"hx": ("time", values)},
        coords={"time": np.arange(len(values), dtype="timedelta64[s]")},
    )


def test_stft_uses_shared_ar_prewhitening_and_carries_nested_metadata():
    rng = np.random.default_rng(42)
    innovations = rng.normal(size=256)
    samples = np.empty_like(innovations)
    samples[0] = innovations[0]
    for index in range(1, len(samples)):
        samples[index] = 0.6 * samples[index - 1] + innovations[index]

    decimation = Decimation()
    decimation.decimation.sample_rate = 1.0
    decimation.stft.window.num_samples = 32
    decimation.stft.window.overlap = 16
    decimation.stft.prewhitening = Prewhitening(
        type=PrewhiteningTypeEnum.arma,
        ar_order=1,
    )
    decimation.stft.recoloring = True

    spectrogram = run_ts_to_stft_scipy(
        decimation,
        _time_series_dataset(samples),
    )

    metadata = spectrogram.dataset.hx.attrs["prewhitening"]
    assert metadata["type"] == "ARMA"
    assert metadata["ar_order"] == 1
    assert len(metadata["ar_coefficients"]) == 1
    assert np.isfinite(spectrogram.dataset.hx.data).all()


def test_fc_archive_preserves_nested_prewhitening_result(tmp_path):
    frequencies = np.array([0.1, 0.2])
    dataset = xr.Dataset(
        {
            "hx": (
                ("time", "frequency"),
                np.array([[1.0 + 1.0j, 2.0 + 2.0j], [3.0 + 3.0j, 4.0 + 4.0j]]),
                {
                    "prewhitening": {
                        "type": "ARMA",
                        "ar_order": 1,
                        "ma_order": 0,
                        "fit_domain": "full run",
                        "response_convention": "A(z) = 1 - sum(phi_k z^-k)",
                        "ar_coefficients": [0.8],
                        "ma_coefficients": [],
                    }
                },
            )
        },
        coords={
            "time": np.array(
                ["2020-01-01T00:00:00", "2020-01-01T00:00:01"],
                dtype="datetime64[s]",
            ),
            "frequency": frequencies,
        },
    )
    filename = tmp_path / "prewhitening.h5"

    with MTH5(file_version="0.1.0").open_mth5(filename, mode="w") as mth5:
        station = mth5.add_station("test")
        fc_group = station.fourier_coefficients_group.add_fc_group("test_run")
        decimation = fc_group.add_decimation_level("0")
        decimation.from_xarray(dataset, sample_rate_decimation_level=1.0)
        metadata = decimation.get_channel("hx").metadata

    assert metadata.prewhitening.type == PrewhiteningTypeEnum.arma
    assert metadata.prewhitening.ar_order == 1
    assert metadata.prewhitening.fit_domain == "full run"
    assert metadata.prewhitening.ar_coefficients == [0.8]
    assert metadata.prewhitening.ma_coefficients == []
