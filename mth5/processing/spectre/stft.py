"""
This module has methods for applying the short-time-Fourier-transform.


"""

from typing import Union

import numpy as np
import scipy.signal as ssig
import xarray as xr
from mt_metadata.processing.aurora.decimation_level import (
    DecimationLevel as AuroraDecimationLevel,
)
from mt_metadata.processing.fourier_coefficients import Decimation as FCDecimation
from mt_metadata.processing.fourier_coefficients import FCChannel
from mt_timeseries.spectre.prewhitening import apply_prewhitening, apply_recoloring
from mt_timeseries.spectre.spectrogram import Spectrogram


def _prewhitening_attrs(result: FCChannel) -> dict[str, object]:
    """Serialize fitted prewhitening metadata for transient xarray transport."""
    prewhitening = result.prewhitening
    return {
        "type": prewhitening.type.value,
        "ar_order": prewhitening.ar_order,
        "ma_order": prewhitening.ma_order,
        "fit_domain": prewhitening.fit_domain,
        "response_convention": prewhitening.response_convention,
        "ar_coefficients": prewhitening.ar_coefficients,
        "ma_coefficients": prewhitening.ma_coefficients,
    }


def run_ts_to_stft_scipy(
    decimation_obj: Union[AuroraDecimationLevel, FCDecimation],
    run_xrds_orig: xr.Dataset,
) -> Spectrogram:
    """
    Converts a runts object into a time series of Fourier coefficients.
    This method uses scipy.signal.spectrogram.

    TODO: consider making this a method of RunTS; runts.to_spectrogram(decimation_obj)

    Parameters
    ----------
    decimation_obj :  Union[AuroraDecimationLevel, FCDecimation]
        Information about how the decimation level is to be processed
    run_xrds_orig : : xarray.core.dataset.Dataset
        Time series to be processed

    Returns
    -------
    stft_obj : xarray.core.dataset.Dataset
        Time series of Fourier coefficients
    """
    run_xrds, prewhitening_results = apply_prewhitening(
        decimation_obj.stft,
        run_xrds_orig,
    )

    stft_obj = xr.Dataset()
    for channel_id in run_xrds.data_vars:
        ff, tt, specgm = ssig.spectrogram(
            run_xrds[channel_id].data,
            fs=decimation_obj.decimation.sample_rate,
            window=decimation_obj.stft.window.taper(),
            nperseg=decimation_obj.stft.window.num_samples,
            noverlap=decimation_obj.stft.window.overlap,
            detrend="linear",
            scaling="density",
            mode="complex",
        )

        # drop Nyquist
        ff = ff[:-1]
        specgm = specgm[:-1, :]
        specgm *= np.sqrt(
            2
        )  # compensate energy for keeping only positive harmonics (keep PSDs accurate)

        # make time_axis
        tt = tt - tt[0]
        tt *= decimation_obj.decimation.sample_rate
        time_axis = run_xrds.time.data[tt.astype(int)]

        xrd = xr.DataArray(
            specgm.T,
            dims=["time", "frequency"],
            coords={"frequency": ff, "time": time_axis},
        )
        if channel_id in prewhitening_results:
            xrd.attrs["prewhitening"] = _prewhitening_attrs(
                prewhitening_results[channel_id]
            )
        stft_obj.update({channel_id: xrd})

    if decimation_obj.stft.recoloring:
        stft_obj = apply_recoloring(
            decimation_obj.stft,
            stft_obj,
            decimation_obj.decimation.sample_rate,
            prewhitening_results,
        )
        for channel_id, result in prewhitening_results.items():
            stft_obj[channel_id].attrs["prewhitening"] = _prewhitening_attrs(result)

    return Spectrogram(dataset=stft_obj)
