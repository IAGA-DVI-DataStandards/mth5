"""
The station metadata of a channel, a ChannelTS and a RunTS lists the channel's
own run.
"""

import json

import numpy as np
import pytest
from mt_metadata.timeseries import Electric, Magnetic, Run, Station
from mt_timeseries import ChannelTS, RunTS

from mth5.mth5 import MTH5
from mth5.utils.helpers import close_open_files

RUN_IDS = ["a", "b", "c"]


def _run_ts(run_id, start):
    channels = []
    for comp, cls, ch_type in [
        ("ex", Electric, "electric"),
        ("hx", Magnetic, "magnetic"),
    ]:
        meta = cls(component=comp, sample_rate=8.0)
        meta.time_period.start = start
        channels.append(
            ChannelTS(
                ch_type,
                data=np.arange(64, dtype=float),
                channel_metadata=meta,
                run_metadata=Run(id=run_id),
                station_metadata=Station(id="mt01"),
            )
        )
    return RunTS(
        array_list=channels,
        run_metadata=Run(id=run_id),
        station_metadata=Station(id="mt01"),
    )


@pytest.fixture(params=["0.1.0", "0.2.0"])
def archive(request, tmp_path):
    """An archive with one station of three runs, each of two channels."""
    path = tmp_path / "three_runs.h5"
    m = MTH5(file_version=request.param)
    m.open_mth5(path, "w")
    survey = None
    if request.param == "0.2.0":
        survey = "test"
        m.add_survey(survey)
    station = m.add_station("mt01", survey=survey)
    station.metadata.location.latitude = -31.5
    station.metadata.location.longitude = 116.2
    station.write_metadata()
    for hour, run_id in enumerate(RUN_IDS):
        run_ts = _run_ts(run_id, f"2020-01-01T0{hour}:00:00+00:00")
        station.add_run(run_id).from_runts(run_ts)
    station.update_metadata()
    m.close_mth5()
    yield path, survey
    close_open_files()


@pytest.fixture
def opened(archive):
    path, survey = archive
    m = MTH5()
    m.open_mth5(path, "r")
    yield m, survey
    m.close_mth5()


def _without_runs(station):
    """Station fields without the run list and the group-only keys."""
    meta = station.to_dict(single=True)
    for key in ["run_list", "hdf5_reference", "mth5_type"]:
        meta.pop(key, None)
    return meta


def test_channel_station_metadata_one_run(opened):
    """A channel's station metadata holds its own run and the station's other fields."""
    m, survey = opened
    station_group = m.get_station("mt01", survey=survey)
    whole = station_group.metadata
    assert whole.run_list == RUN_IDS
    run_group = m.get_run("mt01", "b", survey=survey)
    channel = run_group.get_channel("ex")
    station = channel.station_metadata
    assert station.run_list == ["b"]
    assert list(station.runs.keys()) == ["b"]
    assert station.runs["b"].to_dict(single=True) == channel.run_metadata.to_dict(
        single=True
    )
    assert _without_runs(station) == _without_runs(whole)
    assert station.to_dict() == run_group.station_metadata.to_dict()


def test_channel_ts_and_run_ts_station_metadata_one_run(opened):
    """to_channel_ts, time_slice and to_runts carry the run read, not every run."""
    m, survey = opened
    run_group = m.get_run("mt01", "c", survey=survey)
    channel = run_group.get_channel("hx")
    for ts in [
        channel.to_channel_ts(),
        channel.time_slice("2020-01-01T02:00:01+00:00", n_samples=16),
    ]:
        assert ts.station_metadata.run_list == ["c"]
        assert list(ts.station_metadata.runs.keys()) == ["c"]
        assert [s.id for s in ts.survey_metadata.stations] == ["mt01"]
    for run_ts in [
        run_group.to_runts(),
        run_group.to_runts(start="2020-01-01T02:00:01+00:00", n_samples=16),
    ]:
        assert run_ts.station_metadata.run_list == ["c"]
        assert list(run_ts.station_metadata.runs.keys()) == ["c"]
        assert run_ts.station_metadata.location.latitude == -31.5
        assert run_ts.station_metadata.time_period.start == "2020-01-01T00:00:00+00:00"


def test_writing_a_read_run_keeps_the_station_run_list(archive):
    """A RunTS read and written back leaves every run of the station listed."""
    path, survey = archive
    m = MTH5()
    m.open_mth5(path, "a")
    try:
        run_ts = m.get_run("mt01", "a", survey=survey).to_runts()
        station_group = m.get_station("mt01", survey=survey)
        station_group.metadata.update(run_ts.station_metadata)
        run_ts.run_metadata.id = "d"
        station_group.add_run("d").from_runts(run_ts)
        station_group.update_metadata()
    finally:
        m.close_mth5()
    m = MTH5()
    m.open_mth5(path, "r")
    try:
        station_group = m.get_station("mt01", survey=survey)
        assert json.loads(station_group.hdf5_group.attrs["run_list"]) == RUN_IDS + ["d"]
        assert station_group.metadata.run_list == RUN_IDS + ["d"]
        assert station_group.metadata.location.latitude == -31.5
    finally:
        m.close_mth5()
