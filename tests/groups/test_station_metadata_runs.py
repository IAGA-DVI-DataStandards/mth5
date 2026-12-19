"""StationGroup.metadata adds its runs and updates the station once."""

import json

import h5py
import numpy as np
import pytest
from mt_metadata.common.list_dict import ListDict
from mt_metadata.timeseries import Station

from mth5.mth5 import MTH5
from mth5.utils.exceptions import MTH5Error
from mth5.utils.helpers import close_open_files


RUNS = {
    "a": ["ex", "hx"],
    "b": ["hy"],
    "c": ["ex", "ey", "hx", "hy", "hz"],
    "d": ["hx", "hy"],
    "e": ["ex", "ey"],
}


def make_archive(path, run_list=None, channels_recorded=None, run_ids=None, runs=RUNS):
    """A station of the given runs, its stored run_list, channels and run ids set."""
    m = MTH5(file_version="0.2.0")
    m.open_mth5(path, mode="w")
    m.add_survey("test")
    station = m.add_station("mt01", survey="test")
    for index, (run_id, components) in enumerate(runs.items()):
        run = station.add_run(run_id)
        start = f"2020-01-{index + 1:02d}T00:00:00+00:00"
        for component in components:
            ch_type = "electric" if component.startswith("e") else "magnetic"
            channel = run.add_channel(component, ch_type, np.arange(1.0, 11.0))
            channel.metadata.time_period.start = start
            channel.write_metadata()
        run.metadata.time_period.start = start
        run.write_metadata()
    m.close_mth5()
    with h5py.File(path, "r+") as h5:
        attrs = h5["Experiment/Surveys/test/Stations/mt01"].attrs
        if run_list is not None:
            attrs["run_list"] = json.dumps(run_list)
        if channels_recorded is not None:
            attrs["channels_recorded"] = json.dumps(channels_recorded)
        for group_name, run_id in (run_ids or {}).items():
            h5[f"Experiment/Surveys/test/Stations/mt01/{group_name}"].attrs[
                "id"
            ] = run_id
    return path


def metadata_added_one_run_at_a_time(station_group):
    """The station metadata with every run added and updated in turn."""
    if not station_group._has_read_metadata:
        station_group.read_metadata()
        station_group._has_read_metadata = True
    skip = [name.lower() for name in station_group._default_subgroup_names]
    for key in station_group.groups_list:
        if key.lower() in skip:
            continue
        try:
            key_group = station_group.get_run(key)
            if key_group.metadata.mth5_type.lower() in ["run"]:
                station_group._metadata.add_run(key_group.metadata)
        except MTH5Error:
            pass
    return station_group._metadata


def as_plain(value, m):
    """Station metadata as dicts, with HDF5 references as their paths."""
    if isinstance(value, dict):
        return {key: as_plain(item, m) for key, item in value.items()}
    if isinstance(value, list):
        return [as_plain(item, m) for item in value]
    if isinstance(value, h5py.Reference):
        return m.from_reference(value).hdf5_group.name if value else None
    return value


def read_twice(path, getter):
    """The station metadata after a first and a second read."""
    m = MTH5()
    m.open_mth5(path, mode="r")
    try:
        station_group = m.get_station("mt01", survey="test")
        reads = []
        for _ in range(2):
            station = getter(station_group)
            reads.append(
                as_plain(
                    {
                        "station": station.to_dict(),
                        "run_ids": list(station.runs.keys()),
                        "runs": [run.to_dict() for run in station.runs.values()],
                    },
                    m,
                )
            )
        return reads
    finally:
        m.close_mth5()
        close_open_files()


class TestStationMetadataRuns:
    """The station metadata equals that of runs added and updated in turn."""

    @pytest.mark.parametrize(
        "run_list, channels_recorded, run_ids",
        [
            (None, None, None),
            (list(RUNS), None, None),
            (["a", "zz"], ["ex", "ey", "hx", "hy", "hz"], None),
            ([], ["ex", "ey", "hx", "hy", "hz", "temperature"], None),
            ([], ["hz", "ex"], None),
            (list(RUNS), None, {"b": "dup", "d": "dup"}),
            (None, None, {"b": "dup", "d": "dup"}),
        ],
        ids=[
            "as_written",
            "run_list",
            "stale_run_list",
            "wide_channels",
            "unsorted",
            "shared_id_run_list",
            "shared_id_as_written",
        ],
    )
    def test_station_metadata_equals_runs_added_in_turn(
        self, tmp_path, run_list, channels_recorded, run_ids
    ):
        """The station and every run equal those of runs added and updated in turn."""
        path = make_archive(
            tmp_path / "station.h5", run_list, channels_recorded, run_ids
        )
        expected = read_twice(path, metadata_added_one_run_at_a_time)
        result = read_twice(path, lambda station_group: station_group.metadata)
        assert result == expected

    def test_station_metadata_updates_once(self, tmp_path, monkeypatch):
        """Reading the station metadata updates the station once, not once per run."""
        path = make_archive(tmp_path / "station.h5", run_list=list(RUNS))
        m = MTH5()
        m.open_mth5(path, mode="r")
        try:
            station_group = m.get_station("mt01", survey="test")
            updates = []
            update_all = Station.update_all

            def counting(self):
                updates.append(self.id)
                return update_all(self)

            monkeypatch.setattr(Station, "update_all", counting)
            station = station_group.metadata
            monkeypatch.undo()
        finally:
            m.close_mth5()
            close_open_files()
        assert list(station.runs.keys()) == list(RUNS)
        assert updates == ["mt01"]

    def test_station_metadata_work_does_not_grow_with_runs(self, tmp_path, monkeypatch):
        """The run keys taken and station updates made do not grow with the runs."""
        counts = []
        for n_runs in (5, 10):
            runs = {f"r{index:02d}": ["hx"] for index in range(n_runs)}
            path = make_archive(
                tmp_path / f"station_{n_runs}.h5", run_list=list(runs), runs=runs
            )
            m = MTH5()
            m.open_mth5(path, mode="r")
            try:
                station_group = m.get_station("mt01", survey="test")
                calls = {"keys": 0, "update_run_list": 0, "update_time_period": 0}
                keys = ListDict.keys
                update_run_list = Station.update_run_list
                update_time_period = Station.update_time_period

                def counting_keys(self):
                    if self is station_group._metadata.runs:
                        calls["keys"] += 1
                    return keys(self)

                def counting_run_list(self):
                    calls["update_run_list"] += 1
                    return update_run_list(self)

                def counting_time_period(self):
                    calls["update_time_period"] += 1
                    return update_time_period(self)

                monkeypatch.setattr(ListDict, "keys", counting_keys)
                monkeypatch.setattr(Station, "update_run_list", counting_run_list)
                monkeypatch.setattr(Station, "update_time_period", counting_time_period)
                station = station_group.metadata
                monkeypatch.undo()
            finally:
                m.close_mth5()
                close_open_files()
            assert list(station.runs.keys()) == list(runs)
            counts.append(calls)
        assert counts[0] == counts[1]
