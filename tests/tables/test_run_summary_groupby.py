"""to_run_summary builds the run summary without a loop over the groups."""

import h5py
import numpy as np
import pandas as pd
import pytest
from mt_metadata.transfer_functions import (
    ALLOWED_INPUT_CHANNELS,
    ALLOWED_OUTPUT_CHANNELS,
)
from pandas.api.typing import DataFrameGroupBy

from mth5 import CHANNEL_DTYPE, RUN_SUMMARY_COLUMNS
from mth5.mth5 import MTH5
from mth5.tables.channel_table import ChannelSummaryTable
from mth5.utils.helpers import close_open_files


@pytest.fixture
def archive(tmp_path):
    """Two stations, runs with different channels, one channel left empty."""
    path = tmp_path / "runs.h5"
    m = MTH5(file_version="0.2.0")
    m.open_mth5(path, mode="w")
    m.add_survey("test")
    layout = {
        "mt01": {"b": ["hx", "ex", "hy"], "a": ["ex", "ey", "hx", "hy", "hz"]},
        "mt02": {"a": ["hy", "hx", "temperature"], "c": ["hx"]},
    }
    for station_id, runs in layout.items():
        station = m.add_station(station_id, survey="test")
        for index, (run_id, components) in enumerate(runs.items()):
            run = station.add_run(run_id)
            for component in components:
                ch_type = {"e": "electric", "h": "magnetic"}.get(
                    component[0], "auxiliary"
                )
                data = np.arange(50 + 10 * index, dtype=float)
                if station_id == "mt02" and component == "hx":
                    data = np.zeros_like(data)
                channel = run.add_channel(component, ch_type, data)
                channel.metadata.sample_rate = 4.0 * (index + 1)
                channel.metadata.time_period.start = (
                    f"2020-01-0{index + 1}T00:00:00+00:00"
                )
                channel.write_metadata()
    m.channel_summary.summarize()
    yield m
    m.close_mth5()
    close_open_files()


def run_summary_by_loop(ch_summary_df):
    """The run summary built one group at a time, as a reference."""
    row_list = []
    for _, group in ch_summary_df.groupby(["survey", "station", "run"]):
        row = dict([(key, None) for key in RUN_SUMMARY_COLUMNS])
        for key in [
            "survey",
            "station",
            "run",
            "start",
            "end",
            "sample_rate",
            "run_hdf5_reference",
            "station_hdf5_reference",
        ]:
            row[key] = group[key].iloc[0]
        row["n_samples"] = group.n_samples.max()
        channels = group.component.to_list()
        row["input_channels"] = [x for x in channels if x in ALLOWED_INPUT_CHANNELS]
        row["output_channels"] = [x for x in channels if x in ALLOWED_OUTPUT_CHANNELS]
        row["channel_scale_factors"] = dict(zip(channels, len(channels) * [1.0]))
        row["has_data"] = False not in group.has_data.values
        row_list.append(row)
    run_summary_df = pd.DataFrame(data=row_list)
    run_summary_df.sort_values(by=["station", "start"], inplace=True)
    run_summary_df["duration"] = [
        x.total_seconds() for x in run_summary_df.end - run_summary_df.start
    ]
    return run_summary_df


def with_reference_paths(df, m):
    """Replace HDF5 references, which compare by identity, with their paths."""
    df = df.copy()
    for column in ["run_hdf5_reference", "station_hdf5_reference"]:
        df[column] = [m.from_reference(ref).hdf5_group.name for ref in df[column]]
    return df


def table_of(df):
    """A channel summary table that hands out the given frame."""
    table = ChannelSummaryTable.__new__(ChannelSummaryTable)
    table._has_entries = lambda: True
    table.to_dataframe = lambda: df.copy()
    return table


def channel_rows(**columns):
    """Four channel rows of two runs, the given columns replacing the defaults."""
    df = pd.DataFrame(
        {
            "survey": ["test"] * 4,
            "station": ["mt01"] * 4,
            "run": ["b", "a", "a", "b"],
            "component": ["ex", "hx", "ex", "hx"],
            "start": pd.to_datetime(
                ["2020-01-03", "2020-01-01", "2020-01-02", "2020-01-04"], utc=True
            ),
            "end": pd.to_datetime(["2020-01-05"] * 4, utc=True),
            "n_samples": [10, 20, 30, 40],
            "sample_rate": [4.0, 1.0, 2.0, 8.0],
            "has_data": [True, True, False, True],
            "run_hdf5_reference": [None] * 4,
            "station_hdf5_reference": [None] * 4,
        }
    )
    for key, values in columns.items():
        df[key] = values
    return df


class TestRunSummaryGroups:
    """The run summary of an archive equals the one built group by group."""

    def test_run_summary_does_not_iterate_groups(self, archive, monkeypatch):
        """No group of the channel summary is iterated to build the run summary."""
        counted = []
        iterate = DataFrameGroupBy.__iter__

        def counting(self):
            for item in iterate(self):
                counted.append(item[0])
                yield item

        monkeypatch.setattr(DataFrameGroupBy, "__iter__", counting)
        run_summary = archive.channel_summary.to_run_summary()
        monkeypatch.undo()
        assert len(run_summary) == 4
        assert counted == []

    def test_run_summary_equals_loop(self, archive):
        """Every cell, dtype, column and row equals the run summary built per group."""
        table = archive.channel_summary
        expected = run_summary_by_loop(table.to_dataframe())
        result = table.to_run_summary()
        assert list(result.columns) == list(expected.columns)
        pd.testing.assert_frame_equal(
            with_reference_paths(result, archive),
            with_reference_paths(expected, archive),
            check_exact=True,
        )
        has_data = result.loc[result.station == "mt02", "has_data"].tolist()
        assert has_data == [False, False]


class TestRunSummaryColumns:
    """Channel summary columns of other dtypes give what the loop gave."""

    @pytest.mark.parametrize(
        "columns",
        [
            {
                "start": pd.to_datetime(
                    [None, "2020-01-01", "2020-01-02", "2020-01-04"], utc=True
                ),
                "sample_rate": [np.nan, 1.0, 2.0, 8.0],
            },
            {
                "survey": pd.Categorical(["test"] * 4, categories=["test", "x"]),
                "station": pd.Categorical(["mt01"] * 4, categories=["mt00", "mt01"]),
                "run": pd.Categorical(["b", "a", "a", "b"], categories=["a", "b", "c"]),
            },
            {"sample_rate": np.array([4.0, 1.0, 2.0, 8.0], dtype=np.float32)},
            {"has_data": pd.array([True, pd.NA, False, True], dtype="boolean")},
        ],
        ids=["missing_first_row", "categorical_keys", "float32_rate", "na_has_data"],
    )
    def test_run_summary_equals_loop_for_columns(self, columns):
        """Cells, dtypes and rows equal the run summary built per group."""
        df = channel_rows(**columns)
        result = table_of(df).to_run_summary()
        pd.testing.assert_frame_equal(result, run_summary_by_loop(df), check_exact=True)


class TestEmptyRunSummary:
    """An empty channel summary gives an empty run summary."""

    def test_empty_channel_summary_gives_empty_run_summary(self, tmp_path):
        """A channel summary without rows gives a run summary without rows."""
        with h5py.File(tmp_path / "empty.h5", "w") as h5:
            dataset = h5.create_dataset(
                "channel_summary", (0,), maxshape=(None,), dtype=CHANNEL_DTYPE
            )
            result = ChannelSummaryTable(dataset).to_run_summary()
        assert result.empty
        assert list(result.columns) == RUN_SUMMARY_COLUMNS
