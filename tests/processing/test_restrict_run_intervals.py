"""restrict_run_intervals_to_simultaneous finds overlaps without iterating rows."""

import pandas as pd
import pytest

from mth5.processing.kernel_dataset import KernelDataset, intervals_overlap, overlap

T0 = pd.Timestamp("2020-01-01T00:00:00+00:00")


def interval_frame(stations, unit="ns", index=None):
    """A kernel dataset frame from {station: [(start s, end s), ...]}.

    A time of None is NaT.
    """
    rows = []
    for station, intervals in stations.items():
        for i_run, (start, end) in enumerate(intervals):
            rows.append(
                {
                    "survey": "test",
                    "station": station,
                    "run": f"{station}_{i_run:03d}",
                    "start": (
                        None if start is None else T0 + pd.Timedelta(seconds=start)
                    ),
                    "end": None if end is None else T0 + pd.Timedelta(seconds=end),
                    "sample_rate": 1.0,
                    "n_samples": 100 + i_run,
                    "has_data": True,
                    "input_channels": ["hx", "hy"],
                    "channel_scale_factors": {"hx": 1.0, "hy": 1.0},
                    "fc": pd.NA,
                    "remote": station == "remote",
                    "mth5_obj": None,
                }
            )
    df = pd.DataFrame(rows, index=index)
    df["start"] = pd.to_datetime(df.start, utc=True).dt.as_unit(unit)
    df["end"] = pd.to_datetime(df.end, utc=True).dt.as_unit(unit)
    return df


def restrict_by_loop(df, local_station_id, remote_station_id):
    """The overlaps found one pair of rows at a time, as a reference."""
    local_df = df[df.station == local_station_id]
    remote_df = df[df.station == remote_station_id]
    sub_runs = []
    for _, local_row in local_df.iterrows():
        for _, remote_row in remote_df.iterrows():
            times = (local_row.start, local_row.end, remote_row.start, remote_row.end)
            if intervals_overlap(*times):
                olap_start, olap_end = overlap(*times)
                for row in (local_row, remote_row):
                    row = row.copy(deep=True)
                    row.start = olap_start
                    row.end = olap_end
                    sub_runs.append(row)
    new_df = pd.DataFrame(sub_runs).reset_index(drop=True)
    if new_df.empty:
        raise ValueError("do not overlap")
    return new_df


def kernel_dataset():
    kd = KernelDataset()
    kd.local_station_id = "local"
    kd.remote_station_id = "remote"
    return kd


CASES = {
    "partial overlap": {"local": [(0, 100)], "remote": [(50, 150)]},
    "touching end": {"local": [(0, 100)], "remote": [(100, 200)]},
    "touching start": {"local": [(100, 200)], "remote": [(0, 100)]},
    "remote inside": {"local": [(0, 100)], "remote": [(20, 80)]},
    "local inside": {"local": [(20, 80)], "remote": [(0, 100)]},
    "identical": {"local": [(0, 100)], "remote": [(0, 100)]},
    "zero length local": {"local": [(50, 50)], "remote": [(0, 100)]},
    "zero length both": {"local": [(50, 50)], "remote": [(50, 50)]},
    "three stations": {
        "other": [(0, 300)],
        "local": [(0, 100)],
        "remote": [(50, 150)],
    },
    "many to many": {
        "local": [(0, 100), (100, 200), (250, 300)],
        "remote": [(50, 120), (150, 260), (280, 400)],
    },
    "unsorted local rows": {"local": [(200, 300), (0, 100)], "remote": [(50, 250)]},
    "remote rows first": {"remote": [(50, 250)], "local": [(0, 100), (200, 300)]},
    "remote end before start": {"local": [(0, 100)], "remote": [(50, 40)]},
    "equal starts, remote reversed": {"local": [(0, 100)], "remote": [(0, -10)]},
    "local end before start": {"local": [(60, 10)], "remote": [(0, 100)]},
    "one local end before start": {
        "local": [(60, 10), (0, 100)],
        "remote": [(0, 100)],
    },
}

FAILING_CASES = {
    "no overlap": {"local": [(0, 100)], "remote": [(200, 300)]},
    "local end missing": {"local": [(0, None)], "remote": [(50, 150)]},
    "remote start missing": {"local": [(0, 100)], "remote": [(None, 150)]},
}


class TestRestrictRunIntervals:
    """The overlaps equal those of the pairwise loop."""

    @pytest.mark.parametrize("unit", ["ns", "us"])
    @pytest.mark.parametrize("case", list(CASES))
    def test_restrict_equals_loop(self, case, unit):
        """Rows, order, cells and dtypes equal the pairwise loop's."""
        df = interval_frame(CASES[case], unit=unit)
        result = kernel_dataset().restrict_run_intervals_to_simultaneous(df)
        expected = restrict_by_loop(df, "local", "remote")
        pd.testing.assert_frame_equal(result, expected, check_exact=True)

    def test_restrict_with_index_not_default(self):
        """A frame whose index is not a range gives the loop's rows."""
        df = interval_frame(CASES["many to many"], index=[10, 7, 3, 99, 4, 5])
        result = kernel_dataset().restrict_run_intervals_to_simultaneous(df)
        expected = restrict_by_loop(df, "local", "remote")
        pd.testing.assert_frame_equal(result, expected, check_exact=True)

    @pytest.mark.parametrize("case", list(FAILING_CASES))
    def test_restrict_raises_as_loop(self, case):
        """Intervals the loop finds no overlap in raise ValueError."""
        df = interval_frame(FAILING_CASES[case])
        with pytest.raises(ValueError, match="do not overlap"):
            restrict_by_loop(df, "local", "remote")
        with pytest.raises(ValueError, match="do not overlap"):
            kernel_dataset().restrict_run_intervals_to_simultaneous(df)

    def test_restrict_does_not_iterate_rows(self, monkeypatch):
        """No row of the frame is iterated to find the overlaps."""
        df = interval_frame(CASES["many to many"])
        iterated = []
        iterrows = pd.DataFrame.iterrows

        def counting(self):
            for item in iterrows(self):
                iterated.append(item[0])
                yield item

        monkeypatch.setattr(pd.DataFrame, "iterrows", counting)
        result = kernel_dataset().restrict_run_intervals_to_simultaneous(df)
        monkeypatch.undo()
        assert len(result) == 10
        assert iterated == []


class TestRestrictOtherTimes:
    """Times the arrays cannot compare as timestamps give the loop's result."""

    def test_restrict_times_beyond_nanoseconds(self):
        """Times in seconds outside the nanosecond range give the loop's rows."""
        df = interval_frame({"local": [(0, 100)], "remote": [(50, 150)]}, unit="s")
        df.loc[df.station == "local", "end"] = pd.Timestamp(
            "2300-01-01", tz="UTC"
        ).as_unit("s")
        result = kernel_dataset().restrict_run_intervals_to_simultaneous(df)
        expected = restrict_by_loop(df, "local", "remote")
        pd.testing.assert_frame_equal(result, expected, check_exact=True)

    def test_restrict_object_times(self):
        """Time columns of objects give the loop's rows."""
        df = interval_frame(CASES["many to many"])
        df["start"] = df.start.astype(object)
        df["end"] = df.end.astype(object)
        result = kernel_dataset().restrict_run_intervals_to_simultaneous(df)
        expected = restrict_by_loop(df, "local", "remote")
        pd.testing.assert_frame_equal(result, expected, check_exact=True)

    def test_restrict_object_times_missing(self):
        """Time columns of objects with a missing time raise as the loop does."""
        df = interval_frame(FAILING_CASES["local end missing"])
        df["start"] = df.start.astype(object)
        df["end"] = df.end.astype(object)
        with pytest.raises(ValueError, match="do not overlap"):
            restrict_by_loop(df, "local", "remote")
        with pytest.raises(ValueError, match="do not overlap"):
            kernel_dataset().restrict_run_intervals_to_simultaneous(df)
