#!/usr/bin/env python
# coding: utf-8

# # Make an MTH5 from Phoenix Data
#
# This example demonstrates how to read Phoenix data into an MTH5 file.  The data comes from example data in [PhoenixGeoPy](https://github.com/torresolmx/PhoenixGeoPy). Here I downloaded those data into a local folder on my computer by forking the main branch.

# ## Imports

# =============================================================================
# Imports
# =============================================================================
from pathlib import Path

import numpy as np
from mt_io.phoenix import PhoenixCollection
from mt_io.phoenix.readers.calibrations import PhoenixCalibration
from mt_metadata.common.mttime import MTime

from mth5 import read_file
from mth5.clients.base import ClientBase
from mth5.mth5 import MTH5


# =============================================================================


class PhoenixClient(ClientBase):
    def __init__(
        self,
        data_path: str | Path,
        sample_rates: list[int] = [150, 24000],
        save_path: str | Path | None = None,
        receiver_calibration_dict: dict | str | Path = {},
        sensor_calibration_dict: dict | str | Path = {},
        mth5_filename: str = "from_phoenix.h5",
        **kwargs: dict,
    ) -> None:
        super().__init__(
            data_path,
            save_path=save_path,
            sample_rates=sample_rates,
            mth5_filename=mth5_filename,
            **kwargs,
        )

        # every calibration file found for a serial, so that the one dated
        # nearest before a recording can be chosen
        self._receiver_calibration_files = {}
        self._sensor_calibration_files = {}
        # coils whose calibration names another model than the recording,
        # logged once each
        self._coil_model_mismatches = set()
        # stages whose calibration has no usable date, logged once each
        self._undated_stages = set()
        # the filter of each name in each survey of a build, read from the
        # archive at most once, and the stages already warned of
        self._survey_filters = {}
        self._filter_mismatches = set()
        self.receiver_calibration_dict = receiver_calibration_dict
        self.sensor_calibration_dict = sensor_calibration_dict

        self.collection = PhoenixCollection(self.data_path)

    @property
    def receiver_calibration_dict(self) -> dict:
        """Receiver calibrations.

        Returns
        -------
        dict
            Dictionary mapping receiver IDs to calibration file paths.

        Examples
        --------
        >>> client = PhoenixClient('data/path')
        >>> client.receiver_calibration_dict = {'RX001': Path('RX001_rxcal.json')}
        >>> client.receiver_calibration_dict
        {'RX001': Path('RX001_rxcal.json')}
        """
        return self._receiver_calibration_dict

    @receiver_calibration_dict.setter
    def receiver_calibration_dict(self, value: dict | str | Path) -> None:
        """Set receiver calibration dictionary from dict or path.

        A folder is searched for the receiver calibrations EMpower exports
        (.rxcal.json) and for its binary receiver calibrations (.rxcal). A
        binary file whose .rxcal.json export is beside it, in a folder or
        given on its own, is left to the export. mt-io computes the values
        of a binary file below the recorded frequencies of each band, so
        they are close to those of the export but not the same.

        Parameters
        ----------
        value : dict or str or Path
            Dictionary of calibrations or path to calibration files.

        Raises
        ------
        TypeError
            If value is not a dict, str, or Path.

        Examples
        --------
        >>> client = PhoenixClient('data/path')
        >>> client.receiver_calibration_dict = 'calibrations/'
        >>> client.receiver_calibration_dict  # doctest: +SKIP
        {'RX001': Path('calibrations/RX001_rxcal.json'), ...}
        """
        self._receiver_calibration_dict = {}
        self._receiver_calibration_files = {}
        if isinstance(value, dict):
            self._receiver_calibration_dict = value
        elif isinstance(value, (str, Path)):
            receiver_path = Path(value)
            if receiver_path.is_dir():
                self._receiver_calibration_dict = {}
                binary = [
                    fn
                    for fn in receiver_path.rglob("*.rxcal")
                    if not fn.with_name(f"{fn.name}.json").exists()
                ]
                for fn in (
                    list(receiver_path.rglob("*.rxcal.json"))
                    + list(receiver_path.rglob("*.rx_cal.json"))
                    + binary
                ):
                    key = fn.stem.split(".")[0].split("_")[0]
                    self._receiver_calibration_dict[key] = fn
                    self._receiver_calibration_files.setdefault(key, []).append(fn)
            elif receiver_path.is_file():
                self._receiver_calibration_dict = {}
                if receiver_path.suffix.lower() == ".rxcal":
                    receiver_path = self._get_receiver_export(receiver_path)
                key = receiver_path.stem.split(".")[0].split("_")[0]
                self._receiver_calibration_dict[key] = receiver_path
        elif value is None:
            pass
        else:
            raise TypeError(f"type {type(value)} not supported.")

    @property
    def sensor_calibration_dict(self) -> dict:
        """Sensor calibration dictionary.

        Returns
        -------
        dict
            Dictionary mapping sensor IDs to PhoenixCalibration objects.

        Examples
        --------
        >>> client = PhoenixClient('data/path')
        >>> client.sensor_calibration_dict = {'H001': PhoenixCalibration('H001_scal.json')}
        >>> client.sensor_calibration_dict['H001']  # doctest: +SKIP
        <PhoenixCalibration object>
        """
        return self._sensor_calibration_dict

    @sensor_calibration_dict.setter
    def sensor_calibration_dict(self, value: dict | str | Path) -> None:
        """Set sensor calibration dictionary from dict or path.

        A folder is searched for the coil calibrations EMpower exports
        (.scal.json) and for its binary coil calibrations (.scal). A binary
        file whose .scal.json export is beside it is left to the export.

        Parameters
        ----------
        value : dict or str or Path
            Dictionary of calibrations or path to calibration files.

        Raises
        ------
        ValueError
            If value is not a dict, str, or Path.

        Examples
        --------
        >>> client = PhoenixClient('data/path')
        >>> client.sensor_calibration_dict = 'calibrations/'
        >>> client.sensor_calibration_dict  # doctest: +SKIP
        {'H001': <PhoenixCalibration object>, ...}
        """
        self._sensor_calibration_dict = {}
        self._sensor_calibration_files = {}
        if isinstance(value, dict):
            self._sensor_calibration_dict = value
        elif isinstance(value, (str, Path)):
            self._sensor_calibration_dict = {}
            cal_path = Path(value)
            if cal_path.is_dir():
                binary = [
                    fn
                    for fn in cal_path.rglob("*.scal")
                    if not fn.with_name(f"{fn.name}.json").exists()
                ]
                for fn in list(cal_path.rglob("*scal.json")) + binary:
                    key = fn.stem.split(".")[0].split("_")[0]
                    self._sensor_calibration_dict[key] = PhoenixCalibration(fn)
                    self._sensor_calibration_files.setdefault(key, []).append(
                        self._sensor_calibration_dict[key]
                    )
            elif cal_path.is_file():
                if not cal_path.exists():
                    raise IOError(f"Could not find {cal_path}")
                key = cal_path.stem.split(".")[0].split("_")[0]
                self._sensor_calibration_dict[key] = PhoenixCalibration(cal_path)
        elif value is None:
            pass
        else:
            raise ValueError("calibration_path cannot be None")

    def _get_receiver_export(self, fn: Path) -> Path:
        """The JSON export beside a binary receiver calibration, if any.

        Parameters
        ----------
        fn : Path
            A binary receiver calibration (.rxcal).

        Returns
        -------
        Path
            Its EMpower export, the same name with .json added, when that is
            beside it; otherwise the binary file itself.
        """
        export = fn.with_name(f"{fn.name}.json")
        if export.exists():
            self.logger.info(f"Using {export.name}, the EMpower export of {fn.name}")
            return export
        return fn

    def _nearest_calibration(self, serial: str, candidates: list, start: MTime):
        """The calibration of `serial` dated nearest before `start`.

        A calibration folder can hold several calibrations of one receiver
        or coil, made before and after a survey. The one in use is the
        last made before the recording; if every one is later, the first of
        them is taken, with a warning.

        Parameters
        ----------
        serial : str
            Serial number of the receiver or coil.
        candidates : list
            PhoenixCalibration objects or paths of its calibration files.
        start : MTime
            Start of the recording.

        Returns
        -------
        PhoenixCalibration or Path
            The chosen calibration.
        """
        dated = []
        for item in candidates:
            cal = (
                item
                if isinstance(item, PhoenixCalibration)
                else PhoenixCalibration(item)
            )
            dated.append((cal.calibration_date, cal.cal_fn.name, item))
        dated.sort(key=lambda x: (x[0], x[1]))
        before = [x for x in dated if x[0] <= start]
        if before:
            date, name, item = before[-1]
        else:
            date, name, item = dated[0]
            self.logger.warning(
                f"Every calibration of {serial} is dated after the recording "
                f"of {start.isoformat()}; using the first, {name} of {date.isoformat()}"
            )
        if len(dated) > 1:
            self.logger.info(
                f"Calibration of {serial} for the recording of {start.isoformat()}: "
                f"{name} of {date.isoformat()}"
            )
        return item

    def _chosen_by_date(
        self, calibration_files: dict, serial: str | None, start: MTime | None
    ) -> bool:
        """True if the calibration of `serial` is chosen by date.

        It is when the start of the recording is known and the calibration
        folder holds more than one calibration of the serial.
        """
        return start is not None and len(calibration_files.get(serial, [])) > 1

    def _date_stage_names(
        self, ch_ts, collection_metadata, component: str, start: MTime | None
    ) -> None:
        """Add the calibration time to the names of stages chosen by date.

        MTH5 keeps one filter of a name in a survey, so the stages built from
        a calibration chosen among several of a serial are named with its
        date and time in UTC, ``<name>_<YYYYMMDD>_<HHMMSS>``: the receiver
        lowpass when the receiver has several calibrations, and the coil
        table of a magnetic channel when its coil has several. The name
        changes in the channel response and in the channel metadata's list
        of filters together.

        Parameters
        ----------
        ch_ts : ChannelTS or list of ChannelTS
            The channel of a file as read, or the bursts of a segmented file.
        collection_metadata : PhoenixReceiverMetadata
            Receiver metadata of the station.
        component : str
            Channel component, such as 'h1' or 'e1'.
        start : MTime or None
            Start of the station's recording.

        Notes
        -----
        A stage with no usable calibration date (none, the empty date of
        mt-metadata, or a date at or before 1970-01-01) keeps its name, with
        a warning logged once for the name in a build.
        """
        date_lowpass = self._chosen_by_date(
            self._receiver_calibration_files, collection_metadata.instrument_id, start
        )
        coil_name = None
        if component.startswith("h"):
            try:
                sensor = getattr(collection_metadata, f"{component}_metadata").sensor
                sensor_id = sensor.id
            except (AttributeError, ValueError):
                sensor_id = None
            if self._chosen_by_date(self._sensor_calibration_files, sensor_id, start):
                coil_name = f"coil_{sensor_id}_response".lower()
        if not date_lowpass and coil_name is None:
            return

        epoch = MTime(time_stamp=0)
        for item in ch_ts if isinstance(ch_ts, list) else [ch_ts]:
            for stage in item.channel_response.filters_list:
                name = stage.name.lower()
                if not (
                    name == coil_name or (date_lowpass and name.endswith("_lowpass"))
                ):
                    continue
                date = stage.calibration_date
                if date is None or date == MTime() or date <= epoch:
                    if name not in self._undated_stages:
                        self._undated_stages.add(name)
                        self.logger.warning(
                            f"Stage {stage.name} of {component} has no usable "
                            "calibration date; its name is left without one."
                        )
                    continue
                dated_name = f"{stage.name}_{date.time_stamp.strftime('%Y%m%d_%H%M%S')}"
                for applied in item.channel_metadata.filters:
                    if applied.name.lower() == name:
                        applied.name = dated_name
                stage.name = dated_name

    @staticmethod
    def _same_filter(stage, stored) -> bool:
        """True if two filters agree in type, units, gain and response table."""
        if (stage.type, stage.units_in, stage.units_out) != (
            stored.type,
            stored.units_in,
            stored.units_out,
        ):
            return False
        if not np.isclose(stage.gain, stored.gain):
            return False
        for attr in ("frequencies", "amplitudes", "phases"):
            values = getattr(stage, attr, None)
            stored_values = getattr(stored, attr, None)
            if values is None and stored_values is None:
                continue
            if values is None or stored_values is None:
                return False
            values = np.asarray(values)
            stored_values = np.asarray(stored_values)
            if values.shape != stored_values.shape or not np.allclose(
                values, stored_values
            ):
                return False
        return True

    def _check_stored_filters(
        self, ch_ts, survey_group, station_id: str, component: str
    ) -> None:
        """Warn where a stage differs from the filter of its name in the survey.

        MTH5 keeps one filter of a name in a survey: a channel whose stage
        has the name of a stored filter is read back with the stored one.
        Each stage is compared with the filter of its name written earlier
        in this build or already in the archive, and a difference in type,
        units, gain or response table is logged once for the stage and the
        station. What is stored is not changed.

        Parameters
        ----------
        ch_ts : ChannelTS or list of ChannelTS
            The channel of a file as read, or the bursts of a segmented file,
            which share one response.
        survey_group : SurveyGroup
            The survey the channel is written to.
        station_id : str
            Station of the channel.
        component : str
            Channel component, such as 'h1' or 'e1'.
        """
        if isinstance(ch_ts, list):
            if not ch_ts:
                return
            ch_ts = ch_ts[0]
        survey_path = survey_group.hdf5_group.name
        for stage in ch_ts.channel_response.filters_list:
            # MTH5 stores a filter under this form of its name
            name = stage.name.replace("/", " per ").lower()
            key = (survey_path, name)
            if key not in self._survey_filters:
                filters_group = survey_group.filters_group
                if name in filters_group.filter_dict:
                    stored = filters_group.to_filter_object(name)
                else:
                    stored = stage.copy()
                self._survey_filters[key] = stored
            if self._same_filter(stage, self._survey_filters[key]):
                continue
            if (key, station_id) in self._filter_mismatches:
                continue
            self._filter_mismatches.add((key, station_id))
            self.logger.warning(
                f"Stage {name} of {component} at station {station_id} differs "
                f"from the filter of that name already in the survey; MTH5 keeps "
                f"the stored filter, and {component} will use it."
            )

    def _get_station_start(self, station_dict: dict) -> MTime | None:
        """The earliest start of the runs of a station, None if not known."""
        try:
            return MTime(time_stamp=min(df.start.min() for df in station_dict.values()))
        except (AttributeError, TypeError, ValueError):
            return None

    def _get_receiver_calibration(self, serial: str, start: MTime | None):
        """The receiver calibration of `serial` for a recording from `start`."""
        if self._chosen_by_date(self._receiver_calibration_files, serial, start):
            return self._nearest_calibration(
                serial, self._receiver_calibration_files[serial], start
            )
        return self.receiver_calibration_dict[serial]

    def _get_coil_calibration(
        self, collection_metadata, component: str, start: MTime | None = None
    ):
        """The sensor calibration of the coil on a magnetic channel.

        Parameters
        ----------
        collection_metadata : PhoenixReceiverMetadata
            Receiver metadata of the station.
        component : str
            Channel component, such as 'h1' or 'e1'.
        start : MTime, optional
            Start of the recording, to choose among several calibrations of
            the coil.

        Returns
        -------
        PhoenixCalibration, str, Path or None
            The calibration of the channel's coil, None for an electric
            channel or a coil with no calibration.

        Notes
        -----
        A binary coil calibration names the coil model, which its JSON
        export does not. Where it names another model than the receiver
        metadata of the recording for the same serial, the calibration is
        still used and the difference is logged as a warning.
        """
        if not component.startswith("h"):
            return None
        try:
            sensor = getattr(collection_metadata, f"{component}_metadata").sensor
            sensor_id = sensor.id
        except (AttributeError, ValueError):
            return None
        if self._chosen_by_date(self._sensor_calibration_files, sensor_id, start):
            calibration = self._nearest_calibration(
                sensor_id, self._sensor_calibration_files[sensor_id], start
            )
        elif sensor_id in self.sensor_calibration_dict:
            calibration = self.sensor_calibration_dict[sensor_id]
        else:
            self.logger.warning(
                f"Could not find coil {sensor_id} in sensor calibrations."
            )
            return None
        self._check_coil_model(sensor, component, calibration)
        return calibration

    def _check_coil_model(self, sensor, component: str, calibration) -> None:
        """Log a coil whose calibration names another model than the recording.

        Parameters
        ----------
        sensor : Sensor
            The sensor of the magnetic channel, from the receiver metadata.
        component : str
            Channel component, such as 'h1'.
        calibration : PhoenixCalibration, str or Path
            The calibration chosen for the coil; only a PhoenixCalibration
            read from a binary file holds the model.
        """
        if not isinstance(calibration, PhoenixCalibration):
            return
        calibrated_model = getattr(calibration.obj, "sensor_model", None)
        recorded_model = sensor.model
        if not calibrated_model or not recorded_model:
            return
        if calibrated_model.strip().lower() == recorded_model.strip().lower():
            return
        key = (sensor.id, calibration.cal_fn.name, recorded_model)
        if key in self._coil_model_mismatches:
            return
        self._coil_model_mismatches.add(key)
        self.logger.warning(
            f"Coil {sensor.id} on {component} is recorded as {recorded_model} in "
            f"the receiver metadata, but its calibration {calibration.cal_fn.name} "
            f"was made for {calibrated_model}; the calibration of serial "
            f"{sensor.id} is used."
        )

    def make_mth5_from_phoenix(self, **kwargs: dict) -> str | Path | None:
        """Make an MTH5 from Phoenix files.

        Split into runs, account for filters. Updates the MTH5 file with Phoenix data.

        Parameters
        ----------
        **kwargs : dict
            Optional keyword arguments to override instance attributes.

        Returns
        -------
        str, Path, or None
            Path to the saved MTH5 file.

        Notes
        -----
        The runs are those of ``PhoenixCollection.get_runs``: continuous
        files (td_150) make one run for as long as they join, and each burst
        of a segmented file (td_24k) is a run of its own, numbered per
        station in the order of the burst starts (sr24k_0001, sr24k_0002,
        ...). For a segmented file ``read_file`` gives every burst in a list,
        and the row's ``segment`` names the one that belongs to the run.

        The reader builds each channel's response from the receiver
        calibration and, for a magnetic channel, the calibration of its coil
        from ``sensor_calibration_dict``, so the coil stage comes first in
        the chain and carries the coil's name. Where a calibration folder
        holds several calibrations of one receiver or coil, the one dated
        nearest before the start of the station's recording is used, and
        the stages built from it are named with its date and time as well
        (``_date_stage_names``), as MTH5 keeps one filter of a name in a
        survey. A stage whose name the survey already holds for another
        filter is logged as a warning (``_check_stored_filters``).

        Examples
        --------
        >>> client = PhoenixClient('data/path', save_path='output.h5')
        >>> client.make_mth5_from_phoenix()
        'output.h5'
        """
        for key, value in kwargs.items():
            if value is not None:
                setattr(self, key, value)

        run_dict = self.get_run_dict()
        self._undated_stages = set()
        self._survey_filters = {}
        self._filter_mismatches = set()

        with MTH5(**self.h5_kwargs) as m:
            m.open_mth5(self.save_path, self.mth5_file_mode)

            for station_id, station_dict in run_dict.items():
                collection_metadata = self.collection.metadata_dict[station_id]
                survey_metadata = collection_metadata.survey_metadata
                survey_group = m.add_survey(survey_metadata.id)

                station_metadata = self.collection.metadata_dict[
                    station_id
                ].station_metadata
                station_group = survey_group.stations_group.add_station(
                    station_metadata.id, station_metadata=station_metadata
                )
                # the start of the recording, to choose among calibrations
                station_start = self._get_station_start(station_dict)
                # get receiver calibration file if it exists
                try:
                    rxcal_fn = self._get_receiver_calibration(
                        collection_metadata.instrument_id, station_start
                    )
                except KeyError:
                    rxcal_fn = None
                    self.logger.warning(
                        f"Could not find receiver {collection_metadata.instrument_id} in "
                        f"receiver calibrations dict {self.receiver_calibration_dict}."
                    )
                # the bursts of the segmented files of the last run, so that
                # a file is read once for the runs of all its bursts
                file_bursts = {}
                # loop over runs for the station and add channels to the run group
                for run_id, run_df in station_dict.items():
                    run_metadata = collection_metadata.run_metadata
                    run_metadata.id = run_id
                    run_metadata.sample_rate = float(run_df.sample_rate.unique()[0])

                    run_group = station_group.add_run(
                        run_metadata.id, run_metadata=run_metadata
                    )
                    run_bursts = {}
                    for row in run_df.itertuples():
                        try:
                            ch_ts = file_bursts.get(row.fn)
                            if ch_ts is None:
                                ch_ts = read_file(
                                    row.fn,
                                    **{
                                        "channel_map": collection_metadata.channel_map,
                                        "rxcal_fn": rxcal_fn,
                                        "scal_fn": self._get_coil_calibration(
                                            collection_metadata,
                                            row.component,
                                            station_start,
                                        ),
                                    },
                                )
                                # once per file read, as the bursts of a file
                                # are used again by the runs that follow
                                self._date_stage_names(
                                    ch_ts,
                                    collection_metadata,
                                    row.component,
                                    station_start,
                                )
                                self._check_stored_filters(
                                    ch_ts,
                                    survey_group,
                                    station_metadata.id,
                                    row.component,
                                )
                        except OSError as error:
                            self.logger.warning(
                                f"OSError: skipping {row.fn.name} likely too small.  Error: {error}"
                            )
                            continue

                        # a segmented file gives a list of its bursts; the
                        # row names its burst by position, and int() converts
                        # a nullable or float segment from other versions of
                        # mt-io to a list index
                        if isinstance(ch_ts, list):
                            run_bursts[row.fn] = ch_ts
                            ch_ts = ch_ts[int(row.segment)]

                        # check to make sure all filters are applied True
                        # this is a hack for now.
                        for f in ch_ts.channel_metadata.filters:
                            f.applied = True

                        # add channel to the run group
                        run_group.from_channel_ts(ch_ts)

                    run_group.update_metadata()
                    file_bursts = run_bursts

                station_group.update_metadata()
            survey_group.update_metadata()

        return self.save_path
