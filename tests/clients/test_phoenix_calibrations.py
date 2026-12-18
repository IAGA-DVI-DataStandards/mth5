"""PhoenixClient calibrates Phoenix channels from EMpower JSON files.

The station is written here in the MTU-5C layout: a 128 byte header and a
td_150 file of float32 samples for E1 and H1, with a recmeta.json, and the
calibrations beside it: a receiver calibration (rxcal.json of flat bands,
or the binary rxcal) and a coil calibration (scal.json, or the binary scal)
of a flat gain.
"""

import json
import struct
import time

import numpy as np
import pytest
from mt_io.phoenix.readers import PhoenixCalibration
from mt_metadata.common.mttime import MTime

from mth5.clients.phoenix import PhoenixClient
from mth5.mth5 import MTH5
from mth5.utils.helpers import close_open_files

RECORDING_ID = 1619493876
COIL = 50001
COIL_GAIN = 25.0
DIPOLE = 100.0


def header(channel, electric, recording_id=RECORDING_ID):
    """A 128 byte td_150 header of `channel`, file sequence 1."""
    head = bytearray(128)
    struct.pack_into("<BBH", head, 0, 2, 2, 128)
    head[4:12] = b"MTU-5C\x00\x00"
    head[12:20] = b"10128\x00\x00\x00"
    struct.pack_into("<IBIH", head, 20, recording_id, channel, 1, 360)
    head[52] = 0x08 if electric else 0x00
    struct.pack_into("<HbBIH", head, 59, 150, 0, 4, 64, 0)
    struct.pack_into("<fff", head, 71, 20.0, 10.0, 30.0)
    return bytes(head)


def samples():
    """A sine of a millivolt at 5 Hz, the samples of both channels."""
    t = np.arange(3000) / 150.0
    return (1e-3 * np.sin(2 * np.pi * 5.0 * t)).astype(np.float32)


def flat_band(max_freq, gain=1.0):
    """A calibration band of one gain and zero phase up to `max_freq` Hz."""
    freq = np.logspace(-5, np.log10(max_freq), 40).tolist()
    return {
        "num_records": len(freq),
        "freq_Hz": freq,
        "magnitude": [gain] * len(freq),
        "phs_deg": [0.0] * len(freq),
    }


def write_rxcal(path, stamp, gain=1.0):
    """A receiver calibration of 10128 dated `stamp`, of gain `gain`."""
    bands = [flat_band(f, gain) for f in (10240.0, 2048.0, 225.0, 15.0)]
    path.write_text(
        json.dumps(
            {
                "file_type": "receiver calibration",
                "instrument_type": "MTU-5C",
                "instrument_model": "RMT03",
                "inst_serial": "10128",
                "timestamp_utc": stamp,
                "num_channels": 2,
                "cal_data": [
                    {"tag": tag, "num_of_responses": 4, "chan_data": bands}
                    for tag in ("E1", "H1")
                ],
            }
        )
    )
    return path


def write_scal(path, stamp, gain=COIL_GAIN):
    """A calibration of coil COIL dated `stamp`, `gain` mV/nT throughout."""
    path.write_text(
        json.dumps(
            {
                "file_type": "sensor calibration",
                "instrument_type": "MTU-5C",
                "instrument_model": "RMT03",
                "inst_serial": "10001",
                "sensor_serial": str(COIL),
                "timestamp_utc": stamp,
                "num_channels": 1,
                "cal_data": [
                    {
                        "tag": "H1",
                        "num_of_responses": 1,
                        "chan_data": [flat_band(10240.0, gain)],
                    }
                ],
            }
        )
    )
    return path


def write_binary_scal(
    path, stamp, gain=COIL_GAIN, generation=0x06, n_records=40, model=""
):
    """A binary calibration of coil COIL dated `stamp`, `gain` mV/nT throughout.

    `generation` is the firmware generation in byte 1 and `model` the coil
    model at byte 69, left empty by default.
    """
    freq = np.logspace(-5, np.log10(10240.0), n_records)[::-1]
    header = bytearray(256)
    header[0:4] = bytes([0x05, generation, 0x00, 0x01])
    struct.pack_into("<I", header, 4, stamp)
    header[8:13] = b"10001"
    header[59:64] = str(COIL).encode()
    header[69 : 69 + len(model)] = model.encode()
    header[125:130] = b"RMT03"
    block = bytearray(72)
    block[30:32] = b"H1"
    block[71] = 1
    band = bytearray(12)
    band[11] = len(freq)
    records = b"".join(struct.pack("<3f20x", f, gain, 0.0) for f in freq)
    path.write_bytes(bytes(header + block + band) + records)
    return path


# recorded frequencies of each band of a binary receiver calibration, and the
# (corner frequency, Q) of the lowpass section of its response
RX_BANDS = [
    ([10240.0, 9600.0, 9216.0, 8192.0, 6400.0, 4096.0, 2048.0, 1024.0], 10100.0, 1.0),
    ([2048.0, 1024.0, 768.0, 512.0, 225.0, 110.0], 990.0, 0.6),
    ([225.0, 110.0, 90.0, 60.0, 24.0, 15.0], 101.0, 0.58),
    ([15.0, 10.0, 7.8, 2.0, 0.5, 0.2], 9.5, 0.7),
]


def rx_section(freq, corner, q):
    """Response of a second-order lowpass of `corner` and `q`."""
    ratio = freq / corner
    return 1 / (1 + 1j * ratio / q - ratio**2)


def write_binary_rxcal(path, stamp, generation=0x06):
    """A binary receiver calibration of 10128 dated `stamp`, E1 and H1.

    Each band records a lowpass of the form mt-io computes below the band,
    with the delay EMpower takes out on export, so that mt-io reads it.
    """
    header = bytearray(256)
    header[0:4] = bytes([0x06, generation, 0x00, 0x01])
    struct.pack_into("<I", header, 4, stamp)
    header[8:13] = b"10128"
    header[125:130] = b"RMT03"
    blocks = b""
    for tag in (b"E1", b"H1"):
        block = bytearray(72)
        block[30:32] = tag
        block[71] = 4
        blocks += bytes(block)
        for index, (freq, corner, q) in enumerate(RX_BANDS):
            freq = np.array(freq)
            response = rx_section(freq, corner, q) / (1 + 1j * freq / 9665.09)
            if index > 0:
                response *= rx_section(freq, *RX_BANDS[0][1:])
            response *= np.exp(2j * np.pi * freq * 22.0 / 15000.0)
            band = bytearray(12)
            band[0] = index
            band[11] = len(freq)
            blocks += bytes(band)
            blocks += b"".join(
                struct.pack("<3f20x", f, r.real, r.imag) for f, r in zip(freq, response)
            )
    path.write_bytes(bytes(header) + blocks)
    return path


def write_station(
    folder, coil_model="MTC-150", recording_id=RECORDING_ID, station="MT001"
):
    """A station of an E1 and an H1 td_150 file, recorded from `recording_id`."""
    common = {"ga": 1, "lp": 10000, "sampleRate": 150}
    start = MTime(time_stamp=recording_id)
    recmeta = {
        "instid": "10128",
        "start": start.isoformat(),
        "stop": (start + 3600).isoformat(),
        "receiver_commercial_name": "MTU-5C",
        "receiver_model": "RMT03",
        "motherboard": {"mb_fw_ver": "1"},
        "layout": {
            "Station_Name": station,
            "Survey_Name": "TEST",
            "Company_Name": "",
            "Notes": "",
            "Operator": "",
        },
        "channel_map": {"mapping": [{"idx": 0, "tag": "E1"}, {"idx": 1, "tag": "H1"}]},
        "chconfig": {
            "chans": [
                dict(common, tag="E1", length1=50, length2=50, pot_p=1, pot_n=1),
                dict(common, tag="H1", serial=COIL, type_name=coil_model),
            ]
        },
        "timing": {
            "gps_lat": 10.0,
            "gps_lon": 20.0,
            "gps_alt": 30.0,
            "tm_drift": 0.0,
        },
    }
    folder.mkdir(parents=True)
    (folder / "recmeta.json").write_text(json.dumps(recmeta))
    for channel, electric in ((0, True), (1, False)):
        (folder / str(channel)).mkdir()
        stem = f"10128_{recording_id:08X}_{channel}_00000001.td_150"
        (folder / str(channel) / stem).write_bytes(
            header(channel, electric, recording_id) + samples().tobytes()
        )
    return folder


BEFORE = int(MTime(time_stamp="2021-03-01T00:00:00").epoch_seconds)
AFTER = int(MTime(time_stamp="2021-05-26T00:00:00").epoch_seconds)
LATER = int(MTime(time_stamp="2021-06-30T00:00:00").epoch_seconds)


@pytest.fixture
def survey(tmp_path):
    """A station folder and a folder of its calibrations."""
    station = write_station(tmp_path / "data" / "10128_2021-04-27-032436")
    cal = tmp_path / "cal"
    cal.mkdir()
    write_rxcal(cal / "10128_603C2E00.rxcal.json", BEFORE)
    write_scal(cal / f"{COIL}_603C2E00.scal.json", BEFORE)
    return station.parent, cal


def build(data, cal, tmp_path):
    """Run the client with the calibration folder; the path of the MTH5."""
    client = PhoenixClient(
        data,
        sample_rates=[150],
        save_path=tmp_path / "phoenix.h5",
        receiver_calibration_dict=cal,
        sensor_calibration_dict=cal,
    )
    return client.make_mth5_from_phoenix()


class TestPhoenixClientCoils:
    def test_coil_stage_heads_the_chain(self, survey, tmp_path):
        """The archived h1 chain starts at the coil, named for its serial"""
        h5_path = build(*survey, tmp_path)
        try:
            with MTH5() as m:
                m.open_mth5(h5_path, "r")
                h1 = m.get_channel("MT001", "sr150_0001", "h1", survey="TEST")
                response = h1.channel_response
                assert response.names[0] == f"coil_{COIL}_response"
                assert response.names[1] == "mv_to_v"
                assert response.units_in == "nanoTesla"
                assert response.units_out == "Volt"
                names = [f.name for f in h1.metadata.filters]
                assert names == response.names
        finally:
            close_open_files()

    def test_archived_channels_calibrate(self, survey, tmp_path):
        """Read back, e1 calibrates to mV/km and h1 to nT by their gains"""
        h5_path = build(*survey, tmp_path)
        try:
            with MTH5() as m:
                m.open_mth5(h5_path, "r")
                for comp, units, gain in (
                    ("e1", "milliVolt per kilometer", DIPOLE / 1000 * 1e-3),
                    ("h1", "nanoTesla", COIL_GAIN * 1e-3),
                ):
                    ch = m.get_channel(
                        "MT001", "sr150_0001", comp, survey="TEST"
                    ).to_channel_ts()
                    calibrated = ch.remove_instrument_response()
                    assert calibrated.channel_metadata.units == units
                    ratio = calibrated.ts.std() / ch.ts.std()
                    assert ratio == pytest.approx(1 / gain, rel=1e-3)
        finally:
            close_open_files()


def chain_gains(h5_path):
    """The gain at 1 Hz of the archived e1 and h1 chains."""
    with MTH5() as m:
        m.open_mth5(h5_path, "r")
        return [
            float(
                np.abs(
                    m.get_channel(
                        "MT001", "sr150_0001", comp, survey="TEST"
                    ).channel_response.complex_response(np.array([1.0]))[0]
                )
            )
            for comp in ("e1", "h1")
        ]


class TestCalibrationByDate:
    def test_the_one_before_the_recording(self, survey, tmp_path):
        """With calibrations before and after, the one before is used"""
        data, cal = survey
        write_rxcal(cal / "10128_60AD9080.rxcal.json", AFTER, gain=2.0)
        write_scal(cal / f"{COIL}_60AD9080.scal.json", AFTER, gain=2 * COIL_GAIN)
        try:
            e1, h1 = chain_gains(build(data, cal, tmp_path))
        finally:
            close_open_files()
        assert e1 == pytest.approx(DIPOLE / 1000 * 1e-3, rel=1e-6)
        assert h1 == pytest.approx(COIL_GAIN * 1e-3, rel=1e-6)

    def test_all_dated_after_the_recording(self, tmp_path):
        """With none before, the first after is used, with a warning"""
        from loguru import logger

        station = write_station(tmp_path / "data" / "10128_2021-04-27-032436")
        cal = tmp_path / "cal"
        cal.mkdir()
        write_rxcal(cal / "10128_60AD9080.rxcal.json", AFTER)
        write_rxcal(cal / "10128_60DBB380.rxcal.json", LATER, gain=2.0)
        write_scal(cal / f"{COIL}_60AD9080.scal.json", AFTER)
        write_scal(cal / f"{COIL}_60DBB380.scal.json", LATER, gain=2 * COIL_GAIN)
        messages = []
        handler = logger.add(lambda m: messages.append(str(m)), level="WARNING")
        try:
            e1, h1 = chain_gains(build(station.parent, cal, tmp_path))
        finally:
            logger.remove(handler)
            close_open_files()
        assert e1 == pytest.approx(DIPOLE / 1000 * 1e-3, rel=1e-6)
        assert h1 == pytest.approx(COIL_GAIN * 1e-3, rel=1e-6)
        assert any("10128_60AD9080.rxcal.json" in m for m in messages)
        assert any(f"{COIL}_60AD9080.scal.json" in m for m in messages)


class TestBinaryCalibrations:
    def test_binary_receiver_files_only(self, tmp_path):
        """A folder of binary rxcal files only gives them as the calibrations"""
        cal = tmp_path / "binary"
        cal.mkdir()
        fn = write_binary_rxcal(cal / "10128_603C2E00.rxcal", BEFORE)
        client = PhoenixClient(tmp_path, receiver_calibration_dict=cal)
        assert client.receiver_calibration_dict == {"10128": fn}

    def test_json_beside_binary(self, survey, tmp_path):
        """Binary files beside their JSON exports are left to the exports"""
        data, cal = survey
        (cal / "10128_603C2E00.rxcal").write_bytes(bytes(range(128, 256)))
        (cal / f"{COIL}_603C2E00.scal").write_bytes(bytes(range(128, 256)))
        client = PhoenixClient(
            data, receiver_calibration_dict=cal, sensor_calibration_dict=cal
        )
        assert list(client.receiver_calibration_dict) == ["10128"]
        assert list(client.sensor_calibration_dict) == [str(COIL)]
        assert len(client._sensor_calibration_files[str(COIL)]) == 1


class TestBinaryCoilCalibrations:
    def test_binary_coil_heads_the_chain(self, tmp_path):
        """A binary scal gives the coil stage, and h1 calibrates to nT"""
        station = write_station(tmp_path / "data" / "10128_2021-04-27-032436")
        cal = tmp_path / "cal"
        cal.mkdir()
        write_rxcal(cal / "10128_603C2E00.rxcal.json", BEFORE)
        write_binary_scal(cal / f"{COIL}_603C2E00.scal", BEFORE)
        h5_path = build(station.parent, cal, tmp_path)
        try:
            with MTH5() as m:
                m.open_mth5(h5_path, "r")
                h1 = m.get_channel("MT001", "sr150_0001", "h1", survey="TEST")
                assert h1.channel_response.names[0] == f"coil_{COIL}_response"
                assert h1.channel_response.units_in == "nanoTesla"
                ch = h1.to_channel_ts()
                calibrated = ch.remove_instrument_response()
                ratio = calibrated.ts.std() / ch.ts.std()
                assert ratio == pytest.approx(1 / (COIL_GAIN * 1e-3), rel=1e-3)
        finally:
            close_open_files()

    def test_binary_and_json_chosen_by_date(self, survey, tmp_path):
        """A binary scal dated before the recording is taken over a later JSON"""
        data, cal = survey
        (cal / f"{COIL}_603C2E00.scal.json").unlink()
        write_binary_scal(cal / f"{COIL}_603C2E00.scal", BEFORE)
        write_scal(cal / f"{COIL}_60AD9080.scal.json", AFTER, gain=2 * COIL_GAIN)
        try:
            _, h1 = chain_gains(build(data, cal, tmp_path))
        finally:
            close_open_files()
        assert h1 == pytest.approx(COIL_GAIN * 1e-3, rel=1e-6)

    def test_receiver_with_binary_only(self, survey, tmp_path):
        """A receiver with a binary rxcal only is given that file"""
        data, cal = survey
        fn = write_binary_rxcal(cal / "10002_603C2E00.rxcal", BEFORE)
        client = PhoenixClient(data, receiver_calibration_dict=cal)
        assert client.receiver_calibration_dict["10002"] == fn
        assert (
            client.receiver_calibration_dict["10128"]
            == cal / "10128_603C2E00.rxcal.json"
        )


class TestCoilGenerations:
    @pytest.mark.parametrize(
        "generation, n_records", [(0x05, 68), (0x07, 75)], ids=["05", "07"]
    )
    def test_coil_of_another_generation(self, tmp_path, generation, n_records):
        """A binary scal of another firmware generation calibrates h1 to nT"""
        station = write_station(tmp_path / "data" / "10128_2021-04-27-032436")
        cal = tmp_path / "cal"
        cal.mkdir()
        write_rxcal(cal / "10128_603C2E00.rxcal.json", BEFORE)
        write_binary_scal(
            cal / f"{COIL}_603C2E00.scal",
            BEFORE,
            generation=generation,
            n_records=n_records,
            model="MTC-150",
        )
        h5_path = build(station.parent, cal, tmp_path)
        try:
            with MTH5() as m:
                m.open_mth5(h5_path, "r")
                h1 = m.get_channel("MT001", "sr150_0001", "h1", survey="TEST")
                assert h1.channel_response.names[0] == f"coil_{COIL}_response"
                ch = h1.to_channel_ts()
                calibrated = ch.remove_instrument_response()
                ratio = calibrated.ts.std() / ch.ts.std()
                assert ratio == pytest.approx(1 / (COIL_GAIN * 1e-3), rel=1e-3)
        finally:
            close_open_files()


class TestBinaryReceiverFile:
    @pytest.mark.parametrize("generation", [0x05, 0x07], ids=["05", "07"])
    def test_binary_receiver_file_read(self, tmp_path, generation):
        """A binary rxcal given alone, with no export, is the calibration"""
        fn = write_binary_rxcal(tmp_path / "10128_603C2E00.rxcal", BEFORE, generation)
        client = PhoenixClient(tmp_path, receiver_calibration_dict=fn)
        assert client.receiver_calibration_dict == {"10128": fn}

    def test_binary_receiver_file_left_to_its_export(self, tmp_path):
        """A binary rxcal given alone, with its export beside it, gives the export"""
        fn = write_binary_rxcal(tmp_path / "10128_603C2E00.rxcal", BEFORE)
        export = write_rxcal(tmp_path / "10128_603C2E00.rxcal.json", BEFORE)
        client = PhoenixClient(tmp_path, receiver_calibration_dict=fn)
        assert client.receiver_calibration_dict == {"10128": export}


class TestBinaryReceiverCalibrations:
    def test_binary_receiver_calibrates(self, tmp_path):
        """A binary rxcal gives the archived lowpass, and e1 calibrates to mV/km"""
        station = write_station(tmp_path / "data" / "10128_2021-04-27-032436")
        cal = tmp_path / "cal"
        cal.mkdir()
        rxcal = write_binary_rxcal(cal / "10128_603C2E00.rxcal", BEFORE)
        write_scal(cal / f"{COIL}_603C2E00.scal.json", BEFORE)
        expected = PhoenixCalibration(rxcal).e1[10000]
        h5_path = build(station.parent, cal, tmp_path)
        try:
            with MTH5() as m:
                m.open_mth5(h5_path, "r")
                e1 = m.get_channel("MT001", "sr150_0001", "e1", survey="TEST")
                lowpass = [
                    f
                    for f in e1.channel_response.filters_list
                    if f.name == expected.name
                ]
                assert len(lowpass) == 1
                assert np.allclose(lowpass[0].frequencies, expected.frequencies)
                assert np.allclose(lowpass[0].amplitudes, expected.amplitudes)
                assert np.allclose(lowpass[0].phases, expected.phases)
                ch = e1.to_channel_ts()
                calibrated = ch.remove_instrument_response()
                assert calibrated.channel_metadata.units == "milliVolt per kilometer"
                ratio = calibrated.ts.std() / ch.ts.std()
                assert ratio == pytest.approx(1 / (DIPOLE / 1000 * 1e-3), rel=1e-3)
        finally:
            close_open_files()

    def test_binary_receiver_chosen_by_date(self, survey, tmp_path):
        """A binary rxcal dated before the recording is taken over a later JSON"""
        data, cal = survey
        (cal / "10128_603C2E00.rxcal.json").unlink()
        write_binary_rxcal(cal / "10128_603C2E00.rxcal", BEFORE)
        write_rxcal(cal / "10128_60AD9080.rxcal.json", AFTER, gain=2.0)
        try:
            e1, _ = chain_gains(build(data, cal, tmp_path))
        finally:
            close_open_files()
        assert e1 == pytest.approx(DIPOLE / 1000 * 1e-3, rel=1e-4)


def build_logged(station, cal, tmp_path):
    """Build with the calibration folder; the warnings logged."""
    from loguru import logger

    messages = []
    handler = logger.add(lambda m: messages.append(str(m)), level="WARNING")
    try:
        h5_path = build(station.parent, cal, tmp_path)
    finally:
        logger.remove(handler)
    return h5_path, messages


class TestCoilModel:
    def test_model_mismatch_logged(self, tmp_path):
        """A binary scal of another coil model than recmeta warns and is used"""
        station = write_station(
            tmp_path / "data" / "10128_2021-04-27-032436", coil_model="MTC-150"
        )
        cal = tmp_path / "cal"
        cal.mkdir()
        write_rxcal(cal / "10128_603C2E00.rxcal.json", BEFORE)
        write_binary_scal(
            cal / f"{COIL}_603C2E00.scal", BEFORE, generation=0x07, model="MTC-155"
        )
        h5_path, messages = build_logged(station, cal, tmp_path)
        try:
            with MTH5() as m:
                m.open_mth5(h5_path, "r")
                h1 = m.get_channel("MT001", "sr150_0001", "h1", survey="TEST")
                assert h1.channel_response.names[0] == f"coil_{COIL}_response"
        finally:
            close_open_files()
        mismatch = [m for m in messages if "MTC-155" in m]
        assert len(mismatch) == 1
        assert "MTC-150" in mismatch[0]
        assert f"{COIL}_603C2E00.scal" in mismatch[0]

    def test_model_match_quiet(self, tmp_path):
        """A binary scal of the coil model in recmeta logs no model warning"""
        station = write_station(
            tmp_path / "data" / "10128_2021-04-27-032436", coil_model="MTC-155"
        )
        cal = tmp_path / "cal"
        cal.mkdir()
        write_rxcal(cal / "10128_603C2E00.rxcal.json", BEFORE)
        write_binary_scal(
            cal / f"{COIL}_603C2E00.scal", BEFORE, generation=0x07, model="MTC-155"
        )
        try:
            _, messages = build_logged(station, cal, tmp_path)
        finally:
            close_open_files()
        assert not any("MTC-155" in m for m in messages)


# a second station on the same receiver and coil, recorded after AFTER
LATER_RECORDING_ID = 1623295476


def two_stations(tmp_path):
    """Two stations of one survey, either side of AFTER; the data folder."""
    write_station(tmp_path / "data" / "10128_2021-04-27-032436")
    write_station(
        tmp_path / "data" / "10128_2021-06-10-032436",
        recording_id=LATER_RECORDING_ID,
        station="MT002",
    )
    return tmp_path / "data"


def archived_stage(h5_path, station, component, part):
    """The archived stage of a channel whose name holds `part`.

    Also checks that the channel metadata names the stages of the response.
    """
    with MTH5() as m:
        m.open_mth5(h5_path, "r")
        ch = m.get_channel(station, "sr150_0001", component, survey="TEST")
        response = ch.channel_response
        assert [f.name for f in ch.metadata.filters] == response.names
        stages = [f for f in response.filters_list if part in f.name]
        assert len(stages) == 1
        return stages[0]


def dated(stamp):
    """What a calibration made at `stamp` adds to a stage name, in UTC."""
    return time.strftime("_%Y%m%d_%H%M%S", time.gmtime(stamp))


class TestStageNamesByDate:
    def test_coil_of_two_stations(self, tmp_path):
        """Two stations on one coil each read back the coil calibration chosen"""
        data = two_stations(tmp_path)
        cal = tmp_path / "cal"
        cal.mkdir()
        write_rxcal(cal / "10128_603C2E00.rxcal.json", BEFORE)
        write_scal(cal / f"{COIL}_603C2E00.scal.json", BEFORE)
        write_scal(cal / f"{COIL}_60AD9080.scal.json", AFTER, gain=2 * COIL_GAIN)
        h5_path = build(data, cal, tmp_path)
        try:
            coils = {
                station: archived_stage(h5_path, station, "h1", "coil_")
                for station in ("MT001", "MT002")
            }
            for station, stamp, gain in (
                ("MT001", BEFORE, COIL_GAIN),
                ("MT002", AFTER, 2 * COIL_GAIN),
            ):
                assert np.allclose(coils[station].amplitudes, gain)
                assert coils[station].calibration_date == MTime(time_stamp=stamp)
            for station, stamp in (("MT001", BEFORE), ("MT002", AFTER)):
                assert coils[station].name == f"coil_{COIL}_response{dated(stamp)}"
        finally:
            close_open_files()

    def test_receiver_of_two_stations(self, tmp_path):
        """Two stations on one receiver each read back the lowpass chosen"""
        data = two_stations(tmp_path)
        cal = tmp_path / "cal"
        cal.mkdir()
        write_rxcal(cal / "10128_603C2E00.rxcal.json", BEFORE)
        write_rxcal(cal / "10128_60AD9080.rxcal.json", AFTER, gain=2.0)
        write_scal(cal / f"{COIL}_603C2E00.scal.json", BEFORE)
        h5_path = build(data, cal, tmp_path)
        try:
            lowpasses = {
                (station, component): archived_stage(
                    h5_path, station, component, "_lowpass"
                )
                for station in ("MT001", "MT002")
                for component in ("e1", "h1")
            }
            for station, stamp, gain in (("MT001", BEFORE, 1.0), ("MT002", AFTER, 2.0)):
                for component in ("e1", "h1"):
                    lowpass = lowpasses[(station, component)]
                    assert np.allclose(lowpass.amplitudes, gain)
                    assert lowpass.calibration_date == MTime(time_stamp=stamp)
            for station, stamp in (("MT001", BEFORE), ("MT002", AFTER)):
                for component in ("e1", "h1"):
                    name = lowpasses[(station, component)].name
                    assert name.endswith(f"_lowpass{dated(stamp)}")
        finally:
            close_open_files()

    def test_two_of_one_day_name_two_filters(self, tmp_path):
        """Two calibrations of a serial on one day name two filters"""
        data = two_stations(tmp_path)
        cal = tmp_path / "cal"
        cal.mkdir()
        # both on the day of MT001, one before its start and one after
        first = RECORDING_ID - 7200
        second = RECORDING_ID + 7200
        write_rxcal(cal / f"10128_{first:08X}.rxcal.json", first)
        write_rxcal(cal / f"10128_{second:08X}.rxcal.json", second, gain=2.0)
        write_scal(cal / f"{COIL}_{first:08X}.scal.json", first)
        write_scal(cal / f"{COIL}_{second:08X}.scal.json", second, gain=2 * COIL_GAIN)
        h5_path = build(data, cal, tmp_path)
        try:
            stages = {
                (station, component, part): archived_stage(
                    h5_path, station, component, part
                )
                for station in ("MT001", "MT002")
                for component, part in (
                    ("h1", "coil_"),
                    ("e1", "_lowpass"),
                    ("h1", "_lowpass"),
                )
            }
        finally:
            close_open_files()
        for station, stamp, gain in (("MT001", first, 1.0), ("MT002", second, 2.0)):
            coil = stages[(station, "h1", "coil_")]
            assert np.allclose(coil.amplitudes, gain * COIL_GAIN)
            assert coil.calibration_date == MTime(time_stamp=stamp)
            for component in ("e1", "h1"):
                lowpass = stages[(station, component, "_lowpass")]
                assert np.allclose(lowpass.amplitudes, gain)
                assert lowpass.calibration_date == MTime(time_stamp=stamp)
        for station, stamp in (("MT001", first), ("MT002", second)):
            coil = stages[(station, "h1", "coil_")]
            assert coil.name == f"coil_{COIL}_response{dated(stamp)}"
            for component in ("e1", "h1"):
                name = stages[(station, component, "_lowpass")].name
                assert name.endswith(f"_lowpass{dated(stamp)}")

    def test_no_usable_date_keeps_the_name(self, tmp_path):
        """A calibration stamped zero keeps its name and warns once in a build"""
        data = two_stations(tmp_path)
        cal = tmp_path / "cal"
        cal.mkdir()
        write_rxcal(cal / "10128_603C2E00.rxcal.json", BEFORE)
        # the coil calibration before both stations is stamped zero
        write_scal(cal / f"{COIL}_00000000.scal.json", 0)
        write_scal(cal / f"{COIL}_60DBB400.scal.json", LATER, gain=2 * COIL_GAIN)
        h5_path, messages = build_logged(
            data / "10128_2021-04-27-032436", cal, tmp_path
        )
        try:
            for station in ("MT001", "MT002"):
                coil = archived_stage(h5_path, station, "h1", "coil_")
                assert coil.name == f"coil_{COIL}_response"
                assert np.allclose(coil.amplitudes, COIL_GAIN)
        finally:
            close_open_files()
        undated = [m for m in messages if "no usable calibration date" in m]
        assert len(undated) == 1
        assert f"coil_{COIL}_response" in undated[0]

    def test_one_per_serial_keeps_the_names(self, survey, tmp_path):
        """With one calibration of each serial the stage names carry no date"""
        h5_path = build(*survey, tmp_path)
        try:
            coil = archived_stage(h5_path, "MT001", "h1", "coil_")
            assert coil.name == f"coil_{COIL}_response"
            for component in ("e1", "h1"):
                archived_stage(h5_path, "MT001", component, "hz_lowpass")
        finally:
            close_open_files()


def append_second_station(tmp_path, gain):
    """MT001 built with one coil table, then MT002 added with another.

    Each station has its own calibration folder, with one calibration of
    the coil, of `gain` for MT002; both are written to one archive. Returns
    the path of the archive and the warnings of the second build.
    """
    first = write_station(tmp_path / "data1" / "10128_2021-04-27-032436")
    cal1 = tmp_path / "cal1"
    cal1.mkdir()
    write_rxcal(cal1 / "10128_603C2E00.rxcal.json", BEFORE)
    write_scal(cal1 / f"{COIL}_603C2E00.scal.json", BEFORE)
    build(first.parent, cal1, tmp_path)
    close_open_files()
    second = write_station(
        tmp_path / "data2" / "10128_2021-06-10-032436",
        recording_id=LATER_RECORDING_ID,
        station="MT002",
    )
    cal2 = tmp_path / "cal2"
    cal2.mkdir()
    write_rxcal(cal2 / "10128_603C2E00.rxcal.json", BEFORE)
    write_scal(cal2 / f"{COIL}_60AD9080.scal.json", AFTER, gain=gain)
    return build_logged(second, cal2, tmp_path)


class TestStoredFilterNames:
    def test_other_table_of_a_stored_name(self, tmp_path):
        """A stage of a stored name and another table warns; the stored one stays"""
        h5_path, messages = append_second_station(tmp_path, 2 * COIL_GAIN)
        try:
            coil = archived_stage(h5_path, "MT002", "h1", "coil_")
        finally:
            close_open_files()
        assert coil.name == f"coil_{COIL}_response"
        assert np.allclose(coil.amplitudes, COIL_GAIN)
        warned = [m for m in messages if f"coil_{COIL}_response" in m]
        assert len(warned) == 1
        assert "MT002" in warned[0]
        assert "h1" in warned[0]

    def test_equal_stage_quiet(self, tmp_path):
        """A stage equal to the stored one of its name gives no warning"""
        h5_path, messages = append_second_station(tmp_path, COIL_GAIN)
        close_open_files()
        assert not any("differs" in m for m in messages)

    def test_two_stations_of_one_build_quiet(self, survey, tmp_path):
        """Two stations of one build on the same calibrations give no warning"""
        data, cal = survey
        write_station(
            data / "10128_2021-06-10-032436",
            recording_id=LATER_RECORDING_ID,
            station="MT002",
        )
        try:
            _, messages = build_logged(data / "10128_2021-04-27-032436", cal, tmp_path)
        finally:
            close_open_files()
        assert not any("differs" in m for m in messages)
        assert not any("Could not find" in m for m in messages)


class TestNoCalibrations:
    def test_none_for_the_coils(self, tmp_path):
        """No sensor calibrations given leaves an empty dictionary"""
        client = PhoenixClient(tmp_path, sensor_calibration_dict=None)
        assert client.sensor_calibration_dict == {}

    def test_from_phoenix_without_any(self, tmp_path):
        """MakeMTH5.from_phoenix builds an archive with no calibration"""
        from mth5.clients import MakeMTH5

        station = write_station(tmp_path / "data" / "10128_2021-04-27-032436")
        h5_path = MakeMTH5.from_phoenix(
            station.parent,
            mth5_filename="phoenix.h5",
            save_path=tmp_path,
            sample_rates=[150],
        )
        try:
            with MTH5() as m:
                m.open_mth5(h5_path, "r")
                assert sorted(m.channel_summary.to_dataframe().component) == [
                    "e1",
                    "h1",
                ]
        finally:
            close_open_files()
