import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyedflib


def read_record_map(bdf_path: str | Path) -> dict:
    """Read the required same-name record map; missing files raise directly."""
    map_path = Path(bdf_path).with_suffix(".record_map")
    return json.loads(map_path.read_text(encoding="utf-8"))


def record_groups(record_map: dict) -> list[tuple[str, dict]]:
    """Flatten a record map's named stream groups in their stored order."""
    return [(name, spec) for stream in record_map["stream_map"].values()
            for name, spec in stream.items()]


def channel_indices(spec: dict) -> list[int]:
    """Expand an inclusive channel range or return explicit channel indices."""
    if "channel_ranges" in spec:
        first, last = spec["channel_ranges"]
        return list(range(int(first), int(last) + 1))
    return list(spec["channel_indices"])


def channel_label_matches(name: str, label: str) -> bool:
    """Allow the 16-character truncation used by BDF channel labels."""
    return name == label or (len(label) == 16 and name.startswith(label))


def uV_to_uS(voltage, calibration_table=None):
    """Convert microvolts to microsiemens using the GSR calibration table.

    Calibration voltages are in volts and resistances are in kiloohms.
    Values outside the calibration range are clamped to its endpoints.
    """
    if calibration_table is None:
        calibration_table = {
            "voltage_reading": [-2.14, -1.99755, -1.59528, 0.0167, 1.70074, 2.00199],
            "resistance": [1000, 500, 250, 125, 50, 25],
        }
    resistance = np.interp(
        np.asarray(voltage) / 1e6,
        calibration_table["voltage_reading"],
        calibration_table["resistance"],
    )
    return 1000 / resistance


def load_bdf(bdf_path: str | Path):
    """Load a BDF recording, check the units and align the Gaze data thanks to
    the record_map infos.

    Parameters
    ----------
    bdf_path : str or pathlib.Path
        Path to the BDF. A same-name .record_map is required.

    Returns
    -------
    raw : mne.io.Raw
        BDF metadata and annotations; samples are not preloaded.
    data_df : pandas.DataFrame
        Full recording on the master timeline. GSR values are converted from
        microvolts to microsiemens; other signals use BDF header units.
        Lower-rate gaze positions are reconstructed when possible;
        unsupported lower-rate channels raise an error.
    channels : pandas.DataFrame
        Header names, units for data_df, sample rates, and sidecar channel
        metadata. Converted GSR channels have header_unit set to uS.

    The full table can require substantial memory for long recordings. Gaze
    timestamps are estimated, not the original per-sample XDF timestamps.
    Copy the module, including its imports, to reuse it in another project.
    """
    bdf_path = Path(bdf_path)
    if not bdf_path.is_file():
        raise FileNotFoundError(f"BDF file not found: {bdf_path}")
    record_map = read_record_map(bdf_path)

    # MNE provides the annotations; pyEDFlib reads the stored physical units
    # and each channel at its native sampling rate.
    import mne

    raw = mne.io.read_raw_bdf(bdf_path, preload=False, verbose="ERROR")
    with pyedflib.EdfReader(str(bdf_path)) as reader:
        labels = reader.getSignalLabels()
        units = [reader.getPhysicalDimension(i) for i in range(reader.signals_in_file)]
        rates = [reader.getSampleFrequency(i) for i in range(reader.signals_in_file)]
    if labels != raw.ch_names:
        raise ValueError(
            "MNE and BDF header channel labels differ; inspect the channel order."
        )

    channels = pd.DataFrame(
        {"bdf_label": labels, "header_unit": units, "header_rate_hz": rates}
    )
    channels["map_name"] = None
    channels["modality"] = "unknown"
    channels["map_unit"] = None
    channels["mne_type"] = "misc"
    channels["alignment_padding_added"] = 0

    map_path = bdf_path.with_suffix(".record_map")
    groups = record_groups(record_map)

    seen = set()
    for group_name, spec in groups:
        if group_name.lower() in {"bdf annotations", "edf annotations"}:
            continue
        indices = channel_indices(spec)
        correction: dict = spec["correction"]
        details: list[dict[str, str]] = correction["Channels"]
        if len(indices) != len(details):
            raise ValueError(
                f"Channel count mismatch for {group_name}; inspect the record map."
            )
        modality = correction["RecordType"]
        mne_type = {"EEG": "eeg", "ECG": "ecg", "RESPIRATION": "resp"}.get(
            modality.upper(), "misc"
        )
        for idx, detail in zip(indices, details, strict=True):
            if (
                not isinstance(idx, int)
                or idx < 0
                or idx >= len(channels)
                or idx in seen
            ):
                raise ValueError(
                    f"Invalid or duplicate channel index {idx} in record map."
                )
            seen.add(idx)
            name, label = detail["name"], labels[idx]
            if not name or not channel_label_matches(name, label):
                raise ValueError(
                    f"Record map channel {name!r} does not match BDF label {label!r} at index {idx}."
                )
            channels.loc[idx, ["map_name", "modality", "map_unit", "mne_type"]] = [
                name,
                modality,
                detail["units"],
                mne_type,
            ]
    print(f"Channel metadata: {map_path.name}")

    # This changes MNE channel metadata, not the physical values in data_df.
    raw.set_channel_types(
        dict(zip(labels, channels.mne_type, strict=True)), verbose="ERROR"
    )
    eeg = channels[channels.mne_type == "eeg"]
    if eeg.empty:
        raise ValueError(
            "No EEG channels identified; inspect the record map."
        )
    if not eeg.header_unit.isin({"V", "mV", "uV", "µV", "μV", "nV"}).all():
        raise ValueError(
            "An EEG channel has an unrecognized BDF header unit; verify its scaling."
        )

    sfreq = float(raw.info["sfreq"])
    n_master = record_map["TotalSamples"]
    if not isinstance(n_master, int) or not 0 < n_master <= raw.n_times:
        raise ValueError("TotalSamples must be positive and fit within the BDF timeline")

    # The sidecar can describe how lower-rate gaze samples were packed.
    gaze_specs = [
        spec
        for name, spec in groups
        if name.lower() not in {"bdf annotations", "edf annotations"}
        and spec["correction"]["RecordType"].lower() == "oculometry"
    ]
    if len(gaze_specs) > 1:
        raise ValueError("Multiple oculometry groups found; inspect the record map.")
    gaze_indices = []
    if gaze_specs:
        spec = gaze_specs[0]
        correction = spec["correction"]
        gaze_indices = channel_indices(spec)
        gaze_rate = float(correction["EffectiveSamplingFrequency"])
        onset = float(correction.get("OnsetSeconds", 0.0))
        if (
            not gaze_indices
            or not (0 < gaze_rate < sfreq)
            or not np.isfinite(onset)
            or onset < 0
        ):
            raise ValueError(
                "Check gaze channels, effective rate and onset in the record map."
            )
        if any(not (0 < rates[i] < sfreq) for i in gaze_indices):
            raise ValueError(
                "Gaze channels must have a lower stored rate than the master timeline."
            )
        if any(not np.isclose(rates[i], rates[gaze_indices[0]]) for i in gaze_indices):
            raise ValueError(
                "Gaze channels have different stored rates; inspect them separately."
            )
        native_count = round(n_master * gaze_rate / sfreq)
        onset_idx = round(onset * sfreq)
        filler_count = round(onset * gaze_rate)
        if not (0 < native_count < n_master and filler_count < native_count
                and 0 <= onset_idx < n_master):
            raise ValueError(
                "Unexpected gaze sample count or onset; inspect the recording and map."
            )
        gaze_rows = np.round(
            np.linspace(onset_idx, n_master - 1, native_count - filler_count)
        ).astype(int)

    signal_columns = {}
    with pyedflib.EdfReader(str(bdf_path)) as reader:
        sample_counts = reader.getNSamples()
        for idx, label in enumerate(labels):
            if idx in gaze_indices:
                packed = reader.readSignal(
                    idx, 0, min(native_count, int(sample_counts[idx]))
                )
                # native_count is the expected number of samples, not the numnber of really
                # stored samples in the BDF. If the effective sampling rate from the record
                # map is higher than the rounded one stored in the BDF, native_count > len(packed)
                added = native_count - len(packed)
                channels.loc[idx, "alignment_padding_added"] = added
                packed = np.pad(packed, (0, added), constant_values=np.nan)
                values = np.full(n_master, np.nan)
                values[gaze_rows] = packed[filler_count:]
            elif np.isclose(rates[idx], sfreq):
                if int(sample_counts[idx]) < n_master:
                    raise ValueError(f"Master-rate channel {label} is shorter than TotalSamples")
                values = reader.readSignal(idx, 0, n_master)
            else:
                raise ValueError(f"No alignment rule for lower-rate channel {label!r}")
            is_gsr = str(channels.loc[idx, "modality"]).lower() == "gsr"
            if is_gsr:
                values = uV_to_uS(values)
                channels.loc[idx, "header_unit"] = "uS"
            signal_columns[label] = values

    data_df = pd.DataFrame(signal_columns)
    data_df.insert(0, "time_s", np.arange(n_master) / sfreq)
    if gaze_indices:
        print(
            f"Gaze: stored {rates[gaze_indices[0]]:g} Hz, effective {gaze_rate:.3f} Hz, onset {onset:.3f} s; "
            f"{channels.alignment_padding_added.sum()} alignment-padding samples added"
        )
    return raw, data_df, channels
