"""
Phase 5 — Step 9
Single-trial multimodal feature extraction sanity check.

Deterministic test trial:
Experiment 2 / sub-01 / ses-01 / stim01

Computes:
- 12 frozen EEG regional log-band-power features
- mean HR
- RMSSD
- SDNN

Purpose:
Numerical/implementation sanity checking ONLY.

Does NOT:
- compare experimental conditions
- inspect class separation
- train a model
- compare modalities
- compute balanced accuracy or macro-F1
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.signal import welch


EXPERIMENT = "2"
PARTICIPANT = "sub-01"
SESSION = "ses-01"
STIMULUS = "stim01"

REGION_NAMES = [
    "frontal",
    "central",
    "parietal",
    "occipital",
]

BANDS = {
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
}


def load_json(path: Path) -> dict:
    if not path.exists():
        raise RuntimeError(
            f"Required JSON missing: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def find_region_mapping(obj) -> dict:
    """
    Find the frozen region mapping inside the mapping JSON.

    The function accepts the existing metadata wrapper but requires
    exactly the four frozen region keys.
    """

    if isinstance(obj, dict):

        if all(
            region in obj
            and isinstance(obj[region], list)
            for region in REGION_NAMES
        ):
            return {
                region: obj[region]
                for region in REGION_NAMES
            }

        for value in obj.values():
            try:
                result = find_region_mapping(
                    value
                )

                if result:
                    return result

            except LookupError:
                pass

    raise LookupError(
        "Could not locate frontal/central/"
        "parietal/occipital mapping."
    )


def read_hr(path: Path) -> np.ndarray:

    if not path.exists():
        raise RuntimeError(
            f"HR file missing: {path}"
        )

    df = pd.read_csv(
        path,
        sep="\t",
        compression="infer",
        header=None,
    )

    if df.shape[1] != 1:
        raise RuntimeError(
            f"Expected one HR column, "
            f"found {df.shape[1]}"
        )

    values = pd.to_numeric(
        df.iloc[:, 0],
        errors="coerce",
    ).to_numpy(
        dtype=float
    )

    if (
        len(values) == 0
        or not np.isfinite(values).all()
    ):
        raise RuntimeError(
            "HR samples are empty or non-finite."
        )

    return values


def read_rpeaks(
    path: Path,
) -> np.ndarray:

    if not path.exists():
        raise RuntimeError(
            f"R-peak file missing: {path}"
        )

    df = pd.read_csv(
        path,
        sep="\t",
        compression="infer",
    )

    preferred = []

    for column in df.columns:
        name = str(
            column
        ).strip().lower()

        if (
            "timestamp" in name
            or name == "time"
            or name == "onset"
        ):
            preferred.append(
                column
            )

    candidates = (
        preferred
        if preferred
        else list(df.columns)
    )

    usable = []

    for column in candidates:

        numeric = pd.to_numeric(
            df[column],
            errors="coerce",
        ).dropna()

        if len(numeric) > 0:
            usable.append(
                (
                    len(numeric),
                    numeric.to_numpy(
                        dtype=float
                    ),
                )
            )

    if not usable:
        raise RuntimeError(
            "No numeric R-peak timestamp "
            "column found."
        )

    usable.sort(
        key=lambda item: item[0],
        reverse=True,
    )

    rpeaks = usable[0][1]

    if not np.isfinite(
        rpeaks
    ).all():
        raise RuntimeError(
            "R-peak timestamps are non-finite."
        )

    if (
        len(rpeaks) < 2
        or not np.all(
            np.diff(rpeaks) > 0
        )
    ):
        raise RuntimeError(
            "R-peaks are insufficient or "
            "not strictly increasing."
        )

    return rpeaks


def interval_indices(
    start_s: float,
    end_s: float,
    sfreq: float,
) -> tuple[int, int]:
    """
    Convert continuous [start, end) interval to samples.

    ceil() implements:
        sample_time >= start
        sample_time < end
    """

    epsilon = 1e-12

    start_index = int(
        math.ceil(
            start_s * sfreq
            - epsilon
        )
    )

    end_index = int(
        math.ceil(
            end_s * sfreq
            - epsilon
        )
    )

    return (
        start_index,
        end_index,
    )


def main() -> None:

    project_root = (
        Path(__file__)
        .resolve()
        .parents[1]
    )

    feature_config = load_json(
        project_root
        / "config"
        / "feature_config.json"
    )

    eeg_config = load_json(
        project_root
        / "config"
        / "eeg_feature_extraction.json"
    )

    mapping_json = load_json(
        project_root
        / "config"
        / "eeg_channel_region_mapping.json"
    )

    rr_rule = load_json(
        project_root
        / "config"
        / "rr_qc_rule.json"
    )

    region_mapping = (
        find_region_mapping(
            mapping_json
        )
    )

    # ======================================================
    # FILE PATHS
    # ======================================================

    dataset_root = Path(
        feature_config[
            "dataset_root"
        ]
    )

    experiment_root = (
        dataset_root
        / feature_config[
            "experiments"
        ][
            EXPERIMENT
        ][
            "folder"
        ]
    )

    base = (
        f"{PARTICIPANT}_"
        f"{SESSION}_"
        f"task-{STIMULUS}"
    )

    eeg_path = (
        experiment_root
        / PARTICIPANT
        / SESSION
        / "eeg"
        / f"{base}_eeg.bdf"
    )

    hr_path = (
        experiment_root
        / "derivatives"
        / PARTICIPANT
        / SESSION
        / "beh"
        / f"{base}_desc-heartrate.tsv.gz"
    )

    rpeak_path = (
        experiment_root
        / "derivatives"
        / PARTICIPANT
        / SESSION
        / "beh"
        / f"{base}_desc-rpeak_timestamps.tsv.gz"
    )

    for path in [
        eeg_path,
        hr_path,
        rpeak_path,
    ]:
        if not path.exists():
            raise RuntimeError(
                f"Required file missing: {path}"
            )

    # ======================================================
    # LOAD CONTINUOUS SOURCES
    # ======================================================

    raw = mne.io.read_raw_bdf(
        eeg_path,
        preload=False,
        verbose="ERROR",
    )

    eeg_sfreq = float(
        raw.info["sfreq"]
    )

    hr_sfreq = float(
        feature_config[
            "sampling_rates_hz"
        ][
            "heartrate_released"
        ]
    )

    expected_eeg_sfreq = float(
        feature_config[
            "sampling_rates_hz"
        ][
            "eeg_released"
        ]
    )

    if eeg_sfreq != expected_eeg_sfreq:
        raise RuntimeError(
            "Unexpected EEG sampling rate: "
            f"{eeg_sfreq}"
        )

    if len(raw.ch_names) != 64:
        raise RuntimeError(
            "Expected 64 EEG channels, "
            f"found {len(raw.ch_names)}"
        )

    hr = read_hr(
        hr_path
    )

    rpeaks = read_rpeaks(
        rpeak_path
    )

    eeg_duration_s = (
        raw.n_times
        / eeg_sfreq
    )

    hr_duration_s = (
        len(hr)
        / hr_sfreq
    )

    rpeak_last_s = float(
        rpeaks[-1]
    )

    # Frozen common interval rule.
    common_start_s = 0.0

    common_end_s = min(
        eeg_duration_s,
        hr_duration_s,
        rpeak_last_s,
    )

    common_duration_s = (
        common_end_s
        - common_start_s
    )

    window_length_s = float(
        feature_config[
            "window"
        ][
            "length_s"
        ]
    )

    if (
        common_duration_s
        < window_length_s
    ):
        raise RuntimeError(
            "Common duration below frozen "
            "120-second requirement."
        )

    window_start_s = (
        common_start_s
        + (
            common_duration_s
            - window_length_s
        )
        / 2.0
    )

    window_end_s = (
        window_start_s
        + window_length_s
    )

    # ======================================================
    # EEG WINDOW
    # ======================================================

    (
        eeg_start_index,
        eeg_end_index,
    ) = interval_indices(
        window_start_s,
        window_end_s,
        eeg_sfreq,
    )

    eeg_data = raw.get_data(
        start=eeg_start_index,
        stop=eeg_end_index,
    )

    expected_samples = int(
        window_length_s
        * eeg_sfreq
    )

    if eeg_data.shape != (
        64,
        expected_samples,
    ):
        raise RuntimeError(
            "Unexpected EEG window shape: "
            f"{eeg_data.shape}; expected "
            f"(64, {expected_samples})"
        )

    if not np.isfinite(
        eeg_data
    ).all():
        raise RuntimeError(
            "EEG window contains "
            "non-finite samples."
        )

    # Ensure frozen region map matches EEG.
    mapped_channels = []

    for region in REGION_NAMES:
        mapped_channels.extend(
            region_mapping[
                region
            ]
        )

    if len(mapped_channels) != 64:
        raise RuntimeError(
            "Region mapping does not contain "
            "exactly 64 channel assignments."
        )

    if (
        len(set(mapped_channels))
        != 64
    ):
        raise RuntimeError(
            "Region mapping contains "
            "duplicate channel assignments."
        )

    if (
        set(mapped_channels)
        != set(raw.ch_names)
    ):
        missing = sorted(
            set(raw.ch_names)
            - set(mapped_channels)
        )

        extra = sorted(
            set(mapped_channels)
            - set(raw.ch_names)
        )

        raise RuntimeError(
            "Region mapping/channel mismatch. "
            f"Missing={missing}; Extra={extra}"
        )

    # ======================================================
    # WELCH PSD
    # ======================================================

    psd_config = eeg_config[
        "psd"
    ]

    frequencies, psd = welch(
        eeg_data,
        fs=eeg_sfreq,
        window=psd_config[
            "window"
        ],
        nperseg=int(
            psd_config[
                "segment_length_samples"
            ]
        ),
        noverlap=int(
            psd_config[
                "overlap_samples"
            ]
        ),
        nfft=int(
            psd_config[
                "nfft"
            ]
        ),
        detrend=psd_config[
            "detrend"
        ],
        scaling=psd_config[
            "scaling"
        ],
        axis=-1,
        average="mean",
    )

    if not np.isfinite(
        psd
    ).all():
        raise RuntimeError(
            "Welch PSD contains "
            "non-finite values."
        )

    frequency_resolution_hz = float(
        frequencies[1]
        - frequencies[0]
    )

    # ======================================================
    # CHANNEL-LEVEL LOG BAND POWER
    # ======================================================

    channel_band_log = {}

    for band_name, (
        low_hz,
        high_hz,
    ) in BANDS.items():

        if band_name in [
            "theta",
            "alpha",
        ]:
            mask = (
                (frequencies >= low_hz)
                & (
                    frequencies < high_hz
                )
            )

        else:
            # beta includes 30 Hz
            mask = (
                (frequencies >= low_hz)
                & (
                    frequencies <= high_hz
                )
            )

        band_frequencies = (
            frequencies[
                mask
            ]
        )

        if len(
            band_frequencies
        ) < 2:
            raise RuntimeError(
                f"Too few frequency bins "
                f"for {band_name}."
            )

        band_power = np.trapezoid(
            psd[:, mask],
            x=band_frequencies,
            axis=-1,
        )

        if (
            not np.isfinite(
                band_power
            ).all()
            or np.any(
                band_power <= 0
            )
        ):
            raise RuntimeError(
                f"{band_name} band power "
                "is non-finite or non-positive."
            )

        channel_band_log[
            band_name
        ] = np.log10(
            band_power
        )

    # ======================================================
    # REGIONAL EEG FEATURES
    # ======================================================

    channel_index = {
        name: index
        for index, name
        in enumerate(
            raw.ch_names
        )
    }

    eeg_features = {}

    for band_name in [
        "theta",
        "alpha",
        "beta",
    ]:

        for region in REGION_NAMES:

            indices = [
                channel_index[
                    channel
                ]
                for channel
                in region_mapping[
                    region
                ]
            ]

            value = float(
                np.mean(
                    channel_band_log[
                        band_name
                    ][
                        indices
                    ]
                )
            )

            feature_name = (
                f"eeg_{band_name}_"
                f"{region}_"
                f"log10_power"
            )

            eeg_features[
                feature_name
            ] = value

    expected_feature_order = (
        eeg_config[
            "features"
        ][
            "feature_order"
        ]
    )

    if (
        list(
            eeg_features.keys()
        )
        != expected_feature_order
    ):
        raise RuntimeError(
            "Generated EEG feature order "
            "does not match frozen config."
        )

    if not np.isfinite(
        list(
            eeg_features.values()
        )
    ).all():
        raise RuntimeError(
            "One or more EEG features "
            "are non-finite."
        )

    # ======================================================
    # HR WINDOW
    # ======================================================

    (
        hr_start_index,
        hr_end_index,
    ) = interval_indices(
        window_start_s,
        window_end_s,
        hr_sfreq,
    )

    hr_window = hr[
        hr_start_index:
        hr_end_index
    ]

    if len(
        hr_window
    ) != int(
        window_length_s
        * hr_sfreq
    ):
        raise RuntimeError(
            "Unexpected HR window "
            f"sample count: {len(hr_window)}"
        )

    if not np.isfinite(
        hr_window
    ).all():
        raise RuntimeError(
            "HR window contains "
            "non-finite samples."
        )

    mean_hr_bpm = float(
        np.mean(
            hr_window
        )
    )

    # ======================================================
    # R-PEAK / RR FEATURES
    # ======================================================

    peaks_window = rpeaks[
        (
            rpeaks
            >= window_start_s
        )
        & (
            rpeaks
            < window_end_s
        )
    ]

    if len(
        peaks_window
    ) < 2:
        raise RuntimeError(
            "Fewer than two R-peaks "
            "in test window."
        )

    rr_s = np.diff(
        peaks_window
    )

    valid_rule = rr_rule[
        "valid_rr_rule"
    ]

    min_rr_s = float(
        valid_rule[
            "minimum_rr_s"
        ]
    )

    max_rr_s = float(
        valid_rule[
            "maximum_rr_s"
        ]
    )

    min_valid_count = int(
        valid_rule[
            "minimum_valid_rr_count"
        ]
    )

    min_valid_proportion = float(
        valid_rule[
            "minimum_valid_rr_proportion"
        ]
    )

    valid_mask = (
        (rr_s >= min_rr_s)
        & (rr_s <= max_rr_s)
    )

    valid_rr_s = rr_s[
        valid_mask
    ]

    valid_count = int(
        valid_mask.sum()
    )

    total_count = int(
        len(rr_s)
    )

    valid_proportion = (
        valid_count
        / total_count
    )

    if (
        valid_count
        < min_valid_count
    ):
        raise RuntimeError(
            "RR valid count below "
            "frozen threshold."
        )

    if (
        valid_proportion
        < min_valid_proportion
    ):
        raise RuntimeError(
            "RR valid proportion below "
            "frozen threshold."
        )

    if valid_count < 2:
        raise RuntimeError(
            "SDNN cannot be calculated."
        )

    # SDNN from all valid intervals.
    sdnn_s = float(
        np.std(
            valid_rr_s,
            ddof=1,
        )
    )

    # RMSSD only across originally adjacent
    # RR intervals where BOTH are valid.
    adjacent_valid_mask = (
        valid_mask[:-1]
        & valid_mask[1:]
    )

    successive_rr_differences_s = (
        np.diff(
            rr_s
        )[
            adjacent_valid_mask
        ]
    )

    if len(
        successive_rr_differences_s
    ) == 0:
        raise RuntimeError(
            "RMSSD cannot be calculated."
        )

    rmssd_s = float(
        np.sqrt(
            np.mean(
                successive_rr_differences_s
                ** 2
            )
        )
    )

    # Final ECG units:
    # HR = bpm
    # HRV = ms
    rmssd_ms = (
        rmssd_s
        * 1000.0
    )

    sdnn_ms = (
        sdnn_s
        * 1000.0
    )

    ecg_features = {
        "mean_hr": mean_hr_bpm,
        "rmssd": rmssd_ms,
        "sdnn": sdnn_ms,
    }

    if not np.isfinite(
        list(
            ecg_features.values()
        )
    ).all():
        raise RuntimeError(
            "One or more ECG features "
            "are non-finite."
        )

    # ======================================================
    # OUTPUT
    # ======================================================

    output_dir = (
        project_root
        / "outputs"
        / "intermediate"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    row = {
        "participant_id": PARTICIPANT,
        "experiment": int(
            EXPERIMENT
        ),
        "session": SESSION,
        "stimulus": STIMULUS,
        "window_start_s": (
            window_start_s
        ),
        "window_end_s": (
            window_end_s
        ),
        "common_duration_s": (
            common_duration_s
        ),
        "eeg_source_type": (
            "uniform_non_derivative_"
            "released_bdf"
        ),
        "qc_status": "PASS",
        **eeg_features,
        **ecg_features,
    }

    csv_path = (
        output_dir
        / "single_test_trial_features.csv"
    )

    pd.DataFrame(
        [row]
    ).to_csv(
        csv_path,
        index=False,
    )

    audit = {
        "phase": (
            "Phase 5 — Local Data "
            "Pipeline Implementation"
        ),
        "step": (
            "9 — Single-trial feature "
            "sanity check"
        ),
        "selection_rule": (
            "First deterministic frozen "
            "trial: Experiment 2 / sub-01 / "
            "ses-01 / stim01"
        ),
        "status": (
            "PENDING HUMAN REVIEW"
        ),
        "trial": {
            "experiment": 2,
            "participant_id": PARTICIPANT,
            "session": SESSION,
            "stimulus": STIMULUS,
        },
        "window": {
            "common_duration_s": (
                common_duration_s
            ),
            "start_s": (
                window_start_s
            ),
            "end_s": (
                window_end_s
            ),
            "eeg_samples": int(
                eeg_data.shape[1]
            ),
            "hr_samples": int(
                len(hr_window)
            ),
        },
        "eeg": {
            "source": str(
                eeg_path
            ),
            "sfreq_hz": (
                eeg_sfreq
            ),
            "n_channels": (
                len(raw.ch_names)
            ),
            "welch_frequency_resolution_hz": (
                frequency_resolution_hz
            ),
            "features": (
                eeg_features
            ),
        },
        "ecg": {
            "hr_source": str(
                hr_path
            ),
            "rpeak_source": str(
                rpeak_path
            ),
            "rpeaks_in_window": int(
                len(peaks_window)
            ),
            "total_rr_count": (
                total_count
            ),
            "valid_rr_count": (
                valid_count
            ),
            "invalid_rr_count": int(
                total_count
                - valid_count
            ),
            "valid_rr_proportion": (
                valid_proportion
            ),
            "mean_hr_bpm": (
                mean_hr_bpm
            ),
            "rmssd_ms": (
                rmssd_ms
            ),
            "sdnn_ms": (
                sdnn_ms
            ),
        },
        "important_note": (
            "No experimental-condition "
            "comparison, class-separation "
            "inspection, model fitting, "
            "modality comparison, balanced "
            "accuracy, or macro-F1 was "
            "performed."
        ),
    }

    json_path = (
        output_dir
        / "single_test_trial_sanity.json"
    )

    with json_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            audit,
            file,
            indent=2,
        )

    # ======================================================
    # TERMINAL SUMMARY
    # ======================================================

    print("=" * 78)
    print(
        "PHASE 5 — SINGLE TEST TRIAL "
        "FEATURE SANITY CHECK"
    )
    print("=" * 78)

    print(
        f"Trial: Exp {EXPERIMENT} | "
        f"{PARTICIPANT} | "
        f"{SESSION} | "
        f"{STIMULUS}"
    )

    print()

    print(
        f"Common duration: "
        f"{common_duration_s:.6f} s"
    )

    print(
        f"Window: "
        f"[{window_start_s:.6f}, "
        f"{window_end_s:.6f})"
    )

    print(
        f"EEG samples: "
        f"{eeg_data.shape[1]}"
    )

    print(
        f"HR samples: "
        f"{len(hr_window)}"
    )

    print(
        f"Welch frequency resolution: "
        f"{frequency_resolution_hz:.6f} Hz"
    )

    print()

    print("12 EEG FEATURES")

    for name, value in (
        eeg_features.items()
    ):
        print(
            f"  {name}: "
            f"{value:.10f}"
        )

    print()

    print("3 ECG FEATURES")

    print(
        f"  mean_hr: "
        f"{mean_hr_bpm:.6f} bpm"
    )

    print(
        f"  rmssd: "
        f"{rmssd_ms:.6f} ms"
    )

    print(
        f"  sdnn: "
        f"{sdnn_ms:.6f} ms"
    )

    print()

    print("RR QC")

    print(
        f"  R-peaks: "
        f"{len(peaks_window)}"
    )

    print(
        f"  RR intervals: "
        f"{total_count}"
    )

    print(
        f"  Valid RR: "
        f"{valid_count}"
    )

    print(
        f"  Invalid RR: "
        f"{total_count-valid_count}"
    )

    print(
        f"  Valid proportion: "
        f"{valid_proportion:.6f}"
    )

    print()

    print(
        "SANITY STATUS: PASS"
    )

    print()

    print(
        f"CSV: {csv_path}"
    )

    print(
        f"JSON: {json_path}"
    )

    print()

    print(
        "No condition comparison or model "
        "performance was computed."
    )


if __name__ == "__main__":

    try:
        main()

    except Exception as exc:

        print(
            "\nSINGLE TEST TRIAL "
            "EXTRACTION FAILED\n"
            f"{type(exc).__name__}: "
            f"{exc}",
            file=sys.stderr,
        )

        sys.exit(1)