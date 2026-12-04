from __future__ import annotations

import json
import math
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.signal import welch


REGIONS = [
    "frontal",
    "central",
    "parietal",
    "occipital",
]


def load_json(path: Path) -> dict:
    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def find_region_mapping(obj) -> dict:

    if isinstance(obj, dict):

        if all(
            region in obj
            and isinstance(
                obj[region],
                list,
            )
            for region in REGIONS
        ):
            return {
                region: obj[region]
                for region in REGIONS
            }

        for value in obj.values():

            try:
                return find_region_mapping(
                    value
                )

            except LookupError:
                pass

    raise LookupError(
        "Frozen EEG region mapping "
        "could not be located."
    )


def interval_indices(
    start_s: float,
    end_s: float,
    sfreq: float,
) -> tuple[int, int]:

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

    return start_index, end_index


class FeatureExtractor:

    def __init__(
        self,
        project_root: Path,
    ) -> None:

        self.project_root = (
            Path(project_root)
            .resolve()
        )

        config_dir = (
            self.project_root
            / "config"
        )

        self.feature_config = (
            load_json(
                config_dir
                / "feature_config.json"
            )
        )

        self.eeg_config = (
            load_json(
                config_dir
                / "eeg_feature_extraction.json"
            )
        )

        self.rr_rule = (
            load_json(
                config_dir
                / "rr_qc_rule.json"
            )
        )

        mapping_json = (
            load_json(
                config_dir
                / "eeg_channel_region_mapping.json"
            )
        )

        self.region_mapping = (
            find_region_mapping(
                mapping_json
            )
        )

        self.dataset_root = Path(
            self.feature_config[
                "dataset_root"
            ]
        )

        self.eeg_sfreq_expected = float(
            self.feature_config[
                "sampling_rates_hz"
            ][
                "eeg_released"
            ]
        )

        self.hr_sfreq = float(
            self.feature_config[
                "sampling_rates_hz"
            ][
                "heartrate_released"
            ]
        )

        self.window_length_s = float(
            self.feature_config[
                "window"
            ][
                "length_s"
            ]
        )

        self.feature_order = (
            self.eeg_config[
                "features"
            ][
                "feature_order"
            ]
        )

        self.bands = {
            "theta": tuple(
                self.eeg_config[
                    "bands_hz"
                ][
                    "theta"
                ]
            ),
            "alpha": tuple(
                self.eeg_config[
                    "bands_hz"
                ][
                    "alpha"
                ]
            ),
            "beta": tuple(
                self.eeg_config[
                    "bands_hz"
                ][
                    "beta"
                ]
            ),
        }

    def read_hr(
        self,
        path: Path,
    ) -> np.ndarray:

        if not path.exists():
            raise RuntimeError(
                f"HR_FILE_MISSING: {path}"
            )

        df = pd.read_csv(
            path,
            sep="\t",
            compression="infer",
            header=None,
        )

        if df.shape[1] != 1:
            raise RuntimeError(
                "HR_COLUMN_COUNT_INVALID"
            )

        values = pd.to_numeric(
            df.iloc[:, 0],
            errors="coerce",
        ).to_numpy(
            dtype=float
        )

        if (
            len(values) == 0
            or not np.isfinite(
                values
            ).all()
        ):
            raise RuntimeError(
                "HR_NONFINITE_OR_EMPTY"
            )

        return values

    def read_rpeaks(
        self,
        path: Path,
    ) -> np.ndarray:

        if not path.exists():
            raise RuntimeError(
                f"RPEAK_FILE_MISSING: {path}"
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
            else list(
                df.columns
            )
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
                "NO_NUMERIC_RPEAK_COLUMN"
            )

        usable.sort(
            key=lambda item: item[0],
            reverse=True,
        )

        rpeaks = usable[0][1]

        if (
            len(rpeaks) < 2
            or not np.isfinite(
                rpeaks
            ).all()
            or not np.all(
                np.diff(
                    rpeaks
                ) > 0
            )
        ):
            raise RuntimeError(
                "RPEAK_SEQUENCE_INVALID"
            )

        return rpeaks

    def extract_trial(
        self,
        experiment: str,
        participant: str,
        session: str,
        stimulus: str,
    ) -> tuple[dict, dict]:

        experiment_root = (
            self.dataset_root
            / self.feature_config[
                "experiments"
            ][
                experiment
            ][
                "folder"
            ]
        )

        base = (
            f"{participant}_"
            f"{session}_"
            f"task-{stimulus}"
        )

        eeg_path = (
            experiment_root
            / participant
            / session
            / "eeg"
            / f"{base}_eeg.bdf"
        )

        hr_path = (
            experiment_root
            / "derivatives"
            / participant
            / session
            / "beh"
            / (
                f"{base}_"
                "desc-heartrate.tsv.gz"
            )
        )

        rpeak_path = (
            experiment_root
            / "derivatives"
            / participant
            / session
            / "beh"
            / (
                f"{base}_"
                "desc-rpeak_timestamps.tsv.gz"
            )
        )

        for path in [
            eeg_path,
            hr_path,
            rpeak_path,
        ]:
            if not path.exists():
                raise RuntimeError(
                    f"REQUIRED_FILE_MISSING: "
                    f"{path}"
                )

        raw = mne.io.read_raw_bdf(
            eeg_path,
            preload=False,
            verbose="ERROR",
        )

        eeg_sfreq = float(
            raw.info[
                "sfreq"
            ]
        )

        if (
            eeg_sfreq
            != self.eeg_sfreq_expected
        ):
            raise RuntimeError(
                "EEG_SAMPLING_RATE_INVALID"
            )

        if len(
            raw.ch_names
        ) != 64:
            raise RuntimeError(
                "EEG_CHANNEL_COUNT_INVALID"
            )

        mapped_channels = []

        for region in REGIONS:
            mapped_channels.extend(
                self.region_mapping[
                    region
                ]
            )

        if (
            len(mapped_channels)
            != 64
            or len(
                set(
                    mapped_channels
                )
            )
            != 64
            or set(
                mapped_channels
            )
            != set(
                raw.ch_names
            )
        ):
            raise RuntimeError(
                "EEG_REGION_MAPPING_MISMATCH"
            )

        hr = self.read_hr(
            hr_path
        )

        rpeaks = self.read_rpeaks(
            rpeak_path
        )

        eeg_duration_s = (
            raw.n_times
            / eeg_sfreq
        )

        hr_duration_s = (
            len(hr)
            / self.hr_sfreq
        )

        rpeak_last_s = float(
            rpeaks[-1]
        )

        common_duration_s = min(
            eeg_duration_s,
            hr_duration_s,
            rpeak_last_s,
        )

        if (
            common_duration_s
            < self.window_length_s
        ):
            raise RuntimeError(
                "COMMON_DURATION_BELOW_WINDOW"
            )

        window_start_s = (
            (
                common_duration_s
                - self.window_length_s
            )
            / 2.0
        )

        window_end_s = (
            window_start_s
            + self.window_length_s
        )

        # ==================================================
        # EEG
        # ==================================================

        (
            eeg_start,
            eeg_end,
        ) = interval_indices(
            window_start_s,
            window_end_s,
            eeg_sfreq,
        )

        eeg_data = raw.get_data(
            start=eeg_start,
            stop=eeg_end,
        )

        expected_eeg_samples = int(
            self.window_length_s
            * eeg_sfreq
        )

        if eeg_data.shape != (
            64,
            expected_eeg_samples,
        ):
            raise RuntimeError(
                "EEG_WINDOW_SHAPE_INVALID"
            )

        if not np.isfinite(
            eeg_data
        ).all():
            raise RuntimeError(
                "EEG_WINDOW_NONFINITE"
            )

        psd_config = (
            self.eeg_config[
                "psd"
            ]
        )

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
            average=psd_config[
                "average"
            ],
        )

        if not np.isfinite(
            psd
        ).all():
            raise RuntimeError(
                "PSD_NONFINITE"
            )

        channel_band_log = {}

        for (
            band_name,
            (
                low_hz,
                high_hz,
            ),
        ) in self.bands.items():

            if band_name in [
                "theta",
                "alpha",
            ]:
                mask = (
                    (
                        frequencies
                        >= low_hz
                    )
                    &
                    (
                        frequencies
                        < high_hz
                    )
                )

            else:
                mask = (
                    (
                        frequencies
                        >= low_hz
                    )
                    &
                    (
                        frequencies
                        <= high_hz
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
                    f"{band_name.upper()}_"
                    "FREQUENCY_BINS_INVALID"
                )

            band_power = (
                np.trapezoid(
                    psd[
                        :,
                        mask
                    ],
                    x=band_frequencies,
                    axis=-1,
                )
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
                    f"{band_name.upper()}_"
                    "BAND_POWER_INVALID"
                )

            channel_band_log[
                band_name
            ] = np.log10(
                band_power
            )

        channel_index = {
            name: index
            for (
                index,
                name,
            )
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

            for region in REGIONS:

                indices = [
                    channel_index[
                        channel
                    ]
                    for channel
                    in self.region_mapping[
                        region
                    ]
                ]

                feature_name = (
                    f"eeg_{band_name}_"
                    f"{region}_"
                    "log10_power"
                )

                eeg_features[
                    feature_name
                ] = float(
                    np.mean(
                        channel_band_log[
                            band_name
                        ][
                            indices
                        ]
                    )
                )

        if (
            list(
                eeg_features.keys()
            )
            != self.feature_order
        ):
            raise RuntimeError(
                "EEG_FEATURE_ORDER_MISMATCH"
            )

        if not np.isfinite(
            list(
                eeg_features.values()
            )
        ).all():
            raise RuntimeError(
                "EEG_FEATURE_NONFINITE"
            )

        # ==================================================
        # HR
        # ==================================================

        (
            hr_start,
            hr_end,
        ) = interval_indices(
            window_start_s,
            window_end_s,
            self.hr_sfreq,
        )

        hr_window = hr[
            hr_start:
            hr_end
        ]

        expected_hr_samples = int(
            self.window_length_s
            * self.hr_sfreq
        )

        if (
            len(
                hr_window
            )
            != expected_hr_samples
        ):
            raise RuntimeError(
                "HR_WINDOW_SHAPE_INVALID"
            )

        if not np.isfinite(
            hr_window
        ).all():
            raise RuntimeError(
                "HR_WINDOW_NONFINITE"
            )

        mean_hr = float(
            np.mean(
                hr_window
            )
        )

        # ==================================================
        # RR / HRV
        # ==================================================

        peaks_window = rpeaks[
            (
                rpeaks
                >= window_start_s
            )
            &
            (
                rpeaks
                < window_end_s
            )
        ]

        if len(
            peaks_window
        ) < 2:
            raise RuntimeError(
                "INSUFFICIENT_RPEAKS"
            )

        rr_s = np.diff(
            peaks_window
        )

        rule = self.rr_rule[
            "valid_rr_rule"
        ]

        min_rr = float(
            rule[
                "minimum_rr_s"
            ]
        )

        max_rr = float(
            rule[
                "maximum_rr_s"
            ]
        )

        valid_mask = (
            (rr_s >= min_rr)
            &
            (rr_s <= max_rr)
        )

        valid_rr = rr_s[
            valid_mask
        ]

        total_rr_count = int(
            len(
                rr_s
            )
        )

        valid_rr_count = int(
            valid_mask.sum()
        )

        valid_rr_proportion = (
            valid_rr_count
            / total_rr_count
        )

        if (
            valid_rr_count
            < int(
                rule[
                    "minimum_valid_rr_count"
                ]
            )
        ):
            raise RuntimeError(
                "RR_VALID_COUNT_FAIL"
            )

        if (
            valid_rr_proportion
            < float(
                rule[
                    "minimum_valid_rr_proportion"
                ]
            )
        ):
            raise RuntimeError(
                "RR_VALID_PROPORTION_FAIL"
            )

        if len(
            valid_rr
        ) < 2:
            raise RuntimeError(
                "SDNN_UNDEFINED"
            )

        sdnn_ms = float(
            np.std(
                valid_rr,
                ddof=1,
            )
            * 1000.0
        )

        adjacent_valid = (
            valid_mask[:-1]
            &
            valid_mask[1:]
        )

        rr_differences = (
            np.diff(
                rr_s
            )[
                adjacent_valid
            ]
        )

        if len(
            rr_differences
        ) == 0:
            raise RuntimeError(
                "RMSSD_UNDEFINED"
            )

        rmssd_ms = float(
            np.sqrt(
                np.mean(
                    rr_differences
                    ** 2
                )
            )
            * 1000.0
        )

        ecg_features = {
            "mean_hr": (
                mean_hr
            ),
            "rmssd": (
                rmssd_ms
            ),
            "sdnn": (
                sdnn_ms
            ),
        }

        if not np.isfinite(
            list(
                ecg_features.values()
            )
        ).all():
            raise RuntimeError(
                "ECG_FEATURE_NONFINITE"
            )

        # ==================================================
        # RETURN
        # ==================================================

        feature_values = {
            **eeg_features,
            **ecg_features,
        }

        qc = {
            "eeg_path": str(
                eeg_path
            ),
            "hr_path": str(
                hr_path
            ),
            "rpeak_path": str(
                rpeak_path
            ),
            "eeg_duration_s": (
                eeg_duration_s
            ),
            "hr_duration_s": (
                hr_duration_s
            ),
            "rpeak_last_s": (
                rpeak_last_s
            ),
            "common_duration_s": (
                common_duration_s
            ),
            "window_start_s": (
                window_start_s
            ),
            "window_end_s": (
                window_end_s
            ),
            "eeg_samples": int(
                eeg_data.shape[1]
            ),
            "hr_samples": int(
                len(
                    hr_window
                )
            ),
            "rpeaks_in_window": int(
                len(
                    peaks_window
                )
            ),
            "total_rr_count": (
                total_rr_count
            ),
            "valid_rr_count": (
                valid_rr_count
            ),
            "invalid_rr_count": int(
                total_rr_count
                - valid_rr_count
            ),
            "valid_rr_proportion": (
                valid_rr_proportion
            ),
            "qc_status": "PASS",
        }

        return (
            feature_values,
            qc,
        )