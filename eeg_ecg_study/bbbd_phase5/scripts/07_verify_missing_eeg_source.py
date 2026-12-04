"""
Phase 5 — Step 7
Verify missing derivative EEG source status.

Target:
Experiment 3 / sub-17 / ses-02 / stim02

This script does two things:

1. SHA-256 compares available raw EEG files with their corresponding
   derivative EEG files for sub-17.

2. Reads ONLY the ZIP central-directory metadata from the official
   BBBD Experiment 3 INDI/S3 archive using HTTP byte-range requests
   to determine whether the missing derivative filename exists in
   the official hosted archive.

It does NOT:
- calculate EEG spectral features,
- calculate HRV features,
- compare conditions,
- train models,
- alter any dataset files,
- download the full Experiment 3 ZIP archive.
"""

from __future__ import annotations

import hashlib
import json
import struct
import sys
import urllib.request
from pathlib import Path


TARGET_PARTICIPANT = "sub-17"
TARGET_SESSION = "ses-02"
TARGET_STIMULUS = "stim02"

OFFICIAL_ZIP_URL = (
    "https://fcp-indi.s3.amazonaws.com/"
    "data/Projects/CUNY_MADSEN/BBBD/"
    "bids_data/experiment3.zip"
)


def sha256_file(
    path: Path,
    chunk_size: int = 1024 * 1024,
) -> str:
    """Compute SHA-256 without loading whole file into memory."""

    digest = hashlib.sha256()

    with path.open("rb") as file:
        while True:
            chunk = file.read(chunk_size)

            if not chunk:
                break

            digest.update(chunk)

    return digest.hexdigest()


def http_range(
    url: str,
    start: int,
    end: int,
) -> bytes:
    """
    Request an exact byte range.

    Abort if the server does not honor HTTP Range.
    This prevents accidentally downloading the entire ZIP.
    """

    request = urllib.request.Request(
        url,
        headers={
            "Range": f"bytes={start}-{end}",
            "User-Agent": "BBBD-Phase5-QC/1.0",
        },
    )

    response = urllib.request.urlopen(
        request,
        timeout=60,
    )

    status = getattr(
        response,
        "status",
        None,
    )

    content_range = response.headers.get(
        "Content-Range"
    )

    if status != 206 or not content_range:
        response.close()

        raise RuntimeError(
            "Official server did not honor "
            "the HTTP byte-range request. "
            "Aborting rather than downloading "
            "the full Experiment 3 archive."
        )

    data = response.read()

    response.close()

    return data


def get_remote_zip_size(
    url: str,
) -> int:
    """
    Get remote ZIP size using a one-byte range request.
    """

    request = urllib.request.Request(
        url,
        headers={
            "Range": "bytes=0-0",
            "User-Agent": "BBBD-Phase5-QC/1.0",
        },
    )

    response = urllib.request.urlopen(
        request,
        timeout=60,
    )

    status = getattr(
        response,
        "status",
        None,
    )

    content_range = response.headers.get(
        "Content-Range"
    )

    response.close()

    if status != 206 or not content_range:
        raise RuntimeError(
            "Could not safely determine remote "
            "ZIP size using HTTP Range."
        )

    # Example:
    # bytes 0-0/123456789
    total_text = content_range.split(
        "/"
    )[-1]

    return int(total_text)


def list_remote_zip_filenames(
    url: str,
) -> list[str]:
    """
    Read ZIP End-of-Central-Directory and central directory
    using byte-range requests only.

    No compressed file data are downloaded.
    """

    total_size = get_remote_zip_size(
        url
    )

    # EOCD can be at most:
    # 22 bytes + 65535-byte ZIP comment.
    tail_size = min(
        total_size,
        22 + 65535,
    )

    tail_start = (
        total_size
        - tail_size
    )

    tail = http_range(
        url,
        tail_start,
        total_size - 1,
    )

    eocd_signature = b"PK\x05\x06"

    eocd_index = tail.rfind(
        eocd_signature
    )

    if eocd_index < 0:
        raise RuntimeError(
            "Could not locate ZIP EOCD record."
        )

    if (
        eocd_index + 22
        > len(tail)
    ):
        raise RuntimeError(
            "Incomplete ZIP EOCD record."
        )

    (
        signature,
        disk_number,
        cd_start_disk,
        entries_this_disk,
        total_entries,
        central_directory_size,
        central_directory_offset,
        comment_length,
    ) = struct.unpack_from(
        "<4s4H2LH",
        tail,
        eocd_index,
    )

    if signature != eocd_signature:
        raise RuntimeError(
            "Invalid ZIP EOCD signature."
        )

    if (
        disk_number != 0
        or cd_start_disk != 0
    ):
        raise RuntimeError(
            "Multi-disk ZIP archives are "
            "not supported by this QC script."
        )

    cd_start = int(
        central_directory_offset
    )

    cd_end = (
        cd_start
        + int(
            central_directory_size
        )
        - 1
    )

    central_directory = http_range(
        url,
        cd_start,
        cd_end,
    )

    filenames = []

    position = 0

    central_signature = b"PK\x01\x02"

    while (
        position + 46
        <= len(central_directory)
    ):
        if (
            central_directory[
                position:
                position + 4
            ]
            != central_signature
        ):
            raise RuntimeError(
                "Unexpected structure while "
                "parsing ZIP central directory."
            )

        filename_length = struct.unpack_from(
            "<H",
            central_directory,
            position + 28,
        )[0]

        extra_length = struct.unpack_from(
            "<H",
            central_directory,
            position + 30,
        )[0]

        comment_length = struct.unpack_from(
            "<H",
            central_directory,
            position + 32,
        )[0]

        filename_start = (
            position + 46
        )

        filename_end = (
            filename_start
            + filename_length
        )

        filename_bytes = (
            central_directory[
                filename_start:
                filename_end
            ]
        )

        try:
            filename = (
                filename_bytes.decode(
                    "utf-8"
                )
            )

        except UnicodeDecodeError:
            filename = (
                filename_bytes.decode(
                    "cp437"
                )
            )

        filenames.append(
            filename
        )

        position = (
            filename_end
            + extra_length
            + comment_length
        )

    if len(filenames) != total_entries:
        print(
            "WARNING: central-directory "
            f"entry count says {total_entries}, "
            f"parsed {len(filenames)}."
        )

    return filenames


def main() -> None:
    project_root = (
        Path(__file__)
        .resolve()
        .parents[1]
    )

    experiment_root = Path(
        r"../data/experiment3"
    )

    if not experiment_root.exists():
        raise RuntimeError(
            f"Experiment 3 root missing: "
            f"{experiment_root}"
        )

    output_dir = (
        project_root
        / "outputs"
        / "qc"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    report = {
        "phase": (
            "Phase 5 — Local Data "
            "Pipeline Implementation"
        ),
        "step": (
            "7 — Missing EEG source "
            "verification"
        ),
        "target": {
            "experiment": 3,
            "participant": (
                TARGET_PARTICIPANT
            ),
            "session": (
                TARGET_SESSION
            ),
            "stimulus": (
                TARGET_STIMULUS
            ),
        },
        "official_archive_url": (
            OFFICIAL_ZIP_URL
        ),
        "important_note": (
            "No physiological features, "
            "condition comparisons, or "
            "model performance were computed."
        ),
    }

    # ======================================================
    # PART A — HASH AVAILABLE RAW/DERIVATIVE PAIRS
    # ======================================================

    pair_results = []

    for session in [
        "ses-01",
        "ses-02",
    ]:
        for stimulus_number in range(
            1,
            7,
        ):
            stimulus = (
                f"stim{stimulus_number:02d}"
            )

            base = (
                f"{TARGET_PARTICIPANT}_"
                f"{session}_"
                f"task-{stimulus}"
            )

            raw_path = (
                experiment_root
                / TARGET_PARTICIPANT
                / session
                / "eeg"
                / f"{base}_eeg.bdf"
            )

            derivative_path = (
                experiment_root
                / "derivatives"
                / TARGET_PARTICIPANT
                / session
                / "eeg"
                / f"{base}_desc-eeg.bdf"
            )

            result = {
                "session": session,
                "stimulus": stimulus,
                "raw_exists": (
                    raw_path.exists()
                ),
                "derivative_exists": (
                    derivative_path.exists()
                ),
                "raw_path": str(
                    raw_path
                ),
                "derivative_path": str(
                    derivative_path
                ),
            }

            if raw_path.exists():
                result[
                    "raw_size_bytes"
                ] = raw_path.stat().st_size

                result[
                    "raw_sha256"
                ] = sha256_file(
                    raw_path
                )

            if derivative_path.exists():
                result[
                    "derivative_size_bytes"
                ] = (
                    derivative_path
                    .stat()
                    .st_size
                )

                result[
                    "derivative_sha256"
                ] = sha256_file(
                    derivative_path
                )

            if (
                raw_path.exists()
                and derivative_path.exists()
            ):
                result[
                    "same_file_size"
                ] = (
                    raw_path.stat().st_size
                    == derivative_path.stat().st_size
                )

                result[
                    "byte_identical"
                ] = (
                    result["raw_sha256"]
                    == result[
                        "derivative_sha256"
                    ]
                )

            else:
                result[
                    "same_file_size"
                ] = None

                result[
                    "byte_identical"
                ] = None

            pair_results.append(
                result
            )

    report[
        "raw_derivative_pair_checks"
    ] = pair_results

    comparable_pairs = [
        row
        for row in pair_results
        if (
            row["raw_exists"]
            and row[
                "derivative_exists"
            ]
        )
    ]

    identical_pairs = [
        row
        for row in comparable_pairs
        if row["byte_identical"]
    ]

    different_pairs = [
        row
        for row in comparable_pairs
        if not row["byte_identical"]
    ]

    report[
        "pair_summary"
    ] = {
        "comparable_pairs": len(
            comparable_pairs
        ),
        "byte_identical_pairs": len(
            identical_pairs
        ),
        "byte_different_pairs": len(
            different_pairs
        ),
    }

    # ======================================================
    # PART B — CHECK OFFICIAL REMOTE ZIP DIRECTORY
    # ======================================================

    expected_filename = (
        f"{TARGET_PARTICIPANT}_"
        f"{TARGET_SESSION}_"
        f"task-{TARGET_STIMULUS}_"
        f"desc-eeg.bdf"
    )

    remote_status = {
        "check_completed": False,
        "target_filename": (
            expected_filename
        ),
        "exact_or_suffix_matches": [],
        "error": None,
    }

    try:
        remote_filenames = (
            list_remote_zip_filenames(
                OFFICIAL_ZIP_URL
            )
        )

        matches = [
            filename
            for filename
            in remote_filenames
            if (
                filename.endswith(
                    expected_filename
                )
                or expected_filename
                in filename
            )
        ]

        remote_status[
            "check_completed"
        ] = True

        remote_status[
            "total_zip_entries"
        ] = len(
            remote_filenames
        )

        remote_status[
            "exact_or_suffix_matches"
        ] = matches

        remote_status[
            "target_present_in_official_archive"
        ] = bool(
            matches
        )

    except Exception as exc:
        remote_status[
            "error"
        ] = (
            f"{type(exc).__name__}: "
            f"{exc}"
        )

    report[
        "official_archive_check"
    ] = remote_status

    # ======================================================
    # SAVE
    # ======================================================

    output_path = (
        output_dir
        / "missing_eeg_source_verification.json"
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=2,
        )

    # ======================================================
    # TERMINAL REPORT
    # ======================================================

    print("=" * 78)
    print(
        "PHASE 5 — MISSING EEG "
        "SOURCE VERIFICATION"
    )
    print("=" * 78)

    print()

    print(
        "RAW VS DERIVATIVE HASH CHECK"
    )

    print(
        "Comparable raw/derivative pairs:",
        len(comparable_pairs),
    )

    print(
        "Byte-identical pairs:",
        len(identical_pairs),
    )

    print(
        "Byte-different pairs:",
        len(different_pairs),
    )

    print()

    for row in comparable_pairs:
        print(
            f"{row['session']} "
            f"{row['stimulus']} | "
            f"same size="
            f"{row['same_file_size']} | "
            f"byte identical="
            f"{row['byte_identical']}"
        )

    print()

    print(
        "OFFICIAL ARCHIVE CHECK"
    )

    print(
        "Completed:",
        remote_status[
            "check_completed"
        ],
    )

    if remote_status[
        "check_completed"
    ]:
        print(
            "ZIP entries:",
            remote_status.get(
                "total_zip_entries"
            ),
        )

        print(
            "Target derivative present:",
            remote_status.get(
                "target_present_in_official_archive"
            ),
        )

        print(
            "Matches:",
            remote_status[
                "exact_or_suffix_matches"
            ],
        )

    else:
        print(
            "Remote check error:",
            remote_status[
                "error"
            ],
        )

    print()

    print(
        f"Saved: {output_path}"
    )

    print()

    print(
        "No EEG spectral features, "
        "condition comparisons, or "
        "model performance were computed."
    )


if __name__ == "__main__":
    try:
        main()

    except Exception as exc:
        print(
            "\nSOURCE VERIFICATION FAILED\n"
            f"{type(exc).__name__}: "
            f"{exc}",
            file=sys.stderr,
        )

        sys.exit(1)