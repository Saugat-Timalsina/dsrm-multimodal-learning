"""
Phase 5 — Step 7B
ZIP64-aware official archive directory check.

Purpose:
Determine whether the expected missing derivative EEG file:

Experiment 3 / sub-17 / ses-02 / stim02

is present in the official hosted Experiment 3 ZIP archive.

This script reads ZIP directory metadata only using HTTP byte ranges.
It does NOT download the complete archive.
It does NOT extract EEG features.
It does NOT alter local data.
"""

from __future__ import annotations

import json
import struct
import sys
import urllib.request
from pathlib import Path


OFFICIAL_ZIP_URL = (
    "https://fcp-indi.s3.amazonaws.com/"
    "data/Projects/CUNY_MADSEN/BBBD/"
    "bids_data/experiment3.zip"
)

TARGET_FILENAME = (
    "sub-17_ses-02_task-stim02_desc-eeg.bdf"
)


def range_request(
    url: str,
    start: int,
    end: int,
) -> bytes:
    """
    Safely request only a byte range.
    """

    request = urllib.request.Request(
        url,
        headers={
            "Range": f"bytes={start}-{end}",
            "User-Agent": "BBBD-Phase5-QC/1.0",
        },
    )

    with urllib.request.urlopen(
        request,
        timeout=60,
    ) as response:

        status = getattr(
            response,
            "status",
            None,
        )

        content_range = (
            response.headers.get(
                "Content-Range"
            )
        )

        if (
            status != 206
            or not content_range
        ):
            raise RuntimeError(
                "Server did not honor "
                "HTTP byte-range request. "
                "Aborting to avoid downloading "
                "the complete archive."
            )

        return response.read()


def get_remote_size(
    url: str,
) -> int:
    """
    Determine full archive size using
    a one-byte range request.
    """

    request = urllib.request.Request(
        url,
        headers={
            "Range": "bytes=0-0",
            "User-Agent": "BBBD-Phase5-QC/1.0",
        },
    )

    with urllib.request.urlopen(
        request,
        timeout=60,
    ) as response:

        status = getattr(
            response,
            "status",
            None,
        )

        content_range = (
            response.headers.get(
                "Content-Range"
            )
        )

        if (
            status != 206
            or not content_range
        ):
            raise RuntimeError(
                "Could not safely determine "
                "remote archive size."
            )

        total_text = (
            content_range
            .split("/")[-1]
        )

        return int(total_text)


def read_zip_directory_info(
    url: str,
) -> dict:
    """
    Read EOCD.

    If ZIP64 markers are present,
    read the ZIP64 locator and ZIP64 EOCD.
    """

    total_size = get_remote_size(
        url
    )

    tail_size = min(
        total_size,
        22 + 65535 + 1024,
    )

    tail_start = (
        total_size
        - tail_size
    )

    tail = range_request(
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
            "ZIP EOCD record not found."
        )

    (
        signature,
        disk_number,
        cd_start_disk,
        entries_disk,
        entries_total,
        cd_size_32,
        cd_offset_32,
        comment_length,
    ) = struct.unpack_from(
        "<4s4H2LH",
        tail,
        eocd_index,
    )

    if signature != eocd_signature:
        raise RuntimeError(
            "Invalid EOCD signature."
        )

    zip64_needed = (
        entries_disk == 0xFFFF
        or entries_total == 0xFFFF
        or cd_size_32 == 0xFFFFFFFF
        or cd_offset_32 == 0xFFFFFFFF
    )

    result = {
        "archive_size_bytes": (
            total_size
        ),
        "zip64": zip64_needed,
    }

    if not zip64_needed:

        result.update(
            {
                "total_entries": (
                    int(entries_total)
                ),
                "central_directory_size": (
                    int(cd_size_32)
                ),
                "central_directory_offset": (
                    int(cd_offset_32)
                ),
            }
        )

        return result

    # =====================================================
    # ZIP64
    #
    # ZIP64 locator immediately precedes standard EOCD.
    # =====================================================

    absolute_eocd_offset = (
        tail_start
        + eocd_index
    )

    locator_offset = (
        absolute_eocd_offset
        - 20
    )

    if locator_offset < 0:
        raise RuntimeError(
            "Invalid ZIP64 locator offset."
        )

    locator = range_request(
        url,
        locator_offset,
        locator_offset + 19,
    )

    (
        locator_signature,
        zip64_eocd_disk,
        zip64_eocd_offset,
        total_disks,
    ) = struct.unpack(
        "<4sLQL",
        locator,
    )

    if (
        locator_signature
        != b"PK\x06\x07"
    ):
        raise RuntimeError(
            "ZIP64 locator signature "
            "not found where expected."
        )

    # ZIP64 EOCD fixed header = 56 bytes
    zip64_eocd = range_request(
        url,
        zip64_eocd_offset,
        zip64_eocd_offset + 55,
    )

    if (
        zip64_eocd[:4]
        != b"PK\x06\x06"
    ):
        raise RuntimeError(
            "Invalid ZIP64 EOCD signature."
        )

    (
        zip64_signature,
        record_size,
        version_made,
        version_needed,
        disk_number_64,
        cd_start_disk_64,
        entries_disk_64,
        entries_total_64,
        cd_size_64,
        cd_offset_64,
    ) = struct.unpack(
        "<4sQ2H2L4Q",
        zip64_eocd,
    )

    result.update(
        {
            "total_entries": int(
                entries_total_64
            ),
            "central_directory_size": int(
                cd_size_64
            ),
            "central_directory_offset": int(
                cd_offset_64
            ),
            "zip64_eocd_offset": int(
                zip64_eocd_offset
            ),
        }
    )

    return result


def read_central_directory(
    url: str,
    offset: int,
    size: int,
) -> list[str]:

    data = range_request(
        url,
        offset,
        offset + size - 1,
    )

    filenames = []

    position = 0

    signature = b"PK\x01\x02"

    while position < len(data):

        if (
            position + 46
            > len(data)
        ):
            raise RuntimeError(
                "Truncated central-directory "
                "entry."
            )

        if (
            data[
                position:
                position + 4
            ]
            != signature
        ):
            raise RuntimeError(
                "Unexpected central-directory "
                "signature at byte "
                f"{position}: "
                f"{data[position:position+4]!r}"
            )

        filename_length = (
            struct.unpack_from(
                "<H",
                data,
                position + 28,
            )[0]
        )

        extra_length = (
            struct.unpack_from(
                "<H",
                data,
                position + 30,
            )[0]
        )

        comment_length = (
            struct.unpack_from(
                "<H",
                data,
                position + 32,
            )[0]
        )

        filename_start = (
            position + 46
        )

        filename_end = (
            filename_start
            + filename_length
        )

        raw_name = data[
            filename_start:
            filename_end
        ]

        try:
            filename = raw_name.decode(
                "utf-8"
            )

        except UnicodeDecodeError:
            filename = raw_name.decode(
                "cp437"
            )

        filenames.append(
            filename
        )

        position = (
            filename_end
            + extra_length
            + comment_length
        )

    return filenames


def main() -> None:

    project_root = (
        Path(__file__)
        .resolve()
        .parents[1]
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

    print("=" * 78)
    print(
        "PHASE 5 — ZIP64 OFFICIAL "
        "ARCHIVE CHECK"
    )
    print("=" * 78)

    print(
        "Reading archive metadata only..."
    )

    archive_info = (
        read_zip_directory_info(
            OFFICIAL_ZIP_URL
        )
    )

    print(
        "Archive size:",
        archive_info[
            "archive_size_bytes"
        ],
        "bytes",
    )

    print(
        "ZIP64:",
        archive_info[
            "zip64"
        ],
    )

    print(
        "Central-directory entries:",
        archive_info[
            "total_entries"
        ],
    )

    print(
        "Central-directory size:",
        archive_info[
            "central_directory_size"
        ],
        "bytes",
    )

    print()

    filenames = (
        read_central_directory(
            OFFICIAL_ZIP_URL,
            archive_info[
                "central_directory_offset"
            ],
            archive_info[
                "central_directory_size"
            ],
        )
    )

    target_matches = [
        filename
        for filename in filenames
        if filename.endswith(
            TARGET_FILENAME
        )
    ]

    nearby_matches = [
        filename
        for filename in filenames
        if (
            "sub-17"
            in filename
            and "ses-02"
            in filename
            and "stim02"
            in filename
        )
    ]

    target_present = bool(
        target_matches
    )

    print(
        "Target derivative present:",
        target_present,
    )

    print()

    print(
        "Exact/suffix target matches:"
    )

    if target_matches:
        for filename in target_matches:
            print(
                " ",
                filename,
            )

    else:
        print(
            "  NONE"
        )

    print()

    print(
        "Other official archive files "
        "for sub-17 / ses-02 / stim02:"
    )

    for filename in nearby_matches:
        print(
            " ",
            filename,
        )

    report = {
        "phase": (
            "Phase 5 — Local Data "
            "Pipeline Implementation"
        ),
        "step": (
            "7B — ZIP64 official "
            "archive verification"
        ),
        "archive_url": (
            OFFICIAL_ZIP_URL
        ),
        "target_filename": (
            TARGET_FILENAME
        ),
        "archive_info": (
            archive_info
        ),
        "parsed_filename_count": (
            len(filenames)
        ),
        "target_present": (
            target_present
        ),
        "target_matches": (
            target_matches
        ),
        "nearby_target_trial_files": (
            nearby_matches
        ),
        "important_note": (
            "Archive directory metadata "
            "only. No EEG feature "
            "extraction or model analysis."
        ),
    }

    output_path = (
        output_dir
        / "official_archive_eeg_check.json"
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

    print()

    print(
        f"Saved: {output_path}"
    )

    print()

    print(
        "No physiological features, "
        "condition comparisons, or "
        "model performance were computed."
    )


if __name__ == "__main__":

    try:
        main()

    except Exception as exc:

        print(
            "\nOFFICIAL ARCHIVE CHECK FAILED\n"
            f"{type(exc).__name__}: "
            f"{exc}",
            file=sys.stderr,
        )

        sys.exit(1)