
import sys
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    FS,
    WINDOW_SIZE,
    BEAT_SYMBOLS,
    MITDB_DIR,
    EXCLUDED_RECORDS,
    AUDIT_DIR,
)

from lib.segmentation import (
    load_record,
    segmentation_windows,
)


# ---------------------------------------
# Configuration
# ---------------------------------------

RECORDS = sorted(
    path.stem
    for path in MITDB_DIR.glob("*.hea")
    if path.stem.isdigit()
    and path.stem not in EXCLUDED_RECORDS
)

assert len(RECORDS) == 44, (
    f"Expected 44 recordings, found {len(RECORDS)}"
)


# ---------------------------------------
# Validate individual recording
# ---------------------------------------

def validate_record(record_id):

    record, ann = load_record(record_id)
    windows = segmentation_windows(record_id)

    df = pd.DataFrame(windows)

    samples = np.asarray(ann.sample)
    symbols = np.asarray(ann.symbol)

    n_samples = record.sig_len

    expected_windows = n_samples // WINDOW_SIZE
    retained_samples = expected_windows * WINDOW_SIZE

    # Annotations within complete windows
    retained_mask = samples < retained_samples

    # Original beat annotations
    beat_mask = np.isin(symbols, list(BEAT_SYMBOLS))

    expected_beats = np.sum(
        retained_mask & beat_mask
    )

    expected_v_beats = np.sum(
        retained_mask & (symbols == "V")
    )

    # ---------------------------------------
    # Validation checks
    # ---------------------------------------

    assert record.fs == FS

    assert len(df) == expected_windows, (
        "Incorrect number of windows"
    )

    assert df["window_id"].is_unique, (
        "Duplicated window IDs"
    )

    assert df["signal"].apply(
        len
    ).eq(WINDOW_SIZE).all(), (
        "Incorrect window length"
    )

    assert df["n_beats"].sum() == expected_beats, (
        "Beat count mismatch"
    )

    assert (
        df["n_ventricular_beats"].sum()
        == expected_v_beats
    ), "Ventricular beat count mismatch"

    # Validate window boundaries
    expected_starts = np.arange(
        expected_windows
    ) * WINDOW_SIZE

    assert np.array_equal(
        df["start_sample"].values,
        expected_starts
    )

    assert np.array_equal(
        df["end_sample"].values,
        expected_starts + WINDOW_SIZE
    )

    # Validate N and V labels independently
    for window in windows:

        beats = window["beat_symbols"]

        if window["label"] == "N":
            assert len(beats) > 0
            assert set(beats) == {"N"}

        elif window["label"] == "V":
            assert "V" in beats

        elif window["label"] == "Other":
            assert len(beats) > 0
            assert "V" not in beats
            assert set(beats) != {"N"}

        elif window["label"] == "No_beats":
            assert len(beats) == 0

        else:
            raise ValueError("Unexpected label")

        # Validate annotation positions
        assert all(
            0 <= s < WINDOW_SIZE
            for s in window["annotation_samples"]
        )

        assert all(
            0 <= s < WINDOW_SIZE
            for s in window["beat_samples"]
        )

    # All retained V beats must belong to V windows
    assert df.loc[
        df["label"] == "V",
        "n_ventricular_beats"
    ].sum() == expected_v_beats

    # ---------------------------------------
    # Recording summary
    # ---------------------------------------

    label_counts = df["label"].value_counts()

    print("\n" + "=" * 60)
    print(f"Record: {record_id}")
    print(f"Patient ID: {df['patient_id'].iloc[0]}")
    print(f"Available leads: {record.sig_name}")
    print(f"Selected lead: {df['lead'].iloc[0]}")
    print(f"Sampling frequency: {record.fs} Hz")
    print(f"Total samples: {n_samples}")
    print(f"Discarded samples: {n_samples - retained_samples}")

    print("\nOriginal annotation counts:")
    print(dict(sorted(Counter(symbols).items())))

    print("\nNon-beat annotation symbols:")
    print(sorted(set(symbols) - BEAT_SYMBOLS))

    print("\nSegment counts:")
    print(label_counts.to_string())

    print("\nBeat counts:")
    print(f"Total retained beats: {expected_beats}")
    print(f"V beats (full recording): {np.sum(symbols == 'V')}")
    print(f"V beats (retained windows): {expected_v_beats}")

    print("\nAll validation checks passed.")

    return {
        "record_id": record_id,
        "patient_id": df["patient_id"].iloc[0],
        "lead": df["lead"].iloc[0],
        "total_windows": len(df),
        "N_windows": label_counts.get("N", 0),
        "V_windows": label_counts.get("V", 0),
        "Other_windows": label_counts.get("Other", 0),
        "No_beats_windows": label_counts.get("No_beats", 0),
        "total_beats": int(expected_beats),
        "V_beats_full": int(np.sum(symbols == "V")),
        "V_beats_retained": int(expected_v_beats),
    }


# ---------------------------------------
# Main
# ---------------------------------------


def main():

    results = []

    for record_id in RECORDS:
        results.append(validate_record(record_id))

    summary = pd.DataFrame(results)

    # ---------------------------------------
    # Database-wide validation
    # ---------------------------------------

    assert summary["record_id"].nunique() == 44
    assert summary["patient_id"].nunique() == 43

    patient_ids = summary.set_index(
        "record_id"
    )["patient_id"]

    assert patient_ids["201"] == patient_ids["202"]

    assert not set(
        summary["record_id"]
    ).intersection(EXCLUDED_RECORDS)

    assert summary["total_windows"].sum() == 7920

    label_columns = [
        "N_windows",
        "V_windows",
        "Other_windows",
        "No_beats_windows",
    ]

    assert (
        summary[label_columns].sum(axis=1)
        == summary["total_windows"]
    ).all()

    # Additional statistics
    summary["NV_windows"] = (
        summary["N_windows"]
        + summary["V_windows"]
    )

    summary["V_beats_discarded"] = (
        summary["V_beats_full"]
        - summary["V_beats_retained"]
    )

    # ---------------------------------------
    # Database summary
    # ---------------------------------------

    print("\n" + "=" * 60)
    print("DATABASE VALIDATION SUMMARY")
    print("=" * 60)

    print(summary.to_string(index=False))

    print("\nTotal recordings:", len(summary))
    print("Unique patients:", summary["patient_id"].nunique())

    numeric_columns = summary.select_dtypes(
        include="number"
    ).columns

    print("\nDatabase totals:")
    print(summary[numeric_columns].sum().to_string())

    print("\nSelected ECG leads:")
    print(summary["lead"].value_counts().to_string())

    # ---------------------------------------
    # Save audit
    # ---------------------------------------

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = AUDIT_DIR / "record_statistics.csv"

    summary.to_csv(output_path, index=False)

    print(f"\nStatistics saved to: {output_path}")
    print("\nAll recordings validated successfully.")



if __name__ == "__main__":
    main()
