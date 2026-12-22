
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    DS1,
    DS2,
    EXCLUDED_RECORDS,
    AUDIT_DIR,
    PARTITIONS_DIR,
)

from lib.segmentation import get_patient_id


# ---------------------------------------
# Load record statistics
# ---------------------------------------

df = pd.read_csv(
    AUDIT_DIR / "record_statistics.csv",
    dtype={
        "record_id": str,
        "patient_id": str,
    },
)

ds1_records = set(map(str, DS1))
ds2_records = set(map(str, DS2))
excluded_records = set(map(str, EXCLUDED_RECORDS))


# ---------------------------------------
# Validate recording assignments
# ---------------------------------------

assert df["record_id"].is_unique, (
    "Duplicated records in record_statistics.csv."
)

assert len(DS1) == len(ds1_records), (
    "Duplicated records in DS1."
)

assert len(DS2) == len(ds2_records), (
    "Duplicated records in DS2."
)

assert ds1_records.isdisjoint(ds2_records), (
    "Recording overlap between DS1 and DS2."
)

all_records = ds1_records | ds2_records

assert all_records == set(df["record_id"]), (
    "Partition assignments do not match available records."
)

assert all_records.isdisjoint(excluded_records), (
    "Excluded recordings found in partition."
)

assert len(all_records) == 44
assert len(ds1_records) == 23
assert len(ds2_records) == 21

print("Recording assignments validated.")


# ---------------------------------------
# Assign partitions
# ---------------------------------------

partition_map = {
    **{record: "DS1" for record in ds1_records},
    **{record: "DS2" for record in ds2_records},
}

df["partition"] = df["record_id"].map(partition_map)

assert df["partition"].notna().all()


# ---------------------------------------
# Validate patient independence
# ---------------------------------------

expected_patient_ids = df["record_id"].map(
    get_patient_id
)

assert df["patient_id"].eq(expected_patient_ids).all(), (
    "Incorrect patient identification."
)

df_ds1 = df[df["partition"] == "DS1"]
df_ds2 = df[df["partition"] == "DS2"]

patients_ds1 = set(df_ds1["patient_id"])
patients_ds2 = set(df_ds2["patient_id"])

assert patients_ds1.isdisjoint(patients_ds2), (
    "Patient overlap between DS1 and DS2."
)

assert len(patients_ds1 | patients_ds2) == 43
assert len(patients_ds1) == 22
assert len(patients_ds2) == 21

assert {"201", "202"}.issubset(ds1_records)

print("Patient independence validated.")


# ---------------------------------------
# Validate segment counts
# ---------------------------------------

label_columns = [
    "N_windows",
    "V_windows",
    "Other_windows",
    "No_beats_windows",
]

assert (
    df[label_columns].sum(axis=1)
    == df["total_windows"]
).all()

assert (
    df["N_windows"] + df["V_windows"]
    == df["NV_windows"]
).all()

assert (
    df["V_beats_retained"]
    + df["V_beats_discarded"]
    == df["V_beats_full"]
).all()

assert df["total_windows"].sum() == 7920
assert df["N_windows"].sum() == 3970
assert df["V_windows"].sum() == 2244
assert df["NV_windows"].sum() == 6214
assert df["V_beats_retained"].sum() == 6889

print("Segment and beat counts validated.")


# ---------------------------------------
# Generate partition summary
# ---------------------------------------

summary_rows = []

for partition, group in df.groupby("partition"):

    eligible = group[group["NV_windows"] > 0]

    summary_rows.append({
        "partition": partition,
        "n_records": group["record_id"].nunique(),
        "n_patients": group["patient_id"].nunique(),
        "n_eligible_records": eligible[
            "record_id"
        ].nunique(),
        "n_eligible_patients": eligible[
            "patient_id"
        ].nunique(),
        "total_windows": group["total_windows"].sum(),
        "N_windows": group["N_windows"].sum(),
        "V_windows": group["V_windows"].sum(),
        "Other_windows": group["Other_windows"].sum(),
        "No_beats_windows": group["No_beats_windows"].sum(),
        "NV_windows": group["NV_windows"].sum(),
        "V_beats_full": group["V_beats_full"].sum(),
        "V_beats_retained": group["V_beats_retained"].sum(),
    })

summary = pd.DataFrame(summary_rows)

summary["V_prevalence_percent"] = (
    100 * summary["V_windows"] / summary["NV_windows"]
)

print("\nPARTITION SUMMARY\n")
print(summary.to_string(index=False))


# ---------------------------------------
# Save partition manifest
# ---------------------------------------

manifest = df[
    ["record_id", "patient_id", "partition"]
].sort_values("record_id")

PARTITIONS_DIR.mkdir(parents=True, exist_ok=True)

manifest_path = PARTITIONS_DIR / "partition_manifest.csv"

manifest.to_csv(manifest_path, index=False)


# ---------------------------------------
# Save partition statistics
# ---------------------------------------

AUDIT_DIR.mkdir(parents=True, exist_ok=True)

summary_path = AUDIT_DIR / "partition_statistics.csv"

summary.to_csv(summary_path, index=False)

print(f"\nManifest saved to: {manifest_path}")
print(f"Statistics saved to: {summary_path}")

print("\nAll partition validation checks passed.")
