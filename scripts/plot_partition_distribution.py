
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    DS1,
    DS2,
    AUDIT_DIR,
    FIGURES_DIR,
    STYLE_FILE,
)


# ---------------------------------------
# Configuration
# ---------------------------------------

INPUT_FILE = AUDIT_DIR / "record_statistics.csv"

OUTPUT_DIR = FIGURES_DIR / "supplementary"

COLORS = {
    "DS1": "#0072B2",
    "DS2": "#E69F00",
}

METRICS = {
    "NV_windows": "Total segments",
    "N_windows": "Normal segments",
    "V_windows": "Ventricular segments",
    "V_beats_retained": "Ventricular beats",
}

plt.style.use(STYLE_FILE)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------
# Load record statistics
# ---------------------------------------

df = pd.read_csv(
    INPUT_FILE,
    dtype={
        "record_id": str,
        "patient_id": str,
    },
)

ds1_records = set(map(str, DS1))
ds2_records = set(map(str, DS2))


# ---------------------------------------
# Validate partition
# ---------------------------------------

assert df["record_id"].is_unique

assert ds1_records.isdisjoint(ds2_records), (
    "Record overlap between DS1 and DS2."
)

assert ds1_records | ds2_records == set(df["record_id"]), (
    "Partition does not match the available recordings."
)

df_ds1 = df[df["record_id"].isin(ds1_records)]
df_ds2 = df[df["record_id"].isin(ds2_records)]

assert set(df_ds1["patient_id"]).isdisjoint(
    set(df_ds2["patient_id"])
), "Patient overlap between DS1 and DS2."


# ---------------------------------------
# Calculate partition statistics
# ---------------------------------------

columns = list(METRICS.keys())

counts = pd.DataFrame({
    "DS1": df_ds1[columns].sum(),
    "DS2": df_ds2[columns].sum(),
})

counts["Total"] = counts.sum(axis=1)

percentages = counts[["DS1", "DS2"]].div(
    counts["Total"], axis=0
) * 100

print("\nAbsolute counts:")
print(counts.to_string())

print("\nPercentage distribution:")
print(percentages.round(2).to_string())


# ---------------------------------------
# Plot
# ---------------------------------------

fig, ax = plt.subplots(figsize=(13, 6))

y = np.arange(len(METRICS))

ds1_percentages = percentages["DS1"].to_numpy()
ds2_percentages = percentages["DS2"].to_numpy()

bar_height = 0.65

ax.barh(
    y,
    ds1_percentages,
    height=bar_height,
    color=COLORS["DS1"],
    label="DS1",
)

ax.barh(
    y,
    ds2_percentages,
    left=ds1_percentages,
    height=bar_height,
    color=COLORS["DS2"],
    label="DS2",
)


# ---------------------------------------
# Absolute counts and percentages
# ---------------------------------------

for i, metric in enumerate(METRICS):

    p1 = percentages.loc[metric, "DS1"]
    p2 = percentages.loc[metric, "DS2"]

    n1 = counts.loc[metric, "DS1"]
    n2 = counts.loc[metric, "DS2"]

    ax.text(
        p1 / 2,
        i,
        f"{p1:.2f}%\n({n1:,})",
        ha="center",
        va="center",
        fontsize=18,
        color="white",
    )

    ax.text(
        p1 + p2 / 2,
        i,
        f"{p2:.2f}%\n({n2:,})",
        ha="center",
        va="center",
        fontsize=18,
        color="black",
    )


# ---------------------------------------
# Reference line for ideal balance
# ---------------------------------------

ax.axvline(
    50,
    color="black",
    linestyle="--",
    linewidth=1.2,
    zorder=3,
)


# ---------------------------------------
# Formatting
# ---------------------------------------

ax.set_yticks(y)
ax.set_yticklabels(list(METRICS.values()))

ax.invert_yaxis()

ax.set_xlim(0, 100)
ax.set_xticks(np.arange(0, 101, 25))
ax.xaxis.set_major_formatter(PercentFormatter(100))

ax.set_xlabel("Percentage of total")

ax.tick_params(axis="y", length=0)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_visible(False)

ax.grid(False)

ax.legend(
    loc="lower center",
    bbox_to_anchor=(0.5, 1.02),
    ncol=2,
    frameon=False,
)

fig.tight_layout()


# ---------------------------------------
# Save figure
# ---------------------------------------

for extension in ["eps", "pdf"]:

    output_path = (
        OUTPUT_DIR
        / f"partition_distribution.{extension}"
    )

    fig.savefig(
        output_path,
        format=extension,
        bbox_inches="tight",
    )

    print(f"\nFigure saved to: {output_path}")

plt.show()
