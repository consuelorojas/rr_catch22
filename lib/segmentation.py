
import wfdb
import numpy as np

from config import (
    MITDB_DIR,
    FS,
    WINDOW_DURATION,
    BEAT_SYMBOLS,
    NORMAL_SYMBOL,
    VENTRICULAR_SYMBOL,
    SAME_PATIENT_RECORDS,
    ANNOTATION_EXTENSION,
)


# ---------------------------------------
# Load ECG recording
# ---------------------------------------

def load_record(record_id, record_path=MITDB_DIR):

    path = str(record_path / str(record_id))

    record = wfdb.rdrecord(path)
    annotations = wfdb.rdann(path, ANNOTATION_EXTENSION)

    return record, annotations


# ---------------------------------------
# Patient identification
# ---------------------------------------

def get_patient_id(record_id):

    record_id = str(record_id)

    for group in SAME_PATIENT_RECORDS:
        if record_id in group:
            return group[0]

    return record_id


# ---------------------------------------
# Beat annotation filtering
# ---------------------------------------

def filter_beat_annotations(samples, symbols):

    samples = np.asarray(samples)
    symbols = np.asarray(symbols)

    mask = np.isin(symbols, list(BEAT_SYMBOLS))

    return samples[mask], symbols[mask]


# ---------------------------------------
# Window labelling
# ---------------------------------------

def label_window(beat_symbols):

    beat_symbols = np.asarray(beat_symbols)

    if len(beat_symbols) == 0:
        return "No_beats"

    if np.any(beat_symbols == VENTRICULAR_SYMBOL):
        return "V"

    if np.all(beat_symbols == NORMAL_SYMBOL):
        return "N"

    return "Other"


# ---------------------------------------
# ECG segmentation
# ---------------------------------------

def segmentation_windows(
    record_id,
    window_duration=WINDOW_DURATION,
):

    record_id = str(record_id)

    record, ann = load_record(record_id)

    fs = record.fs

    if fs != FS:
        raise ValueError(
            f"Record {record_id}: unexpected "
            f"sampling frequency {fs} Hz."
        )

    # Preserve the original channel selection
    signal = record.p_signal[:, 0]
    lead = record.sig_name[0]

    samples = np.asarray(ann.sample)
    symbols = np.asarray(ann.symbol)

    window_size = int(window_duration * fs)

    patient_id = get_patient_id(record_id)

    windows = []

    for start in range(
        0,
        len(signal) - window_size + 1,
        window_size,
    ):

        end = start + window_size
        segment_index = start // window_size

        # ECG signal
        window = signal[start:end]

        # Annotations within the window
        mask = (samples >= start) & (samples < end)

        window_samples = samples[mask] - start
        window_symbols = symbols[mask]

        # Actual beat annotations
        beat_samples, beat_symbols = (
            filter_beat_annotations(
                window_samples,
                window_symbols,
            )
        )

        # Classification label
        label = label_window(beat_symbols)

        windows.append({
            "window_id": (
                f"{record_id}_{segment_index:04d}"
            ),
            "record_id": record_id,
            "patient_id": patient_id,
            "segment_index": segment_index,
            "start_sample": start,
            "end_sample": end,
            "fs": fs,
            "lead": lead,
            "signal": window.tolist(),
            "annotation_samples": window_samples.tolist(),
            "annotation_symbols": window_symbols.tolist(),
            "beat_samples": beat_samples.tolist(),
            "beat_symbols": beat_symbols.tolist(),
            "n_beats": len(beat_symbols),
            "n_normal_beats": int(
                np.sum(beat_symbols == NORMAL_SYMBOL)
            ),
            "n_ventricular_beats": int(
                np.sum(beat_symbols == VENTRICULAR_SYMBOL)
            ),
            "label": label,
        })

    return windows
