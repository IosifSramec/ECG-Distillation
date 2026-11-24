import wfdb
import neurokit2 as nk
import numpy as np


def extract_beats(record_path, channel=0, win_before=250, win_after=250, normalize=True):
    """
    record → array of heartbeats aligned on the R-peak and normalized.
    Returns shape (n_beats, win_before + win_after).
    """
    rec = wfdb.rdrecord(str(record_path))      # full local path; str() if it is a Path
    sig = rec.p_signal[:, channel]
    fs = rec.fs

    # Clean first (removes baseline wander and noise): on the raw channel, R-peak detection
    # without cleaning finds no peaks at all in 76 of the 310 ECG-ID records.
    sig = nk.ecg_clean(sig, sampling_rate=fs)

    # ecg_peaks returns a tuple (signals, info); the R-peak indices are in info["ECG_R_Peaks"].
    _, info = nk.ecg_peaks(sig, sampling_rate=fs)
    rpeaks = info["ECG_R_Peaks"]

    beats = []
    for r in rpeaks:
        start = r - win_before
        end = r + win_after
        if start < 0 or end > len(sig):        # skip the edges → all beats have a fixed length
            continue
        beat = sig[start:end]
        if normalize:
            beat = (beat - beat.mean()) / (beat.std() + 1e-8)   # +eps: avoids division by zero on a flat beat
        beats.append(beat)

    if not beats:                              # no valid beat
        return np.empty((0, win_before + win_after))
    return np.stack(beats)                     # (n_beats, win_before + win_after)

def extract_beats_from_records(record_paths, channel=0, win_before=250, win_after=250, normalize=True):
    """
    Extracts the heartbeats from multiple records.
    Returns X (n_beats, win_before+win_after) and y (n_beats,) with the IDENTITY
    of the person for each beat. Split-agnostic — call it separately on train/val/test.
    """
    X = []
    y = []
    for record_path in record_paths:
        person_id = record_path.parent.name                 # recover the person from the path
        beats = extract_beats(record_path, channel, win_before, win_after, normalize)
        X.append(beats)
        y.extend([person_id] * len(beats))                  # one identity per beat
    if not X:                                               # empty list of records
        return np.empty((0, win_before + win_after)), np.array([])
    return np.concatenate(X), np.array(y) 
