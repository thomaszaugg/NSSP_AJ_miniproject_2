import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "part1_2"
DB1_URL = "https://ninapro.hevs.ch/files/DB1/Preprocessed/s{}.zip"
FS = 100  # NinaPro DB1: RMS envelope from Otto Bock electrodes


# --- Data ---------------------------------------------------------------------

def fetch_db1(subjects=range(1, 28), exercise=1):
    """Download NinaPro DB1 and keep only the E{exercise} .mat per subject.
    Skips subjects that are already downloaded."""
    RAW.mkdir(parents=True, exist_ok=True)
    for s in subjects:
        target = RAW / f"S{s}_A1_E{exercise}.mat"
        if target.exists():
            continue
        print(f"Downloading subject {s}...")
        with urllib.request.urlopen(DB1_URL.format(s)) as r:
            zf = zipfile.ZipFile(io.BytesIO(r.read()))
        name = next(n for n in zf.namelist()
                    if n.upper().endswith(f"_E{exercise}.MAT"))
        target.write_bytes(zf.read(name))


def load_subject(subj, exercise=1):
    """One DB1 subject -> emg (n, 10), movement label (n,), repetition (n,).
    Uses the relabelled restimulus / rerepetition."""
    d = loadmat(RAW / f"S{subj}_A1_E{exercise}.mat")
    return d["emg"], d["restimulus"].ravel().astype(int), d["rerepetition"].ravel().astype(int)


# --- Preprocessing ------------------------------------------------------------

def segment(emg, label, rep):
    """One trial per movement x repetition (rest = label 0 is skipped)."""
    trials = []
    for m in np.unique(label[label > 0]):
        for r in np.unique(rep[(label == m) & (rep > 0)]):
            mask = (label == m) & (rep == r)
            trials.append({"movement": int(m), "rep": int(r), "emg": emg[mask]})
    return trials


def qc(trials, emg, dur_range=(0.5, 2.0), spike_ratio=4.0, flat_std=1e-6):
    """Rule-based quality control, thresholds fixed in advance.

    - Flat channel: std over the whole recording ~ 0 (disconnected electrode).
      Checked per recording, not per trial: weak channels (e.g. ch5-7) sit at the
      quantisation floor during many trials when the muscle is not recruited.
    - Duration: trial length outside dur_range x the median length of that movement
      (catches relabelling failures).
    - Spike: trial max on a channel > spike_ratio x that channel's recording p99.9
      (catches transient artefacts; S2 normal ratio is ~1.3-2).

    Returns kept trials, a removal table (movement, rep, reason) and flat channels (0-based).
    """
    flat_channels = np.where(emg.std(axis=0) < flat_std)[0].tolist()
    p999 = np.percentile(emg, 99.9, axis=0)

    lengths = np.array([len(t["emg"]) for t in trials])
    movements = np.array([t["movement"] for t in trials])
    median_len = {m: np.median(lengths[movements == m]) for m in np.unique(movements)}

    kept, removed = [], []
    for t in trials:
        x = t["emg"]
        reasons = []

        ratio = len(x) / median_len[t["movement"]]
        if not dur_range[0] <= ratio <= dur_range[1]:
            reasons.append(f"duration {ratio:.2f}x median")

        if len(x) > 0:
            spiky = np.where(x.max(axis=0) > spike_ratio * p999)[0]
            if spiky.size:
                reasons.append("spike on " + ", ".join(f"ch{c + 1}" for c in spiky))

        if reasons:
            removed.append({"movement": t["movement"], "rep": t["rep"], "reason": "; ".join(reasons)})
        else:
            kept.append(t)

    return kept, pd.DataFrame(removed, columns=["movement", "rep", "reason"]), flat_channels