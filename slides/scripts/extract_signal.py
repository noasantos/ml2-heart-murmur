"""Extract short real PCG excerpts for the slide figures -> slides/data/signal.json.

Needs the CirCor data locally (data/circor). Uses the project's own pre-processing
(src/features.py), so the log-mel shown on the slides is exactly the network input
before the training-set standardization.

    .venv/bin/python slides/scripts/extract_signal.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import features  # noqa: E402

DATA = Path("/Users/noasantos/Documents/Projects/ml2-heart-murmur/data/circor/training_data")
if not DATA.exists():
    DATA = ROOT / "data" / "circor" / "training_data"

# Present: holosystolic plateau murmur, grade III/VI, most audible at TV (train split).
# Absent: a train-split child without murmur, same location.
EXAMPLES = {"present": "49574_TV", "absent": None}
START_S, DUR_S = 1.0, 4.0  # one 4 s network window
N_COLS = 800               # envelope resolution for the waveform drawing


def pick_absent():
    import pandas as pd
    df = pd.read_csv(DATA.parent / "training_data.csv")
    split = pd.read_csv(ROOT / "splits" / "patient_split.csv")
    ids = set(split[(split.split == "train") & (split.murmur == "Absent")].patient_id)
    for pid in df[df.Murmur == "Absent"]["Patient ID"]:
        if pid in ids and (DATA / f"{pid}_TV.wav").exists():
            return f"{pid}_TV"


def envelope(x, n):
    x = x[: len(x) // n * n].reshape(n, -1)
    return x.min(1).round(3).tolist(), x.max(1).round(3).tolist()


def segments(rec, t0, t1):
    seg = np.loadtxt(DATA / f"{rec}.tsv")
    out = []
    for a, b, s in seg:
        if b < t0 or a > t1 or int(s) == 0:
            continue
        out.append([round(max(a, t0) - t0, 3), round(min(b, t1) - t0, 3), int(s)])
    return out  # state 1 = S1, 2 = systole, 3 = S2, 4 = diastole


def main():
    EXAMPLES["absent"] = pick_absent()
    out = {"start_s": START_S, "dur_s": DUR_S, "sr": features.SR, "band": list(features.BAND)}
    for name, rec in EXAMPLES.items():
        raw = features.load_audio(DATA / f"{rec}.wav")
        i0, i1 = int(START_S * features.SR), int((START_S + DUR_S) * features.SR)
        proc = features.preprocess_signal(raw)
        spec = features.logmel(proc)[:, int(START_S * 100): int((START_S + DUR_S) * 100)]
        rawn = (raw - raw.mean()) / (raw.std() + 1e-8)
        out[name] = {
            "recording": rec,
            "raw": envelope(rawn[i0:i1], N_COLS),
            "filtered": envelope(proc[i0:i1], N_COLS),
            "logmel": np.round(spec, 2).tolist(),  # 64 x 400
            "segments": segments(rec, START_S, START_S + DUR_S),
        }
    path = ROOT / "slides" / "data" / "signal.json"
    path.write_text(json.dumps(out))
    print("wrote", path, {k: v["recording"] for k, v in out.items() if isinstance(v, dict)})


if __name__ == "__main__":
    main()
