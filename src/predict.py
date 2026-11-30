"""Predictions on new, unlabelled recordings (the hidden data of the bonus).

One command, from the repository root. The folder must have the patient
``.txt`` and the ``.wav`` files, in the same format as the CirCor training
data; the ``.hea`` headers are optional::

    python -m src.predict --recordings-dir data/hidden

1. If ``--cache-dir`` (default ``data/cache_hidden``) has no spectrograms for
   these recordings yet, they are computed with the same pipeline as the
   training data (``src/preprocess.py``, no labels, no statistics).
2. The windows are standardized with the **training** statistics stored in the
   checkpoints, and the final model gives one label per patient.

Model: ``--model best`` (default) takes the final model of ``src/hparam.py``
with the higher honest estimate (5-fold cross-validation of its
configuration, ``python -m src.hparam cv``); ``--model cnn`` or ``rnn`` forces
one. Writes ``submission/predictions.csv`` (``patient_id,murmur``) and warns if
the number of predictions differs from the number of patient files.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from . import evaluate
from .data import REPO_ROOT, build_manifest
from .features import BAND, variant_name
from .hparam import HP_RESULTS, predict_patients


def honest_estimate(model: str) -> tuple[float, str]:
    """(estimate, source) of a final model: CV of its configuration, else validation."""
    final = json.loads((HP_RESULTS / model / "final.json").read_text())
    cv = REPO_ROOT / "results" / "cv" / f"hparam_{model}_{final['config']}" / "summary_1seeds.json"
    if cv.exists():
        return json.loads(cv.read_text())["ens_wa_cv"], "5-fold CV"
    return final["val_wa_ensemble"], "validation (optimistic)"


def choose_model(name: str) -> str:
    if name != "best":
        return name
    scores = {m: honest_estimate(m) for m in ("cnn", "rnn")}
    for m, (s, src) in scores.items():
        print(f"{m}: {s:.3f} ({src})")
    return max(scores, key=lambda m: scores[m][0])


def ensure_cache(recordings_dir: Path, cache_dir: Path) -> pd.DataFrame:
    manifest = build_manifest(recordings_dir, labels_csv=None)
    logmel_dir = cache_dir / variant_name(BAND) / "logmel"
    missing = [r for r in manifest["recording_id"] if not (logmel_dir / f"{r}.npy").exists()]
    if missing:
        print(f"computing the spectrograms of {len(missing)} recordings -> {cache_dir}")
        subprocess.run([sys.executable, "-m", "src.preprocess", "--recordings-dir", str(recordings_dir),
                        "--no-labels", "--cache-dir", str(cache_dir)], check=True, cwd=REPO_ROOT)
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Predict the murmur label of unlabelled patients.")
    parser.add_argument("--recordings-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=REPO_ROOT / "data" / "cache_hidden")
    parser.add_argument("--model", choices=["best", "cnn", "rnn"], default="best")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "submission" / "predictions.csv")
    args = parser.parse_args()

    manifest = ensure_cache(args.recordings_dir, args.cache_dir)
    model = choose_model(args.model)
    final = json.loads((HP_RESULTS / model / "final.json").read_text())
    print(f"final model: {model} ({final['config']}, {len(final['models'])} networks)")
    predictions = predict_patients(final, manifest, cache_dir=args.cache_dir)
    evaluate.save_submission(predictions, args.out)
    n_txt = len(list(Path(args.recordings_dir).glob("*.txt")))
    if len(predictions) != n_txt:
        print(f"WARNING: {n_txt} patient files but {len(predictions)} predictions")
    print(f"{len(predictions)} patients -> {args.out}")
    print(predictions["murmur"].value_counts().to_string())


if __name__ == "__main__":
    main()
