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

Model: ``--model best`` (default) takes the final model with the higher 5-fold
cross-validation WA (only cross-validated models compete; the test set is not
used): the CNN. ``--model cnn`` or ``rnn`` forces one. Writes
``submission/predictions.csv`` (``patient_id,murmur``) and warns if the number of
predictions differs from the number of patient files.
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


def cv_estimate(model: str):
    """5-fold cross-validation WA of the final model's configuration, or None."""
    final = json.loads((HP_RESULTS / model / "final.json").read_text())
    return {r["config"]: r["cv_wa"] for r in final.get("cv", [])}.get(final["config"])


def choose_model(name: str) -> str:
    """``best``: the final model with the higher cross-validation WA. A model chosen on the
    146 validation patients among many configurations, without a cross-validation check,
    can be optimistic by several points (it happened to the CNN search), so only
    cross-validated models compete."""
    if name != "best":
        return name
    scores = {m: cv_estimate(m) for m in ("cnn", "rnn")}
    for m, s in scores.items():
        print(f"{m}: 5-fold CV WA {s:.3f}" if s is not None else f"{m}: no cross-validation estimate")
    scored = {m: s for m, s in scores.items() if s is not None}
    return max(scored, key=scored.get) if scored else "cnn"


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
