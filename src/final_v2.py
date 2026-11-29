"""Final models, version 2: cross-validation ensembles.

Each classifier is the ensemble of the models trained by ``src/cv.py`` on the
5 folds of the train + validation patients (one model per fold and seed).
Its recording probabilities are the mean over those models; the hierarchical
thresholds are tuned on the out-of-fold probabilities of all 800 non-test
patients, not on the 146 validation patients of the fixed split.

The description of each final classifier is ``models/final_v2/<name>.json``:
members (``results/cv`` configurations whose fold models are in
``models/cv/<config>/``), seeds and thresholds.

Command line (after training the members with ``python -m src.cv <config>
--seeds 42 1 2 --save-models``)::

    python -m src.final_v2 build cnn crnn_...        # choose members, thresholds from OOF
    python -m src.final_v2 test                      # every final classifier on the test set, once
    python -m src.final_v2 predict --recordings-dir data/hidden --cache-dir data/cache_hidden --name cnn

The test set is only read by ``test``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import evaluate
from .cv import CV_DIR, CV_MODELS_DIR, load_folds
from .data import CACHE_DIR, CLASSES, REPO_ROOT, build_manifest, load_split
from .fasttrain import best_device, build_windows, load_model, recording_probs

FINAL_DIR = REPO_ROOT / "models" / "final_v2"
RESULTS_V2 = REPO_ROOT / "results" / "final_v2"
P_COLS = [f"p_{c}" for c in CLASSES]


def member_oof(config: str, seeds) -> pd.DataFrame:
    """OOF recording probabilities of one configuration, averaged over seeds."""
    frames = [pd.read_csv(CV_DIR / config / f"oof_seed{s}.csv") for s in seeds]
    out = frames[0].copy()
    out[P_COLS] = np.mean([f[P_COLS].to_numpy() for f in frames], axis=0)
    return out


def ensemble_oof(members: list[str], seeds) -> pd.DataFrame:
    frames = [member_oof(m, seeds).sort_values("recording_id").reset_index(drop=True) for m in members]
    out = frames[0].copy()
    out[P_COLS] = np.mean([f[P_COLS].to_numpy() for f in frames], axis=0)
    return out


def build(name: str, members: list[str], seeds=(42, 1, 2), description: str = "") -> dict:
    """Save a final classifier: thresholds tuned on the OOF of its members."""
    from .cv import score_oof

    labels = load_folds().set_index("patient_id")["murmur"]
    oof = ensemble_oof(members, seeds)
    score = score_oof(oof, labels)
    paths = [str((CV_MODELS_DIR / m / f"fold{k}_seed{s}.pt").relative_to(REPO_ROOT))
             for m in members for k in sorted(oof["fold"].unique()) for s in seeds]
    missing = [p for p in paths if not (REPO_ROOT / p).exists()]
    if missing:
        raise FileNotFoundError(f"missing fold models (train with --save-models): {missing[:3]} ...")
    final = {"name": name, "description": description, "members": members, "seeds": list(seeds),
             "models": paths, "t_present": score["t_present"], "t_unknown": score["t_unknown"],
             "oof_wa_tuned": score["wa_tuned"], "oof_wa_cv": score["wa_cv"]}
    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    (FINAL_DIR / f"{name}.json").write_text(json.dumps(final, indent=2))
    return final


def load_final(name: str) -> dict:
    return json.loads((FINAL_DIR / f"{name}.json").read_text())


def predict_recordings(final: dict, recordings: pd.DataFrame, cache_dir: Path = CACHE_DIR,
                       device=None) -> np.ndarray:
    """Mean recording probabilities of all the models of ``final``."""
    device = device or best_device()
    probs, windows_by_stats = [], {}
    for p in final["models"]:
        model, prepare, cfg, stats, _ = load_model(REPO_ROOT / p, device)
        key = (p.split("/fold")[0].rsplit("/", 1)[-1], p.split("fold")[-1].split("_")[0])  # (config, fold)
        if key not in windows_by_stats:
            windows_by_stats.clear()  # one set of windows in memory at a time (models are in fold order)
            windows_by_stats[key] = build_windows(recordings, cfg, stats, cache_dir=cache_dir, device=device)
        probs.append(recording_probs(model, prepare, windows_by_stats[key]))
    return np.mean(probs, axis=0)


def predict_patients(final: dict, recordings: pd.DataFrame, cache_dir: Path = CACHE_DIR) -> pd.DataFrame:
    rp = predict_recordings(final, recordings, cache_dir)
    return evaluate.patient_predictions(rp, recordings["patient_id"].to_numpy(),
                                        t_present=final["t_present"], t_unknown=final["t_unknown"])


def bootstrap_ci(pred: pd.DataFrame, labels: pd.Series, n: int = 5000, seed: int = 0):
    """95% interval of the WA, resampling subjects (both IDs of a child together)."""
    from .data import load_patients, subject_groups

    pts = load_patients()
    grp = pd.Series(subject_groups(pts).to_numpy(), index=pts["patient_id"])
    ids = pred["patient_id"].to_numpy()
    y, p, g = labels.loc[ids].to_numpy(), pred["murmur"].to_numpy(), grp.loc[ids].to_numpy()
    groups = {k: np.where(g == k)[0] for k in np.unique(g)}
    keys = np.array(list(groups))
    rng = np.random.default_rng(seed)
    was = [evaluate.weighted_accuracy(y[s], p[s]) for s in
           (np.concatenate([groups[k] for k in rng.choice(keys, len(keys))]) for _ in range(n))]
    return [float(v) for v in np.percentile(was, [2.5, 97.5])]


def test_all(names: list[str] | None = None) -> pd.DataFrame:
    """Every final classifier on the test set (thresholds fixed beforehand)."""
    names = names or sorted(p.stem for p in FINAL_DIR.glob("*.json"))
    split = load_split()
    labels = split.set_index("patient_id")["murmur"]
    manifest = pd.read_csv(CACHE_DIR / "manifest.csv")
    test = manifest[manifest["patient_id"].isin(split.loc[split["split"] == "test", "patient_id"])]
    RESULTS_V2.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in names:
        final = load_final(name)
        pred = predict_patients(final, test)
        m = evaluate.evaluate_patients(pred, labels)
        lo, hi = bootstrap_ci(pred, labels)
        pred.to_csv(RESULTS_V2 / f"test_predictions_{name}.csv", index=False)
        evaluate.plot_confusion_matrix(m["confusion_matrix"], RESULTS_V2 / f"confusion_matrix_test_{name}.png",
                                       title=f"Test: {name}, WA {m['weighted_accuracy']:.3f}")
        serial = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in m.items()}
        (RESULTS_V2 / f"test_metrics_{name}.json").write_text(json.dumps(
            {"final_model": final, "ci95": [lo, hi], **serial}, indent=2))
        rows.append({"classifier": name, "oof_wa_cv": final["oof_wa_cv"], "test_wa": m["weighted_accuracy"],
                     "ci95_low": lo, "ci95_high": hi, "macro_f1": m["macro_f1"],
                     **{f"recall_{c}": m[f"recall_{c}"] for c in CLASSES}})
        print(f"\n== {name}: {final['description']}")
        print(evaluate.format_metrics(m))
        print(f"95% CI (subject bootstrap): [{lo:.3f}, {hi:.3f}]")
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS_V2 / "test_summary.csv", index=False)
    return table


def main():
    p = argparse.ArgumentParser(description="Cross-validation ensembles: build, test, predict.")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("name")
    b.add_argument("members", nargs="+")
    b.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 2])
    b.add_argument("--description", default="")
    t = sub.add_parser("test")
    t.add_argument("names", nargs="*")
    pr = sub.add_parser("predict")
    pr.add_argument("--recordings-dir", type=Path, required=True)
    pr.add_argument("--cache-dir", type=Path, required=True)
    pr.add_argument("--name", default="cnn")
    pr.add_argument("--out", type=Path, default=REPO_ROOT / "submission" / "predictions.csv")
    args = p.parse_args()

    if args.cmd == "build":
        final = build(args.name, args.members, tuple(args.seeds), args.description)
        print(json.dumps(final, indent=2))
    elif args.cmd == "test":
        print(test_all(args.names or None).round(3).to_string(index=False))
    else:
        recordings = build_manifest(args.recordings_dir, labels_csv=None)
        pred = predict_patients(load_final(args.name), recordings, cache_dir=args.cache_dir)
        n_txt = len(list(Path(args.recordings_dir).glob("*.txt")))
        if len(pred) != n_txt:
            print(f"WARNING: {n_txt} patient files but {len(pred)} predictions")
        evaluate.save_submission(pred, args.out)
        print(f"{len(pred)} patients -> {args.out}")
        print(pred["murmur"].value_counts().to_string())


if __name__ == "__main__":
    main()
