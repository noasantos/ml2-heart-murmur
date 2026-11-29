"""Cross-validation on the 800 non-test patients (train + validation).

The fixed validation set has only 146 patients: the weighted accuracy moves by
0.02-0.04 between epochs and its 95% interval is about +-0.08, so most
differences between experiments are noise. Here every choice is made with
5-fold cross-validation by subject on the train + validation patients; the
142 test patients are never touched.

- ``make_folds``: 5 folds of subjects (both IDs of a child in the same fold),
  stratified by the subject label, saved to ``splits/cv_folds.csv``.
- ``run_cv``: trains a ``fasttrain.TrainConfig`` on 4 folds, early stopping
  and thresholds on the 5th, for every fold and seed, and keeps the
  out-of-fold (OOF) recording probabilities of all 800 patients.
- ``score_oof``: patient-level WA of the OOF probabilities, with the
  thresholds tuned on all 800 patients (``wa_tuned``) and, more honest,
  tuned on the other 4 folds and applied to each fold (``wa_cv``).

Command line::

    python -m src.cv --list
    python -m src.cv crnn rnn_gru_bi            # run configurations
    python -m src.cv crnn --seeds 42 1 2 --save-models

Results go to ``results/cv/<name>/`` (OOF probabilities, histories) and one
row per run in ``results/cv/summary.csv``.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import evaluate
from .data import CACHE_DIR, CLASSES, REPO_ROOT, load_patients, load_split, subject_groups
from .fasttrain import TrainConfig, best_device, build_windows, feature_stats, fit, save_model

CV_DIR = REPO_ROOT / "results" / "cv"
FOLDS_PATH = REPO_ROOT / "splits" / "cv_folds.csv"
CV_MODELS_DIR = REPO_ROOT / "models" / "cv"
_PRIORITY = {"Present": 0, "Unknown": 1, "Absent": 2}


# ---------------------------------------------------------------------------
# Folds
# ---------------------------------------------------------------------------

def make_folds(n_folds: int = 5, seed: int = 0) -> pd.DataFrame:
    """Folds of the non-test patients, grouped by subject and stratified."""
    from sklearn.model_selection import StratifiedKFold

    split = load_split()
    patients = load_patients()
    patients = patients[patients["patient_id"].isin(split.loc[split["split"] != "test", "patient_id"])]
    groups = pd.Series(subject_groups(patients).to_numpy(), index=patients["patient_id"].to_numpy())
    rank = patients.set_index("patient_id")["murmur"].map(_PRIORITY)
    g_label = rank.groupby(groups).min()
    fold_of_group = pd.Series(-1, index=g_label.index)
    skf = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
    for k, (_, idx) in enumerate(skf.split(g_label.index, g_label.to_numpy())):
        fold_of_group.iloc[idx] = k
    out = pd.DataFrame({"patient_id": groups.index, "fold": fold_of_group.loc[groups.to_numpy()].to_numpy()})
    out = out.merge(split[["patient_id", "murmur"]], on="patient_id")
    return out.sort_values("patient_id").reset_index(drop=True)


def load_folds() -> pd.DataFrame:
    if not FOLDS_PATH.exists():
        folds = make_folds()
        folds.to_csv(FOLDS_PATH, index=False)
    return pd.read_csv(FOLDS_PATH)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _rule(table: pd.DataFrame, t_p: float, t_u: float) -> np.ndarray:
    return np.where(table["max_p_Present"] >= t_p, "Present",
                    np.where(table["max_p_Unknown"] >= t_u, "Unknown", "Absent"))


def score_oof(oof: pd.DataFrame, labels: pd.Series) -> dict:
    """WA of out-of-fold recording probabilities (columns p_Present, p_Unknown,
    p_Absent, patient_id, fold)."""
    probs = oof[[f"p_{c}" for c in CLASSES]].to_numpy()
    t_p, t_u, wa_tuned = evaluate.tune_thresholds(probs, oof["patient_id"], labels)
    preds = []
    for k in sorted(oof["fold"].unique()):
        inside, outside = oof["fold"] == k, oof["fold"] != k
        tp_k, tu_k, _ = evaluate.tune_thresholds(probs[outside], oof.loc[outside, "patient_id"], labels)
        preds.append(evaluate.patient_predictions(probs[inside], oof.loc[inside, "patient_id"],
                                                  t_present=tp_k, t_unknown=tu_k))
    m = evaluate.evaluate_patients(pd.concat(preds), labels)
    return {"wa_tuned": wa_tuned, "t_present": t_p, "t_unknown": t_u, "wa_cv": m["weighted_accuracy"],
            "recall_Present": m["recall_Present"], "recall_Unknown": m["recall_Unknown"],
            "recall_Absent": m["recall_Absent"], "macro_f1": m["macro_f1"]}


# ---------------------------------------------------------------------------
# Running a configuration
# ---------------------------------------------------------------------------

def _manifest(cfg: TrainConfig) -> pd.DataFrame:
    return pd.read_csv(CACHE_DIR / "manifest.csv")


def run_cv(name: str, cfg: TrainConfig, seeds=(42,), folds: pd.DataFrame | None = None,
           save_models: bool = False, verbose: bool = True) -> dict:
    """Train ``cfg`` on every fold and seed; returns the summary row."""
    device = best_device()
    folds = load_folds() if folds is None else folds
    labels = folds.set_index("patient_id")["murmur"]
    manifest = _manifest(cfg).merge(folds[["patient_id", "fold"]], on="patient_id")  # drops test
    out_dir = CV_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.time()
    oof = {s: [] for s in seeds}
    rows = []
    for k in sorted(folds["fold"].unique()):
        tr_rows, va_rows = manifest[manifest["fold"] != k], manifest[manifest["fold"] == k]
        stats = feature_stats(tr_rows, cfg)
        tr_w = build_windows(tr_rows, cfg, stats, training=True, device=device)
        va_w = build_windows(va_rows, cfg, stats, device=device)
        for s in seeds:
            model, _, best, hist = fit(cfg, tr_w, va_w, labels, seed=s, device=device)
            hist.to_csv(out_dir / f"history_fold{k}_seed{s}.csv", index=False)
            rp = pd.DataFrame(best["rec_probs"], columns=[f"p_{c}" for c in CLASSES])
            rp.insert(0, "fold", k)
            rp.insert(0, "patient_id", va_w["recordings"]["patient_id"].to_numpy())
            rp.insert(0, "recording_id", va_w["recordings"]["recording_id"].to_numpy())
            oof[s].append(rp)
            rows.append({"fold": k, "seed": s, "best_epoch": best["epoch"], "fold_wa_tuned": best["wa"]})
            if save_models:
                save_model(CV_MODELS_DIR / name / f"fold{k}_seed{s}.pt", model, cfg, stats,
                           {"fold": k, "seed": s, "epoch": best["epoch"], "fold_wa": best["wa"]})
            if verbose:
                print(f"[{name}] fold {k} seed {s}: best epoch {best['epoch']}, fold WA {best['wa']:.4f} "
                      f"({(time.time() - start) / 60:.1f} min)", flush=True)
            del model
        del tr_w, va_w
        if device.type == "mps":
            torch.mps.empty_cache()

    per_seed = {}
    for s in seeds:
        o = pd.concat(oof[s], ignore_index=True)
        o.to_csv(out_dir / f"oof_seed{s}.csv", index=False)
        per_seed[s] = o
    ens = per_seed[seeds[0]].copy()
    cols = [f"p_{c}" for c in CLASSES]
    ens[cols] = np.mean([per_seed[s][cols].to_numpy() for s in seeds], axis=0)
    ens.to_csv(out_dir / "oof_ensemble.csv", index=False)

    single = [score_oof(per_seed[s], labels) for s in seeds]
    ens_score = score_oof(ens, labels)
    runs = pd.DataFrame(rows)
    runs.to_csv(out_dir / "runs.csv", index=False)
    summary = {"name": name, "seeds": len(seeds),
               "wa_cv_single_mean": float(np.mean([r["wa_cv"] for r in single])),
               "wa_cv_single_std": float(np.std([r["wa_cv"] for r in single])),
               "wa_tuned_single_mean": float(np.mean([r["wa_tuned"] for r in single])),
               **{f"ens_{k}": v for k, v in ens_score.items()},
               "mean_best_epoch": float(runs["best_epoch"].mean()),
               "minutes": round((time.time() - start) / 60, 1),
               "config": json.dumps(cfg.to_dict())}
    (out_dir / f"summary_{len(seeds)}seeds.json").write_text(json.dumps(summary, indent=1))
    collect_summary()
    if verbose:
        print(f"[{name}] OOF WA (thresholds by CV) single {summary['wa_cv_single_mean']:.4f} "
              f"+- {summary['wa_cv_single_std']:.4f} | seed ensemble {ens_score['wa_cv']:.4f} "
              f"| tuned on all {ens_score['wa_tuned']:.4f} | {summary['minutes']} min", flush=True)
    return summary


def collect_summary() -> pd.DataFrame:
    """Gather every ``results/cv/*/summary_*.json`` into ``results/cv/summary.csv``."""
    rows = [json.loads(p.read_text()) for p in sorted(CV_DIR.glob("*/summary_*seeds.json"))]
    table = pd.DataFrame(rows)
    if len(table):
        table = table.sort_values("ens_wa_cv", ascending=False)
        table.to_csv(CV_DIR / "summary.csv", index=False)
    return table


# ---------------------------------------------------------------------------
# Configurations
# ---------------------------------------------------------------------------

BASE = TrainConfig(architecture="crnn")
RNN = TrainConfig(architecture="rnn", model_kwargs={"cell": "gru", "bidirectional": True,
                                                     "pooling": "mean", "time_pool": 4},
                  weight_decay=0.0)

CONFIGS: dict[str, TrainConfig] = {
    # reference: the final CNN of the project (CRNN), same settings as src/experiments.py
    "crnn": BASE,
    # --- second classifier: RNN ---
    "rnn_vanilla_400_last": replace(RNN, model_kwargs={"cell": "rnn", "bidirectional": False,
                                                       "pooling": "last", "time_pool": 1}),
    "rnn_vanilla_100_last": replace(RNN, model_kwargs={"cell": "rnn", "bidirectional": False,
                                                       "pooling": "last", "time_pool": 4}),
    "rnn_gru_100_last": replace(RNN, model_kwargs={"cell": "gru", "bidirectional": False,
                                                   "pooling": "last", "time_pool": 4}),
    "rnn_gru_bi_100_mean": RNN,
    "rnn_lstm_bi_100_mean": replace(RNN, model_kwargs={"cell": "lstm", "bidirectional": True,
                                                       "pooling": "mean", "time_pool": 4}),
    "rnn_gru_bi_200_mean": replace(RNN, model_kwargs={"cell": "gru", "bidirectional": True,
                                                      "pooling": "mean", "time_pool": 2}),
    "rnn_gru_bi_50_mean": replace(RNN, model_kwargs={"cell": "gru", "bidirectional": True,
                                                     "pooling": "mean", "time_pool": 8}),
    "rnn_gru_bi2_100_mean": replace(RNN, model_kwargs={"cell": "gru", "bidirectional": True, "num_layers": 2,
                                                       "pooling": "mean", "time_pool": 4}),
    "rnn_gru_bi_100_mean_h128": replace(RNN, model_kwargs={"cell": "gru", "bidirectional": True, "hidden": 128,
                                                           "pooling": "mean", "time_pool": 4}),
    "rnn_gru_bi_100_mean_noaug": replace(RNN, n_freq=0, n_time=0),
    "rnn_lstm_bi2_100_mean": replace(RNN, model_kwargs={"cell": "lstm", "bidirectional": True, "num_layers": 2,
                                                        "pooling": "mean", "time_pool": 4}),
    "rnn_lstm_bi_100_mean_h128": replace(RNN, model_kwargs={"cell": "lstm", "bidirectional": True, "hidden": 128,
                                                            "pooling": "mean", "time_pool": 4}),
    "rnn_lstm_bi_200_mean": replace(RNN, model_kwargs={"cell": "lstm", "bidirectional": True,
                                                       "pooling": "mean", "time_pool": 2}),
    "rnn_lstm_bi_50_mean": replace(RNN, model_kwargs={"cell": "lstm", "bidirectional": True,
                                                      "pooling": "mean", "time_pool": 8}),
    "rnn_lstm_bi_100_mean_wd": replace(RNN, model_kwargs={"cell": "lstm", "bidirectional": True,
                                                          "pooling": "mean", "time_pool": 4}, weight_decay=1e-4),
    # --- CRNN: pre-processing variants (one change at a time) ---
    "crnn_mfcc": replace(BASE, feature="mfcc"),
    "crnn_band400": replace(BASE, band=(25.0, 400.0)),
    "crnn_win2": replace(BASE, window_s=2.0, hop_s=1.0),
    "crnn_win6": replace(BASE, window_s=6.0, hop_s=3.0),
    "crnn_win4_hop1": replace(BASE, hop_s=1.0),
    "crnn_trim": replace(BASE, trim_to_annotation=True),
    "crnn_patientlabels": replace(BASE, label_mode="patient"),
    # --- CRNN: training variants ---
    "crnn_noaug": replace(BASE, n_freq=0, n_time=0),
    "crnn_cosine": replace(BASE, scheduler="cosine", patience=30, epochs=25),
    "crnn_patience10": replace(BASE, patience=10, epochs=40),
    "crnn_sqrtw": replace(BASE, class_weights="sqrt"),
    "crnn_ls01": replace(BASE, label_smoothing=0.1),
    "crnn_selectloss": replace(BASE, select="loss", patience=8),
    "crnn_wd1e3": replace(BASE, weight_decay=1e-3),
    "crnn_lr3e4": replace(BASE, lr=3e-4, patience=8, epochs=40),
    "cnn1d": replace(BASE, architecture="cnn1d", clip=None),
}


def main():
    p = argparse.ArgumentParser(description="Cross-validation on the train + validation patients.")
    p.add_argument("configs", nargs="*")
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--save-models", action="store_true")
    p.add_argument("--list", action="store_true")
    args = p.parse_args()
    if args.list or not args.configs:
        for k in CONFIGS:
            print(k)
        return
    for name in args.configs:
        run_cv(name, CONFIGS[name], seeds=tuple(args.seeds), save_models=args.save_models)


if __name__ == "__main__":
    main()
