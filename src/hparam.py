"""Hyperparameter search for the two final classifiers, on the validation set.

The first versions of the CNN (``src/experiments.py``) and of the RNN
(``src/rnn.py``) were trained with fixed hyperparameters: Adam lr 1e-3,
weight decay 1e-4, batch 64, dropout 0.3, SpecAugment with 2+2 masks. Here
those choices are searched, for the architecture family of each final model:

- ``cnn``: the CRNN (3 Conv1d blocks + bidirectional GRU, ``models.CRNN``);
- ``rnn``: a recurrent network over the log-mel frames
  (``models.RNNClassifier``): cell (GRU or LSTM), hidden size, layers,
  direction, pooling and sequence length are searched too.

Protocol (the test set is not used):

1. **Stage 1, random search:** ``N_CONFIGS`` configurations drawn at random
   from ``SPACES`` (fixed seed), plus the configuration used so far
   (``baseline``), each trained once (seed 42) on the training split, with
   early stopping and thresholds on the validation split.
2. **Stage 2:** the ``TOP_K`` best configurations of stage 1 are trained with
   two more seeds (1 and 2). One run's validation WA moves by about 0.02 with
   the seed, so the choice is made on the mean of 3 seeds (ties: smaller std).
3. **Final model:** the 3 seeds of the chosen configuration, averaged (as for
   the other final models); thresholds tuned on the validation probabilities
   of the ensemble.

The validation WA of the chosen configuration is optimistic (it is the best of
many tries on the same 146 patients); the honest estimate is the 5-fold
cross-validation of that configuration (``python -m src.hparam cv``).

Command line::

    python -m src.hparam stage1 cnn --worker 0 --n-workers 2   # ML2_DEVICE picks the device
    python -m src.hparam stage2 cnn
    python -m src.hparam table cnn
    python -m src.hparam final cnn
    python -m src.hparam cv cnn                                 # honest estimate, 5-fold CV
    python -m src.hparam test                                   # final models, test set, once

Results: ``results/hparam/<model>/`` (one json per run, ``stage1.csv``,
``stage2.csv``, ``final.json``); fold models in ``models/hparam/<model>/``.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import evaluate
from .data import CACHE_DIR, CLASSES, REPO_ROOT, load_split
from .fasttrain import TrainConfig, best_device, build_windows, feature_stats, fit, load_model, \
    recording_probs, save_model

HP_RESULTS = REPO_ROOT / "results" / "hparam"
HP_MODELS = REPO_ROOT / "models" / "hparam"
N_CONFIGS = 16
TOP_K = 3
SEEDS = (42, 1, 2)
TIME_LIMIT_S = 25 * 60  # per run in the search; a truncated run keeps its best epoch so far

SPECAUG = {  # (n_freq, max_freq, n_time, max_time)
    "none": (0, 0, 0, 0),
    "light": (1, 4, 1, 20),
    "default": (2, 8, 2, 40),
    "strong": (3, 12, 3, 60),
}

COMMON_SPACE = {
    "lr": [3e-4, 1e-3, 3e-3],
    "weight_decay": [0.0, 1e-4, 1e-3],
    "batch_size": [32, 64, 128],
    "specaug": list(SPECAUG),
    "class_weights": ["inverse", "sqrt"],
}

SPACES = {
    "cnn": {**COMMON_SPACE,
            "hidden": [32, 64, 128],
            "dropout": [0.1, 0.3, 0.5]},
    "rnn": {**COMMON_SPACE,
            "cell": ["gru", "lstm"],
            "hidden": [32, 64, 128],
            "num_layers": [1, 2],
            "bidirectional": [False, True],
            "pooling": ["last", "mean"],
            "time_pool": [1, 2, 4],          # 400, 200 or 100 steps per 4 s window
            "dropout": [0.0, 0.3]},
}

# the hyperparameters used so far: crnn_specaug (src/experiments.py) and gru_400_bi (src/rnn.py)
BASELINES = {
    "cnn": {"lr": 1e-3, "weight_decay": 1e-4, "batch_size": 64, "specaug": "default",
            "class_weights": "inverse", "hidden": 64, "dropout": 0.3},
    "rnn": {"lr": 1e-3, "weight_decay": 1e-4, "batch_size": 64, "specaug": "default",
            "class_weights": "inverse", "cell": "gru", "hidden": 64, "num_layers": 1,
            "bidirectional": True, "pooling": "last", "time_pool": 1, "dropout": 0.0},
}

MODEL_KEYS = {"cnn": ("hidden", "dropout"),
              "rnn": ("cell", "hidden", "num_layers", "bidirectional", "pooling", "time_pool", "dropout")}


def configurations(model: str) -> dict[str, dict]:
    """``baseline`` plus ``N_CONFIGS`` random draws (fixed seed, no duplicates)."""
    rng = random.Random(2026 if model == "cnn" else 2027)
    space = SPACES[model]
    out = {"baseline": dict(BASELINES[model])}
    seen = {json.dumps(out["baseline"], sort_keys=True)}
    while len(out) < N_CONFIGS + 1:
        hp = {k: rng.choice(v) for k, v in space.items()}
        key = json.dumps(hp, sort_keys=True)
        if key not in seen:
            seen.add(key)
            out[f"c{len(out):02d}"] = hp
    return out


def train_config(model: str, hp: dict) -> TrainConfig:
    n_freq, max_freq, n_time, max_time = SPECAUG[hp["specaug"]]
    kwargs = {k: hp[k] for k in MODEL_KEYS[model]}
    return TrainConfig(architecture="crnn" if model == "cnn" else "rnn", model_kwargs=kwargs,
                       lr=hp["lr"], weight_decay=hp["weight_decay"], batch_size=hp["batch_size"],
                       class_weights=hp["class_weights"], n_freq=n_freq, max_freq=max_freq,
                       n_time=n_time, max_time=max_time, epochs=30, patience=6, clip=1.0)


# ---------------------------------------------------------------------------
# Data of the fixed split
# ---------------------------------------------------------------------------

def split_windows(cfg: TrainConfig, device, parts=("train", "val")):
    split = load_split()
    labels = split.set_index("patient_id")["murmur"]
    manifest = pd.read_csv(CACHE_DIR / "manifest.csv")
    rows = {p: manifest[manifest["patient_id"].isin(split.loc[split["split"] == p, "patient_id"])]
            for p in ("train", "val", "test")}
    stats = feature_stats(rows["train"], cfg)
    windows = {p: build_windows(rows[p], cfg, stats, training=(p == "train"), device=device) for p in parts}
    return windows, stats, labels


def run_dir(model: str) -> Path:
    return HP_RESULTS / model / "runs"


def run_one(model: str, name: str, hp: dict, seed: int, windows, stats, labels, device,
            init_weights: dict | None = None, tag: str = "") -> dict:
    """Train one configuration and seed; save the run json, val probabilities and model."""
    run = f"{name}{tag}_seed{seed}"
    out = run_dir(model) / f"{run}.json"
    if out.exists():
        print(f"{model}/{run}: done before, skipped", flush=True)
        return json.loads(out.read_text())
    cfg = train_config(model, hp)
    start = time.time()
    net, _, best, hist = fit(cfg, windows["train"], windows["val"], labels, seed=seed, device=device,
                             init_weights=init_weights, time_limit_s=TIME_LIMIT_S)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out.with_suffix(".val_probs.npy"), best["rec_probs"])
    hist.to_csv(out.with_suffix(".history.csv"), index=False)
    save_model(HP_MODELS / model / f"{run}.pt", net, cfg, stats,
               {"run": run, "hp": hp, "val_wa": best["wa"], "t_present": best["t_p"],
                "t_unknown": best["t_u"], "epoch": best["epoch"]})
    row = {"model": model, "config": name, "tag": tag, "seed": seed, "hp": hp,
           "val_wa": best["wa"], "best_epoch": best["epoch"], "epochs_run": len(hist),
           "t_present": best["t_p"], "t_unknown": best["t_u"], "truncated": best["truncated"],
           "parameters": sum(p.numel() for p in net.parameters()),
           "seconds_per_epoch": round(float(hist["seconds"].mean()), 1),
           "minutes": round((time.time() - start) / 60, 1), "device": str(device)}
    out.write_text(json.dumps(row, indent=1))
    if device.type == "mps":
        torch.mps.empty_cache()
    print(f"{model}/{run}: val WA {best['wa']:.4f} at epoch {best['epoch']} "
          f"({row['minutes']} min, {row['seconds_per_epoch']} s/epoch{', truncated' if best['truncated'] else ''})",
          flush=True)
    del net
    return row


def load_runs(model: str) -> pd.DataFrame:
    rows = [json.loads(p.read_text()) for p in sorted(run_dir(model).glob("*.json"))]
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    for k in SPACES[model]:
        df[k] = df["hp"].map(lambda h, k=k: h[k])
    return df.drop(columns="hp")


def stage1_table(model: str) -> pd.DataFrame:
    df = load_runs(model)
    df = df[(df["tag"] == "") & (df["seed"] == SEEDS[0])]
    return df.sort_values("val_wa", ascending=False).reset_index(drop=True)


def stage2_table(model: str, tag: str = "") -> pd.DataFrame:
    """Mean and std over the 3 seeds of the configurations trained with all seeds."""
    df = load_runs(model)
    df = df[df["tag"] == tag]
    g = df.groupby("config")
    t = pd.DataFrame({"seeds": g["seed"].nunique(), "val_wa_mean": g["val_wa"].mean(),
                      "val_wa_std": g["val_wa"].std(ddof=1), "val_wa_seed42": g.apply(
                          lambda d: d.loc[d["seed"] == SEEDS[0], "val_wa"].max(), include_groups=False),
                      "best_epochs": g["best_epoch"].apply(list), "parameters": g["parameters"].first()})
    t = t[t["seeds"] == len(SEEDS)]
    hp = df.drop_duplicates("config").set_index("config")[list(SPACES[model])]
    return t.join(hp).sort_values(["val_wa_mean", "val_wa_std"], ascending=[False, True])


def save_tables(model: str) -> None:
    """``stage1.csv`` (one row per configuration, seed 42) and ``stage2.csv`` (3 seeds)."""
    out = HP_RESULTS / model
    stage1_table(model).drop(columns=["model", "tag"]).to_csv(out / "stage1.csv", index=False)
    t = stage2_table(model)
    if model == "rnn":
        tl = stage2_table(model, "_tl")
        tl.index = [f"{c} (pre-trained on PhysioNet 2016)" for c in tl.index]
        t = pd.concat([t, tl])
    t.to_csv(out / "stage2.csv", index_label="config")


def top_configs(model: str) -> list[str]:
    return list(stage1_table(model)["config"].head(TOP_K))


# ---------------------------------------------------------------------------
# Final model: ensemble of the 3 seeds of the chosen configuration
# ---------------------------------------------------------------------------

def choose(model: str) -> tuple[str, str]:
    """(config, tag) of the final model: best mean validation WA over 3 seeds.

    For the RNN the transfer-learning version (tag ``_tl``, ``src/transfer.py``)
    of the chosen configuration replaces it only if its mean is higher.
    """
    t = stage2_table(model)
    config = t.index[0]
    tag = ""
    if model == "rnn":
        tl = stage2_table(model, "_tl")
        if config in tl.index and tl.loc[config, "val_wa_mean"] > t.loc[config, "val_wa_mean"]:
            tag = "_tl"
    return config, tag


def cv_table(model: str) -> pd.DataFrame:
    """5-fold cross-validation WA (thresholds tuned on the other folds) of every configuration
    that has one; for the CNN, ``baseline`` is the first-protocol CRNN (``results/cv/crnn``)."""
    rows = []
    for d in sorted((REPO_ROOT / "results" / "cv").glob(f"hparam_{model}_*")):
        f = d / "summary_1seeds.json"
        if f.exists():
            rows.append({"config": d.name.split(f"hparam_{model}_", 1)[1], **_cv_row(f)})
    first = REPO_ROOT / "results" / "cv" / "crnn" / "summary_1seeds.json"
    if model == "cnn" and first.exists() and not any(r["config"] == "baseline" for r in rows):
        rows.append({"config": "baseline", **_cv_row(first)})
    if not rows:
        return pd.DataFrame(columns=["config", "cv_wa"])
    return pd.DataFrame(rows).sort_values("cv_wa", ascending=False).reset_index(drop=True)


def _cv_row(path: Path) -> dict:
    d = json.loads(path.read_text())
    return {"cv_wa": d["ens_wa_cv"], "cv_wa_tuned_on_all": d["ens_wa_tuned"],
            "cv_recall_Present": d["ens_recall_Present"], "cv_recall_Unknown": d["ens_recall_Unknown"],
            "cv_recall_Absent": d["ens_recall_Absent"]}


def first_protocol_cnn() -> dict:
    """The first final CNN (section 2: 3 CRNNs of src/experiments.py, models/final_ensemble.json)."""
    fe = json.loads((REPO_ROOT / "models" / "final_ensemble.json").read_text())
    runs = pd.read_csv(REPO_ROOT / "results" / "experiments.csv")
    r = runs.loc[runs["experiment"] == "crnn_specaug", "best_val_wa"]
    return {"model": "cnn", "config": "baseline", "source": "first_protocol", "transfer_learning": False,
            "hp": BASELINES["cnn"], "models": [f"models/{m}.pt" for m in fe["members"]],
            "t_present": fe["t_present"], "t_unknown": fe["t_unknown"], "val_wa_ensemble": fe["val_wa"],
            "val_wa_seeds": [float(r.mean()), float(r.std(ddof=1))]}


def final(model: str) -> dict:
    """Final model of ``model``. The validation choice (``choose``) is checked with 5-fold
    cross-validation when it exists for several candidates: the configuration with the
    highest cross-validation WA is kept (more patients, so less selection bias than the
    146 validation patients). If that is the configuration used before the search, the
    first final model is kept as it is."""
    split = load_split()
    labels = split.set_index("patient_id")["murmur"]
    config, tag = choose(model)
    cvt = cv_table(model)
    if len(cvt) >= 2 and not tag:
        by_cv = cvt.iloc[0]["config"]
        if by_cv != config:
            print(f"{model}: validation chose {config}, cross-validation chooses {by_cv}")
            config = by_cv
    note = ("best mean validation WA over 3 seeds among the top-" + str(TOP_K) + " stage-1 configurations"
            if len(cvt) < 2 else "highest 5-fold cross-validation WA among " + ", ".join(cvt["config"]))
    if model == "cnn" and config == "baseline":
        out = {**first_protocol_cnn(), "selection": note, "cv": cvt.to_dict("records")}
        (HP_RESULTS / model / "final.json").write_text(json.dumps(out, indent=1))
        return out
    runs = [f"{config}{tag}_seed{s}" for s in SEEDS]
    probs = np.mean([np.load(run_dir(model) / f"{r}.val_probs.npy") for r in runs], axis=0)
    manifest = pd.read_csv(CACHE_DIR / "manifest.csv")
    val = manifest[manifest["patient_id"].isin(split.loc[split["split"] == "val", "patient_id"])]
    t_p, t_u, wa = evaluate.tune_thresholds(probs, val.reset_index(drop=True)["patient_id"], labels)
    hp = json.loads((run_dir(model) / f"{runs[0]}.json").read_text())["hp"]
    out = {"model": model, "config": config, "transfer_learning": tag == "_tl", "hp": hp,
           "models": [str((HP_MODELS / model / f"{r}.pt").relative_to(REPO_ROOT)) for r in runs],
           "t_present": t_p, "t_unknown": t_u, "val_wa_ensemble": wa,
           "val_wa_seeds": stage2_table(model, tag).loc[config, ["val_wa_mean", "val_wa_std"]].tolist(),
           "selection": note + (" (transfer learning kept: higher mean than training from scratch)" if tag else ""),
           "cv": cvt.to_dict("records")}
    (HP_RESULTS / model / "final.json").write_text(json.dumps(out, indent=1))
    return out


def predict_recordings(final_model: dict, recordings: pd.DataFrame, cache_dir: Path = CACHE_DIR,
                       device=None) -> np.ndarray:
    device = device or best_device()
    if final_model.get("source") == "first_protocol":  # checkpoints of src/train.py
        from .data import WindowDataset
        from .train import load_checkpoint, recording_probabilities as rp_train

        ds = WindowDataset(recordings, cache_dir=cache_dir, stats_dir=CACHE_DIR)
        out = []
        for p in final_model["models"]:
            net, prepare, _ = load_checkpoint(REPO_ROOT / p, device=device)
            out.append(rp_train(net, ds, prepare))
        return np.mean(out, axis=0)
    probs, windows = [], None
    for p in final_model["models"]:
        net, prepare, cfg, stats, _ = load_model(REPO_ROOT / p, device)
        if windows is None:  # same statistics and windows for the 3 seeds
            windows = build_windows(recordings, cfg, stats, cache_dir=cache_dir, device=device)
        probs.append(recording_probs(net, prepare, windows))
    return np.mean(probs, axis=0)


def predict_patients(final_model: dict, recordings: pd.DataFrame, cache_dir: Path = CACHE_DIR):
    rp = predict_recordings(final_model, recordings, cache_dir)
    return evaluate.patient_predictions(rp, recordings["patient_id"].to_numpy(),
                                        t_present=final_model["t_present"], t_unknown=final_model["t_unknown"])


def test_finals(models=("cnn", "rnn")) -> pd.DataFrame:
    """Each final model on the test set (used once, thresholds fixed on validation)."""
    split = load_split()
    labels = split.set_index("patient_id")["murmur"]
    manifest = pd.read_csv(CACHE_DIR / "manifest.csv")
    test = manifest[manifest["patient_id"].isin(split.loc[split["split"] == "test", "patient_id"])]
    rows = []
    for model in models:
        fm = json.loads((HP_RESULTS / model / "final.json").read_text())
        pred = predict_patients(fm, test)
        m = evaluate.evaluate_patients(pred, labels)
        lo, hi = evaluate.bootstrap_ci(pred, labels)
        out = HP_RESULTS / model
        pred.to_csv(out / "test_predictions.csv", index=False)
        evaluate.plot_confusion_matrix(m["confusion_matrix"], out / "confusion_matrix_test.png",
                                       title=f"Test ({model.upper()}): WA {m['weighted_accuracy']:.3f}")
        serial = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in m.items()}
        (out / "test_metrics.json").write_text(json.dumps({"final_model": fm, "ci95": [lo, hi], **serial}, indent=1))
        rows.append({"model": model, "config": fm["config"], "val_wa_ensemble": fm["val_wa_ensemble"],
                     "test_wa": m["weighted_accuracy"], "ci95_low": lo, "ci95_high": hi,
                     "macro_f1": m["macro_f1"], **{f"recall_{c}": m[f"recall_{c}"] for c in CLASSES}})
        print(f"\n== {model}: {fm['config']}{' (transfer learning)' if fm['transfer_learning'] else ''}")
        print(evaluate.format_metrics(m))
        print(f"95% CI (subject bootstrap): [{lo:.3f}, {hi:.3f}]")
    table = pd.DataFrame(rows)
    table.to_csv(HP_RESULTS / "test_summary.csv", index=False)
    return table


def main():
    p = argparse.ArgumentParser(description="Hyperparameter search on the validation set.")
    p.add_argument("command", choices=["configs", "stage1", "stage2", "table", "final", "cv", "test"])
    p.add_argument("model", nargs="?", choices=["cnn", "rnn"])
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--n-workers", type=int, default=1)
    p.add_argument("--threads", type=int, default=0, help="torch CPU threads (0: default)")
    p.add_argument("--configs", nargs="+", help="only these configurations")
    p.add_argument("--reverse", action="store_true",
                   help="take the runs in reverse order (a second process on the same list; done runs are skipped)")
    p.add_argument("--group", choices=["all", "cpu", "mps", "cuda"], default="all",
                   help="only the runs whose device (job_device) is this one: one process per device "
                        "keeps a single copy of the windows in memory")
    args = p.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    if args.command == "test":
        print(test_finals((args.model,) if args.model else ("cnn", "rnn")).round(3).to_string(index=False))
        return
    model = args.model
    configs = configurations(model)
    if args.command == "configs":
        print(pd.DataFrame(configs).T.to_string())
        return
    if args.command == "table":
        print(stage1_table(model).drop(columns=["model", "tag"]).round(4).to_string())
        print(stage2_table(model).round(4).to_string())
        if model == "rnn":
            print(stage2_table(model, "_tl").round(4).to_string())
        return
    if args.command == "final":
        save_tables(model)
        print(json.dumps(final(model), indent=1))
        return
    if args.command == "cv":
        from .cv import run_cv
        config, tag = (args.configs[0], "") if args.configs else choose(model)
        if tag:
            print("note: CV of the configuration trained from scratch (no pre-training per fold)")
        run_cv(f"hparam_{model}_{config}", train_config(model, configs[config]))
        return

    if args.command == "stage1":
        jobs = [(n, SEEDS[0]) for n in configs]
    else:
        jobs = [(n, s) for n in top_configs(model) for s in SEEDS[1:]]
    if args.configs:
        jobs = [(n, s) for n, s in jobs if n in args.configs]
    if args.group != "all":
        jobs = [(n, s) for n, s in jobs if job_device(model, configs[n]).type == args.group]
    jobs = jobs[args.worker::args.n_workers]
    if args.reverse:
        jobs = jobs[::-1]
    print(f"{model} {args.command}: {len(jobs)} runs", flush=True)
    data = {}  # device -> (windows, stats, labels); the pre-processing is the same for every configuration
    for name, seed in jobs:
        if (run_dir(model) / f"{name}_seed{seed}.json").exists():
            print(f"{model}/{name}_seed{seed}: done before, skipped", flush=True)
            continue
        device = job_device(model, configs[name])
        if device.type not in data:
            data[device.type] = split_windows(train_config(model, configs[name]), device)
        try:
            run_one(model, name, configs[name], seed, *data[device.type], device)
        except RuntimeError as err:  # e.g. out of GPU memory under PYTORCH_MPS_HIGH_WATERMARK_RATIO
            print(f"{model}/{name}_seed{seed}: FAILED ({str(err).splitlines()[0][:200]})", flush=True)
            out = run_dir(model) / f"{name}_seed{seed}.json"
            out.write_text(json.dumps({"model": model, "config": name, "tag": "", "seed": seed,
                                       "hp": configs[name], "val_wa": None, "failed": str(err)[:500]}))
            if device.type == "mps":
                torch.mps.empty_cache()


def job_device(model: str, hp: dict) -> torch.device:
    """Fastest device measured on an Apple M5: the GPU (``mps``) for convolutions
    and the LSTM, the CPU for the GRU (3x slower on mps). ``ML2_DEVICE`` overrides."""
    import os

    if os.environ.get("ML2_DEVICE"):
        return torch.device(os.environ["ML2_DEVICE"])
    default = best_device()
    if default.type != "mps":
        return default
    return torch.device("cpu") if model == "rnn" and hp["cell"] == "gru" else default


if __name__ == "__main__":
    main()
