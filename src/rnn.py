"""All RNN experiments in one place (section 2.2 of the notebook).

This is the code of section 2.2 of ``notebooks/ml2_heart_murmur_final.ipynb``
moved into a module, so the recurrent models can be trained and evaluated from
the repository, the same way the CNN lives in ``src/experiments.py`` and
``src/train.py``. Definitions are unchanged from the notebook.

- ``RecurrentClassifier``: simple RNN, GRU or LSTM over the frames of a window.
- ``CRNNLSTM``: the Conv1d blocks of the 1D CNN followed by a bidirectional LSTM.
- ``PHASE1``: 6 experiments that change only the recurrent unit (RNN, GRU,
  LSTM) and the number of steps (400 of 10 ms or 200 of 20 ms).
- ``TUNING``: one change at a time to the best phase-1 experiment
  (``<base>_bi``, ``<base>_2layers``, ``<base>_mean``).
- ``CRNN_LSTM``: the CRNN of 2.1 with GRU -> LSTM (3 blocks) and with all
  4 blocks of the 1D CNN.
- ``ENSEMBLES``: the 5 ensembles of the notebook, fixed before looking at
  their results. All are compared on validation (``results/rnn/ensembles.csv``),
  but the final RNN model must be recurrent only: it is the best on validation
  among the ensembles whose members are all phase-1 / tuning runs (in
  practice the 3 seeds of the best recurrent experiment). The notebook picked
  "CRNN-LSTM + CRNN-GRU", but half of that ensemble is the final CNN model, so
  the group decided against it; it is kept as a labelled reference.

Training uses the CNN loop (``train.train``) with the CNN settings
(``experiments.COMMON``, ``experiments.SEEDS``): SpecAugment, class-weighted
cross-entropy, Adam with weight decay 1e-4, batch 64, at most 30 epochs, early
stopping with patience 6 on the patient-level validation WA, clipping 1.0.

Command line::

    python -m src.rnn --list
    python -m src.rnn train crnn_lstm_specaug              # seeds 42, 1, 2
    python -m src.rnn train gru_400 gru_400_bi --seeds 42
    python -m src.rnn train all                            # phase 1, tuning of the best, CRNN-LSTM
    python -m src.rnn ensembles                            # choose the final RNN on validation
    python -m src.rnn test                                 # read the test set once
    python -m src.rnn figures

Outputs: ``models/rnn/<run>.pt`` (weights, validation thresholds, config),
``models/rnn/final_rnn_ensemble.json`` and, in ``results/rnn/``:
``experiments.csv``, ``histories/<run>.csv``, ``ensembles.csv``,
``test_metrics.json``, ``test_predictions.csv``, ``test_per_model.csv`` and
``figures/``. Runs whose checkpoint exists are skipped (``--retrain`` to redo).

Device: ``train.get_device`` only knows cuda/cpu. Here the environment
variable ``ML2_DEVICE`` (cpu, mps, cuda) forces a device; otherwise, on a Mac
without CUDA, ``DEFAULT_DEVICE`` picks the faster one per model (LSTM and
CRNN-LSTM on MPS, GRU and simple RNN on CPU; timings in ``DEFAULT_DEVICE``).
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from torch import nn

from . import evaluate
from .experiments import COMMON, EXPERIMENTS as CNN_EXPERIMENTS, SEEDS  # CNN code: only imported
from .models import _conv1d_block, as_sequence, count_parameters
from .train import (MODELS_DIR, RESULTS_DIR, get_device, load_checkpoint, make_datasets,
                    patient_labels, record_result, recording_probabilities, save_checkpoint,
                    spec_augment, train)

RNN_MODELS_DIR = MODELS_DIR / "rnn"
RNN_RESULTS_DIR = RESULTS_DIR / "rnn"
RNN_FIGURES_DIR = RNN_RESULTS_DIR / "figures"
EXPERIMENTS_CSV = RNN_RESULTS_DIR / "experiments.csv"
FINAL_RNN = RNN_MODELS_DIR / "final_rnn_ensemble.json"


# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------

# Faster device when there is no CUDA and MPS is available, measured on an Apple M5
# (training time of one epoch, 376 batches of 64 windows):
#   crnn_lstm_specaug  cpu  96 s  mps  8 s      lstm_400  cpu 33 s  mps  11 s
#   gru_400            cpu  26 s  mps 67 s      gru_400_bi cpu 52 s mps 112 s
#   gru_200            cpu  14 s  mps 32 s      rnn_400   cpu 13 s  mps  44 s
# MPS has a fused LSTM kernel but runs GRU and simple RNN cells step by step.
DEFAULT_DEVICE = {"crnn_lstm": "mps", "lstm": "mps", "gru": "cpu", "rnn": "cpu"}


def rnn_device(architecture: str | None = None, cell: str | None = None) -> torch.device:
    """Device for an RNN model: ``ML2_DEVICE`` if set, else CUDA if available,
    else the faster of MPS/CPU for that model (``DEFAULT_DEVICE``)."""
    forced = os.environ.get("ML2_DEVICE")
    if forced:
        return torch.device(forced)
    device = get_device()
    if device.type == "cuda":
        return device
    if torch.backends.mps.is_available():
        key = "crnn_lstm" if architecture == "crnn_lstm" else cell
        return torch.device(DEFAULT_DEVICE.get(key, "cpu"))
    return device


def _record_result(row: dict, path) -> None:
    """``train.record_result`` under a file lock, so that runs trained at the
    same time (one on CPU, one on MPS) do not overwrite each other's rows."""
    try:
        import fcntl
    except ImportError:  # Windows: no lock
        record_result(row, path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        record_result(row, path)
        fcntl.flock(lock, fcntl.LOCK_UN)


# ---------------------------------------------------------------------------
# Architectures
# ---------------------------------------------------------------------------

class RecurrentClassifier(nn.Module):
    """Simple RNN, GRU or LSTM over the frames of a window.

    Args:
        cell: "rnn" (tanh), "gru" or "lstm".
        hidden: hidden size of each direction.
        num_layers: stacked recurrent layers (dropout between them).
        bidirectional: read the sequence in both directions.
        pooling: "last" (final hidden state of the last layer) or "mean"
            (mean of the outputs at every time step).
        time_pool: average groups of ``time_pool`` frames first
            (2 -> 200 steps of 20 ms instead of 400 of 10 ms).
        dropout: between stacked layers and before the linear layer.

    Parameters with the defaults (hidden 64, one layer): rnn 8,515,
    gru 25,155, lstm 33,475.
    """

    def __init__(self, cell: str = "rnn", n_features: int = 64, hidden: int = 64, num_layers: int = 1,
                 bidirectional: bool = False, pooling: str = "last", time_pool: int = 1,
                 dropout: float = 0.0, n_classes: int = 3):
        super().__init__()
        if pooling not in ("last", "mean"):
            raise ValueError(f"unknown pooling: {pooling}")
        self.cell, self.pooling, self.bidirectional = cell, pooling, bidirectional
        self.time_pool = nn.AvgPool1d(time_pool) if time_pool > 1 else nn.Identity()
        kw = dict(input_size=n_features, hidden_size=hidden, num_layers=num_layers,
                  batch_first=True, bidirectional=bidirectional,
                  dropout=dropout if num_layers > 1 else 0.0)
        if cell == "rnn":
            self.rnn = nn.RNN(nonlinearity="tanh", **kw)
        elif cell == "gru":
            self.rnn = nn.GRU(**kw)
        elif cell == "lstm":
            self.rnn = nn.LSTM(**kw)
        else:
            raise ValueError(f"unknown cell: {cell}")
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden * (2 if bidirectional else 1), n_classes)

    def forward(self, x):  # x: (batch, 64 bands, 400 frames)
        x = self.time_pool(x).transpose(1, 2)  # (batch, steps, 64): the RNN expects time in the middle
        if self.cell == "lstm":
            output, (h_n, _c_n) = self.rnn(x)  # the LSTM also returns the cell state
        else:
            output, h_n = self.rnn(x)  # output: (batch, steps, hidden * dirs); h_n: (layers * dirs, batch, hidden)
        if self.pooling == "mean":
            z = output.mean(dim=1)
        elif self.bidirectional:  # last layer, forward and backward directions
            z = torch.cat([h_n[-2], h_n[-1]], dim=1)
        else:
            z = h_n[-1]
        return self.fc(self.drop(z))


class CRNNLSTM(nn.Module):
    """Conv1d blocks of the 1D CNN, then a bidirectional LSTM.

    ``n_blocks=3``: 64, 128, 128 filters, time 400 -> 50 steps of 80 ms (the
    same CNN as ``models.CRNN``). ``n_blocks=4``: the 4 blocks of
    ``models.CNN1D`` (64, 128, 128, 256 filters), 25 steps of 160 ms.
    The final state of each direction goes to dropout and a linear layer.
    """

    FILTERS = (64, 128, 128, 256)

    def __init__(self, n_bands: int = 64, n_classes: int = 3, hidden: int = 64, n_blocks: int = 3,
                 dropout: float = 0.3):
        super().__init__()
        if not 1 <= n_blocks <= 4:
            raise ValueError("n_blocks must be between 1 and 4")
        channels = (n_bands,) + self.FILTERS[:n_blocks]
        self.cnn = nn.Sequential(*[_conv1d_block(a, b) for a, b in zip(channels[:-1], channels[1:])])
        self.lstm = nn.LSTM(input_size=channels[-1], hidden_size=hidden, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(2 * hidden, n_classes)

    def forward(self, x):  # x: (batch, 64 bands, 400 frames)
        x = self.cnn(x).transpose(1, 2)  # (batch, steps, filters)
        _, (h, _c) = self.lstm(x)  # h: (2 directions, batch, hidden)
        x = torch.cat([h[0], h[1]], dim=1)
        return self.classifier(self.dropout(x))


RNN_ARCHITECTURES = {
    "recurrent": RecurrentClassifier,
    "crnn_lstm": CRNNLSTM,
}


def build_rnn_model(name: str, **kwargs):
    """Return (model, prepare) for an architecture in ``RNN_ARCHITECTURES``.

    ``prepare`` is ``models.as_sequence`` (the window is passed unchanged).
    """
    if name not in RNN_ARCHITECTURES:
        raise ValueError(f"unknown architecture {name!r}; choose from {list(RNN_ARCHITECTURES)}")
    return RNN_ARCHITECTURES[name](**kwargs), as_sequence


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------

def _recurrent(cell: str, time_pool: int, description: str) -> dict:
    return {"architecture": "recurrent", "model_kwargs": {"cell": cell, "time_pool": time_pool},
            "augment": True, "lr": 1e-3, "clip": 1.0, "group": "phase1", "description": description}


PHASE1 = {
    "rnn_400": _recurrent("rnn", 1, "simple RNN (tanh), 400 steps of 10 ms"),
    "rnn_200": _recurrent("rnn", 2, "simple RNN (tanh), 200 steps of 20 ms"),
    "gru_400": _recurrent("gru", 1, "GRU, 400 steps"),
    "gru_200": _recurrent("gru", 2, "GRU, 200 steps"),
    "lstm_400": _recurrent("lstm", 1, "LSTM, 400 steps"),
    "lstm_200": _recurrent("lstm", 2, "LSTM, 200 steps"),
}

# suffix -> (changes to the base model_kwargs, description)
TUNING = {
    "bi": ({"bidirectional": True}, "bidirectional"),
    "2layers": ({"num_layers": 2, "dropout": 0.3}, "2 stacked layers, dropout 0.3"),
    "mean": ({"pooling": "mean"}, "mean of all hidden states instead of the last one"),
}

CRNN_LSTM = {
    "crnn_lstm_specaug": {
        "architecture": "crnn_lstm", "model_kwargs": {"n_blocks": 3}, "augment": True, "lr": 1e-3,
        "clip": 1.0, "group": "crnn_lstm",
        "description": "CRNN-LSTM: 3 Conv1d blocks of the 1D CNN + bidirectional LSTM",
    },
    "crnn_lstm4_specaug": {
        "architecture": "crnn_lstm", "model_kwargs": {"n_blocks": 4}, "augment": True, "lr": 1e-3,
        "clip": 1.0, "group": "crnn_lstm",
        "description": "CRNN-LSTM: the 4 Conv1d blocks of the 1D CNN + bidirectional LSTM",
    },
}

# ensemble name -> experiments whose 3 seeds are averaged.
# "BEST_RNN" is the recurrent experiment (phase 1 or tuning) with the best mean validation WA;
# "crnn_specaug" is the CRNN-GRU of the CNN experiments (checkpoints in models/, only read).
# Only the ensembles made of phase-1 / tuning runs ("recurrent only") can be the final RNN model.
ENSEMBLES = {
    "3 best RNN": ["BEST_RNN"],
    "3 CRNN-LSTM": ["crnn_lstm_specaug"],
    "3 CRNN-LSTM (4 blocks)": ["crnn_lstm4_specaug"],
    "CRNN-LSTM + CRNN-GRU": ["crnn_lstm_specaug", "crnn_specaug"],
    "CRNN-LSTM + best RNN": ["crnn_lstm_specaug", "BEST_RNN"],
}


def experiment_config(name: str) -> dict:
    """Configuration of a phase-1, tuning (``<base>_<suffix>``) or CRNN-LSTM experiment."""
    if name in PHASE1:
        return PHASE1[name]
    if name in CRNN_LSTM:
        return CRNN_LSTM[name]
    base, _, suffix = name.rpartition("_")
    if base in PHASE1 and suffix in TUNING:
        changes, what = TUNING[suffix]
        cfg = dict(PHASE1[base])
        cfg["model_kwargs"] = {**cfg["model_kwargs"], **changes}
        cfg["group"] = "tuning"
        cfg["description"] = f"{PHASE1[base]['description']}, {what}"
        return cfg
    raise KeyError(f"unknown RNN experiment {name!r}")


def all_experiment_names(base: str | None = None) -> list[str]:
    tuning = [f"{base}_{s}" for s in TUNING] if base else []
    return list(PHASE1) + tuning + list(CRNN_LSTM)


# the final model chosen in the notebook, reported on the test set only as a reference
NOTEBOOK_FINAL = "CRNN-LSTM + CRNN-GRU"


def is_recurrent_only(members) -> bool:
    """True if every member is a phase-1 or tuning run (no convolutional layers)."""
    for run in members:
        experiment = run.rsplit("_seed", 1)[0]
        try:
            if experiment_config(experiment)["group"] not in ("phase1", "tuning"):
                return False
        except KeyError:  # a CNN experiment
            return False
    return True


def checkpoint_path(run: str):
    """``models/rnn/<run>.pt`` for an RNN run, ``models/<run>.pt`` for a CNN run."""
    experiment = run.rsplit("_seed", 1)[0]
    return (MODELS_DIR if experiment in CNN_EXPERIMENTS else RNN_MODELS_DIR) / f"{run}.pt"


def run_experiment(name: str, seed: int, train_ds=None, val_ds=None, device=None,
                   epochs: int | None = None, retrain: bool = False, verbose: bool = True):
    """Train experiment ``name`` with one seed, save the model and record the result.

    Skips the run if its checkpoint exists, unless ``retrain``. ``epochs``
    overrides the maximum number of epochs (only for quick tests).
    Returns (model, best, history), or None when skipped.
    """
    run = f"{name}_seed{seed}"
    path = RNN_MODELS_DIR / f"{run}.pt"
    if path.exists() and not retrain:
        if verbose:
            print(f"{run}: already trained ({path.name}), skipped")
        return None

    exp = experiment_config(name)
    if train_ds is None or val_ds is None:
        train_ds, val_ds = make_datasets("train", "val")
    common = {**COMMON, **({"epochs": epochs} if epochs else {})}
    device = device or rnn_device(exp["architecture"], exp["model_kwargs"].get("cell"))

    torch.manual_seed(seed)
    np.random.seed(seed)
    kwargs = dict(exp["model_kwargs"])
    if exp["architecture"] == "recurrent":
        kwargs["n_features"] = train_ds.n_features
    model, prepare = build_rnn_model(exp["architecture"], **kwargs)
    if verbose:
        print(f"\n===== {run}: {exp['description']} ({count_parameters(model):,} parameters, "
              f"device {device})", flush=True)
    model, best, history = train(
        model, prepare, train_ds, val_ds,
        augment=spec_augment if exp["augment"] else None,
        lr=exp["lr"], clip=exp.get("clip"), device=device, verbose=verbose, **common)

    config = {"experiment": name, "seed": seed, "architecture": exp["architecture"],
              "model_kwargs": kwargs, "augment": exp["augment"], "lr": exp["lr"],
              "clip": exp.get("clip"), **common}
    save_checkpoint(path, model, best, config)
    (RNN_RESULTS_DIR / "histories").mkdir(parents=True, exist_ok=True)
    history.to_csv(RNN_RESULTS_DIR / "histories" / f"{run}.csv", index=False)
    mk = exp["model_kwargs"]
    _record_result({
        "experiment": name, "seed": seed, "group": exp["group"], "description": exp["description"],
        "architecture": exp["architecture"], "cell": mk.get("cell", "lstm"),
        "steps": 400 // mk.get("time_pool", 1) if exp["architecture"] == "recurrent" else 400 // 2 ** mk["n_blocks"],
        "bidirectional": mk.get("bidirectional", exp["architecture"] == "crnn_lstm"),
        "layers": mk.get("num_layers", 1), "pooling": mk.get("pooling", "last"),
        "augment": exp["augment"], "lr": exp["lr"], "clip": exp.get("clip"),
        "parameters": count_parameters(model),
        "best_val_wa": best["wa"], "best_epoch": best["epoch"],
        "t_present": best["t_p"], "t_unknown": best["t_u"],
        "seconds_per_epoch": round(history["seconds"].mean(), 1),
        "device": str(device),
    }, EXPERIMENTS_CSV)
    if verbose:
        print(f"{run}: best val WA {best['wa']:.4f} at epoch {best['epoch']}", flush=True)
    return model, best, history


def load_runs(path=EXPERIMENTS_CSV) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: train first (python -m src.rnn train ...)")
    return pd.read_csv(path)


def summary(runs: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per experiment: mean and std of the best validation WA over the seeds.

    Sorted by mean (best first); equal means (the WA takes few distinct values,
    so ties happen) are broken by the smaller std over seeds.
    """
    runs = load_runs() if runs is None else runs
    table = (runs.groupby("experiment", sort=False)
             .agg(group=("group", "first"), description=("description", "first"),
                  parameters=("parameters", "first"), seeds=("seed", "count"),
                  val_wa_mean=("best_val_wa", "mean"), val_wa_std=("best_val_wa", "std"),
                  best_epochs=("best_epoch", list), seconds_per_epoch=("seconds_per_epoch", "mean")))
    order = (table.assign(_mean=table["val_wa_mean"].round(10))
             .sort_values(["_mean", "val_wa_std"], ascending=[False, True], kind="stable").index)
    return table.loc[order]


def best_experiment(groups=("phase1",), runs: pd.DataFrame | None = None) -> str:
    """Experiment of the given groups with the highest mean validation WA."""
    table = summary(runs)
    table = table[table["group"].isin(groups)]
    if table.empty:
        raise ValueError(f"no trained experiment in groups {groups}")
    return table.index[0]


# ---------------------------------------------------------------------------
# Loading saved models, ensembles and test set
# ---------------------------------------------------------------------------

def load_any_checkpoint(run: str, device=None):
    """(model, prepare, checkpoint) of an RNN run or of a CNN run in ``models/``."""
    path = checkpoint_path(run)
    if path.parent == MODELS_DIR:
        return load_checkpoint(path, device=device)  # CNN code, only read
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    config = ckpt["config"]
    device = device or rnn_device(config["architecture"], config.get("model_kwargs", {}).get("cell"))
    model, prepare = build_rnn_model(config["architecture"], **config.get("model_kwargs", {}))
    model.load_state_dict(ckpt["weights"])
    return model.to(device).eval(), prepare, ckpt


def run_names(experiments, seeds=SEEDS) -> list[str]:
    return [f"{e}_seed{s}" for e in experiments for s in seeds]


def member_probabilities(runs, dataset, device=None) -> dict[str, np.ndarray]:
    out = {}
    for run in runs:
        model, prepare, _ = load_any_checkpoint(run, device)
        out[run] = recording_probabilities(model, dataset, prepare)
    return out


def resolve_ensembles(runs: pd.DataFrame | None = None) -> dict[str, list[str]]:
    """``ENSEMBLES`` with BEST_RNN replaced and only the ensembles whose checkpoints all exist."""
    try:
        best_rnn = best_experiment(("phase1", "tuning"), runs)
    except ValueError:  # no phase-1 or tuning run trained yet: the BEST_RNN ensembles are skipped
        best_rnn = None
    out = {}
    for name, exps in ENSEMBLES.items():
        if best_rnn is None and "BEST_RNN" in exps:
            print(f"ensemble {name!r} skipped, no recurrent (phase 1 / tuning) experiment trained")
            continue
        exps = [best_rnn if e == "BEST_RNN" else e for e in exps]
        members = run_names(dict.fromkeys(exps))
        missing = [m for m in members if not checkpoint_path(m).exists()]
        if missing:
            print(f"ensemble {name!r} skipped, missing: {missing}")
            continue
        out[name.replace("best RNN", f"best RNN ({best_rnn})")] = members
    return out


def compare_ensembles(val_ds, device=None) -> pd.DataFrame:
    """Validation WA of every available ensemble, thresholds tuned on validation.

    Saves ``results/rnn/ensembles.csv`` (all ensembles, with a
    ``recurrent_only`` column and the members) and, as the final RNN model in
    ``models/rnn/final_rnn_ensemble.json``, the best recurrent-only ensemble.
    """
    labels = patient_labels()
    ensembles = resolve_ensembles()
    if not ensembles:
        raise RuntimeError("no ensemble has all its checkpoints: train the experiments first")
    probs = member_probabilities(sorted({m for ms in ensembles.values() for m in ms}), val_ds, device)
    rows = []
    for name, members in ensembles.items():
        mean = np.mean([probs[m] for m in members], axis=0)
        t_p, t_u, wa = evaluate.tune_thresholds(mean, val_ds.recordings["patient_id"], labels)
        rows.append({"ensemble": name, "models": len(members), "val_wa": round(wa, 4),
                     "t_present": t_p, "t_unknown": t_u, "recurrent_only": is_recurrent_only(members),
                     "members": members})
    table = pd.DataFrame(rows).sort_values("val_wa", ascending=False).reset_index(drop=True)
    candidates = table[table["recurrent_only"]]
    if candidates.empty:
        raise RuntimeError("no recurrent-only ensemble available: train the phase-1 / tuning experiments first")
    best = candidates.iloc[0]
    table["final"] = table.index == best.name
    RNN_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    table.assign(members=table["members"].map(" ".join)).to_csv(RNN_RESULTS_DIR / "ensembles.csv", index=False)
    FINAL_RNN.parent.mkdir(parents=True, exist_ok=True)
    FINAL_RNN.write_text(json.dumps({
        "ensemble": best["ensemble"], "members": list(best["members"]),
        "t_present": float(best["t_present"]), "t_unknown": float(best["t_unknown"]),
        "val_wa": float(best["val_wa"]),
        "selection": "best validation WA among the recurrent-only ensembles of results/rnn/ensembles.csv"},
        indent=2))
    return table


def evaluate_on_test(test_ds, device=None) -> dict:
    """Test metrics of the final RNN ensemble, plus, for reference only, each
    RNN run on its own and the other ensembles of ``results/rnn/ensembles.csv``
    (with their validation thresholds; nothing is chosen from these).

    Use once, after every choice has been made on validation. Writes
    ``results/rnn/test_metrics.json``, ``test_predictions.csv``,
    ``test_per_model.csv``, ``test_ensembles.csv`` and
    ``figures/confusion_matrix_test.png``.
    """
    if not FINAL_RNN.exists():
        raise FileNotFoundError(f"{FINAL_RNN} not found: run python -m src.rnn ensembles first")
    labels = patient_labels()
    final = json.loads(FINAL_RNN.read_text())
    patients = test_ds.recordings["patient_id"]
    ens_path = RNN_RESULTS_DIR / "ensembles.csv"
    ensembles = pd.read_csv(ens_path) if ens_path.exists() else pd.DataFrame()
    ens_members = {row.ensemble: row.members.split() for row in ensembles.itertuples()}

    singles = sorted(p.stem for p in RNN_MODELS_DIR.glob("*_seed*.pt"))
    all_members = set(singles) | set(final["members"]) | {m for ms in ens_members.values() for m in ms}
    probs = member_probabilities(sorted(all_members), test_ds, device)
    rows = []
    for run in singles:
        ckpt = torch.load(RNN_MODELS_DIR / f"{run}.pt", map_location="cpu", weights_only=False)
        pred = evaluate.patient_predictions(probs[run], patients,
                                            t_present=ckpt["t_present"], t_unknown=ckpt["t_unknown"])
        m = evaluate.evaluate_patients(pred, labels)
        experiment, seed = run.rsplit("_seed", 1)
        rows.append({"experiment": experiment, "seed": int(seed), "val_wa": ckpt["val_wa"],
                     "test_wa": m["weighted_accuracy"], "test_macro_f1": m["macro_f1"]})
    per_model = pd.DataFrame(rows)

    ens_rows = []
    for row in ensembles.itertuples():
        mean = np.mean([probs[m] for m in ens_members[row.ensemble]], axis=0)
        pred = evaluate.patient_predictions(mean, patients, t_present=row.t_present, t_unknown=row.t_unknown)
        m = evaluate.evaluate_patients(pred, labels)
        ens_rows.append({"ensemble": row.ensemble, "recurrent_only": row.recurrent_only,
                         "final": row.ensemble == final["ensemble"],
                         "notebook_final": row.ensemble == NOTEBOOK_FINAL,
                         "val_wa": row.val_wa, "t_present": row.t_present, "t_unknown": row.t_unknown,
                         "test_wa": m["weighted_accuracy"], "test_macro_f1": m["macro_f1"],
                         "confusion_matrix": m["confusion_matrix"].tolist()})
    test_ensembles = pd.DataFrame(ens_rows)

    mean = np.mean([probs[m] for m in final["members"]], axis=0)
    predictions = evaluate.patient_predictions(mean, patients, t_present=final["t_present"],
                                               t_unknown=final["t_unknown"])
    metrics = evaluate.evaluate_patients(predictions, labels)
    y_test = labels.loc[patients.unique()].to_numpy()
    always_present = evaluate.weighted_accuracy(y_test, np.full(len(y_test), "Present"))

    RNN_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(RNN_RESULTS_DIR / "test_predictions.csv", index=False)
    per_model.to_csv(RNN_RESULTS_DIR / "test_per_model.csv", index=False)
    test_ensembles.to_csv(RNN_RESULTS_DIR / "test_ensembles.csv", index=False)
    serializable = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in metrics.items()}
    reference = test_ensembles[test_ensembles["notebook_final"]] if len(test_ensembles) else test_ensembles
    notebook_final = (reference.iloc[0][["ensemble", "val_wa", "t_present", "t_unknown", "test_wa",
                                         "test_macro_f1", "confusion_matrix"]].to_dict()
                      if len(reference) else None)
    (RNN_RESULTS_DIR / "test_metrics.json").write_text(json.dumps(
        {"final_model": final, "always_present_wa": always_present, **serializable,
         "reference_notebook_final": notebook_final}, indent=2, default=float))
    evaluate.plot_confusion_matrix(
        metrics["confusion_matrix"], RNN_FIGURES_DIR / "confusion_matrix_test.png",
        title=f"Test WA {metrics['weighted_accuracy']:.3f}\n{final['ensemble']}")
    return {"final": final, "metrics": metrics, "per_model": per_model, "always_present": always_present,
            "predictions": predictions, "ensembles": test_ensembles}


def print_report(result: dict) -> None:
    final, metrics = result["final"], result["metrics"]
    print(f"FINAL RNN MODEL: ensemble {final['ensemble']} "
          f"(thresholds {final['t_present']}, {final['t_unknown']}), validation WA {final['val_wa']:.3f}")
    print(evaluate.format_metrics(metrics))
    print("Precision: " + "  ".join(f"{c} {metrics[f'precision_{c}']:.2f}"
                                    for c in ("Present", "Unknown", "Absent")))
    print(f"\nreference 'always Present' on test: {result['always_present']:.3f}")
    cnn_metrics = RESULTS_DIR / "test_metrics.json"
    if cnn_metrics.exists():
        cnn = json.loads(cnn_metrics.read_text())
        print(f"reference final CNN model ({cnn['final_model']['ensemble']}) on test: "
              f"{cnn['weighted_accuracy']:.3f}")
    ens = result.get("ensembles")
    if ens is not None and len(ens):
        print("\nAll ensembles (reference only; the final model was chosen on validation among the "
              "recurrent-only ones):")
        print(ens[["ensemble", "recurrent_only", "final", "notebook_final", "val_wa", "t_present",
                   "t_unknown", "test_wa", "test_macro_f1"]].round(3).to_string(index=False))
    if len(result["per_model"]):
        print("\nEach RNN model on its own (mean and std over seeds):")
        print(result["per_model"].groupby("experiment")[["val_wa", "test_wa", "test_macro_f1"]]
              .agg(["mean", "std"]).round(3))


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

GROUP_COLORS = {"phase1": "#8a8a8a", "tuning": "#2a78d6", "crnn_lstm": "#d6452f"}


def plot_rnn_results(runs: pd.DataFrame | None = None, ensembles: pd.DataFrame | None = None,
                     path=None, show_cnn: bool = True):
    """Validation WA: every RNN experiment (mean of the seeds, error bar = std),
    the RNN ensembles and, for reference, the CNN experiments read from
    ``results/experiments.csv``."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    table = summary(runs).iloc[::-1]
    names = list(table.index)
    values = list(table["val_wa_mean"])
    errors = list(table["val_wa_std"].fillna(0))
    colors = [GROUP_COLORS[g] for g in table["group"]]
    if ensembles is not None and len(ensembles):
        for row in ensembles.iloc[::-1].itertuples():
            names.append(f"Ensemble: {row.ensemble}")
            values.append(row.val_wa)
            errors.append(0)
            colors.append("#eb6834")
    if show_cnn and (RESULTS_DIR / "experiments.csv").exists():
        cnn = pd.read_csv(RESULTS_DIR / "experiments.csv")
        ref = cnn[cnn["experiment"].isin(["crnn_specaug", "cnn1d_specaug"])]
        ref = ref.groupby("experiment")["best_val_wa"].agg(["mean", "std"])
        for exp, row in ref.iterrows():
            names.append(f"CNN reference: {exp}")
            values.append(row["mean"])
            errors.append(row["std"])
            colors.append("#c9c9c9")

    fig, ax = plt.subplots(figsize=(10, 0.42 * len(names) + 1.5))
    bars = ax.barh(names, values, xerr=errors, color=colors, height=0.65, capsize=3)
    ax.bar_label(bars, fmt="%.3f", padding=6, fontsize=10)
    ax.axvline(0.493, color="gray", ls="--", lw=1)
    ax.set_xlim(0, max(0.95, max(values) + 0.1))
    ax.set_xlabel("weighted accuracy (validation), mean of 3 seeds; dashed line: always Present (0.493)")
    ax.set_title("RNN validation results", loc="left", fontsize=13, fontweight="bold", pad=40)
    ax.legend(handles=[Patch(color=GROUP_COLORS["phase1"], label="RNN / GRU / LSTM"),
                       Patch(color=GROUP_COLORS["tuning"], label="tuning of the best"),
                       Patch(color=GROUP_COLORS["crnn_lstm"], label="CRNN-LSTM"),
                       Patch(color="#eb6834", label="ensemble"),
                       Patch(color="#c9c9c9", label="CNN (reference)")],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200)
    return fig


def plot_run(run: str, title: str | None = None, path=None):
    """Training loss and validation WA per epoch of one saved RNN run."""
    from .plots import plot_training

    runs = load_runs()
    experiment, seed = run.rsplit("_seed", 1)
    row = runs[(runs["experiment"] == experiment) & (runs["seed"] == int(seed))].iloc[0]
    history = pd.read_csv(RNN_RESULTS_DIR / "histories" / f"{run}.csv")
    return plot_training(history, row["best_epoch"], title or f"{row['description']}, seed {seed}", path)


def make_figures() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ens_path = RNN_RESULTS_DIR / "ensembles.csv"
    ensembles = pd.read_csv(ens_path) if ens_path.exists() else None
    plt.close(plot_rnn_results(ensembles=ensembles, path=RNN_FIGURES_DIR / "validation_results.png"))
    n = 0
    for row in load_runs().itertuples():
        run = f"{row.experiment}_seed{row.seed}"
        if (RNN_RESULTS_DIR / "histories" / f"{run}.csv").exists():
            plt.close(plot_run(run, path=RNN_FIGURES_DIR / "training" / f"{run}.png"))
            n += 1
    print(f"figures written to {RNN_FIGURES_DIR} ({n} training curves)")


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def _train_command(args, parser) -> None:
    names = args.experiments
    if not names:
        parser.error("train needs experiment names or 'all'")
    if names != ["all"]:
        for n in names:
            try:
                experiment_config(n)
            except KeyError as err:
                parser.error(str(err))
    train_ds, val_ds = make_datasets("train", "val")

    def run_all(experiments):
        for name in experiments:
            for seed in args.seeds:
                run_experiment(name, seed, train_ds, val_ds, epochs=args.epochs, retrain=args.retrain)

    if names == ["all"]:  # the order of the notebook: phase 1, tuning of its best, CRNN-LSTM
        run_all(PHASE1)
        best_phase1 = best_experiment(("phase1",))
        print(f"best of phase 1: {best_phase1}")
        run_all([f"{best_phase1}_{s}" for s in TUNING])
        run_all(CRNN_LSTM)
    else:
        run_all(names)
    print(summary().round(3).to_string())


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate the RNN experiments.")
    parser.add_argument("command", nargs="?", choices=["train", "ensembles", "test", "figures"])
    parser.add_argument("experiments", nargs="*",
                        help="for train: names (PHASE1, CRNN_LSTM or <phase1>_<tuning suffix>), or 'all'")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--epochs", type=int, default=None, help="max epochs (only for quick tests)")
    parser.add_argument("--retrain", action="store_true", help="train again runs already saved")
    parser.add_argument("--list", action="store_true", help="list the experiments and exit")
    args = parser.parse_args()

    if args.list or args.command is None:
        for name in list(PHASE1) + [f"<base>_{s}" for s in TUNING] + list(CRNN_LSTM):
            desc = experiment_config(name)["description"] if not name.startswith("<") else TUNING[name[7:]][1]
            print(f"{name:22s} {desc}")
        return

    if args.command == "train":
        _train_command(args, parser)
    elif args.command == "ensembles":
        val_ds = make_datasets("val")
        print(compare_ensembles(val_ds).drop(columns="members").to_string())
        print(f"final RNN model written to {FINAL_RNN}")
    elif args.command == "test":
        test_ds = make_datasets("test")
        print_report(evaluate_on_test(test_ds))
        make_figures()
    elif args.command == "figures":
        make_figures()


if __name__ == "__main__":
    main()
