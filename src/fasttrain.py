"""Fast training with the windows held in (GPU) memory, used by the
cross-validation experiments (``src/cv.py``).

``src/train.py`` reads one window at a time through a ``DataLoader``; that is
fine on a CUDA GPU but slow on a laptop. Here every window of a subset is cut
once, standardized and stacked into one tensor on the device, and batches are
taken by index. On an Apple M-series GPU (``mps``) a CRNN epoch drops from
about 85 s (CPU, DataLoader) to about 12 s.

The pipeline is the same as ``WindowDataset`` (``build_windows`` reproduces
its windows exactly when given the same statistics), with two differences:

- the per-row normalization statistics are passed explicitly, so each
  cross-validation fold uses the statistics of its own training patients;
- training options that ``src/train.py`` does not have: learning-rate
  scheduler, label smoothing, class-weight variants, patient-level labels and
  validation loss in the history.

Typical use::

    cfg = TrainConfig(architecture="crnn")
    stats = feature_stats(train_rows, cfg)
    tr = build_windows(train_rows, cfg, stats, training=True)
    va = build_windows(val_rows, cfg, stats)
    model, best, history = fit(cfg, tr, va, patient_labels)
"""

from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from . import evaluate
from .data import CACHE_DIR, CLASS_TO_IDX, window_starts
from .features import BAND, FRAMES_PER_SECOND, compute_feature, n_features, variant_name
from .models import build_model


def make_model(cfg: "TrainConfig"):
    """Model and prepare function of ``cfg``; the input rows follow the feature
    (64 for log-mel, 40 for MFCC)."""
    kwargs = dict(cfg.model_kwargs)
    if cfg.architecture in ("cnn1d", "crnn", "rnn"):
        kwargs.setdefault("n_bands", n_features(cfg.feature))
    return build_model(cfg.architecture, **kwargs)


def best_device() -> torch.device:
    """CUDA if available, then Apple ``mps``, else CPU.

    The environment variable ``ML2_DEVICE`` (e.g. ``cpu``) overrides the
    choice: on Apple GPUs the GRU and vanilla RNN layers are slower than on
    the CPU, while convolutions and the LSTM are much faster.
    """
    import os

    if os.environ.get("ML2_DEVICE"):
        return torch.device(os.environ["ML2_DEVICE"])
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass
class TrainConfig:
    """Everything that defines one training run (stored in the checkpoints)."""
    architecture: str = "crnn"
    model_kwargs: dict = field(default_factory=dict)
    # pre-processing
    feature: str = "logmel"          # "logmel" or "mfcc"
    band: tuple = BAND               # cached band-pass variant
    window_s: float = 4.0
    hop_s: float = 2.0
    trim_to_annotation: bool = False  # training windows only
    label_mode: str = "recording"    # "recording" (Murmur locations) or "patient"
    # optimization
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 64
    epochs: int = 30
    patience: int = 6
    clip: float | None = 1.0
    scheduler: str = "none"          # "none", "cosine", "plateau"
    label_smoothing: float = 0.0
    class_weights: str = "inverse"   # "inverse", "sqrt", "none"
    # augmentation (SpecAugment); n_freq = n_time = 0 disables it
    n_freq: int = 2
    max_freq: int = 8
    n_time: int = 2
    max_time: int = 40
    # early-stopping criterion on validation: "wa" (tuned WA, as src/train.py) or "loss"
    select: str = "wa"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["band"] = list(d["band"])
        return d


# ---------------------------------------------------------------------------
# Windows in memory
# ---------------------------------------------------------------------------

def _load_spec(rec_id: str, cfg: TrainConfig, cache_dir: Path) -> np.ndarray:
    path = Path(cache_dir) / variant_name(cfg.band) / "logmel" / f"{rec_id}.npy"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run python -m src.preprocess "
                                f"--band {cfg.band[0]:g} {cfg.band[1]:g}")
    return compute_feature(np.load(path), cfg.feature)


def feature_stats(recordings: pd.DataFrame, cfg: TrainConfig,
                  cache_dir: Path = CACHE_DIR) -> tuple[np.ndarray, np.ndarray]:
    """Per-row mean/std over every frame of ``recordings`` (as ``preprocess.train_stats``)."""
    total = total_sq = None
    n = 0
    for rec_id in recordings["recording_id"]:
        x = _load_spec(rec_id, cfg, cache_dir).astype(np.float64)
        if total is None:
            total, total_sq = np.zeros(len(x)), np.zeros(len(x))
        total += x.sum(axis=1)
        total_sq += (x ** 2).sum(axis=1)
        n += x.shape[1]
    mean = total / n
    std = np.sqrt(np.maximum(total_sq / n - mean ** 2, 1e-12))
    return mean.astype(np.float32), std.astype(np.float32)


def build_windows(recordings: pd.DataFrame, cfg: TrainConfig, stats, training: bool = False,
                  cache_dir: Path = CACHE_DIR, device=None) -> dict:
    """Cut, standardize and stack every window of ``recordings``.

    Returns a dict with ``x`` (float16 tensor (n, rows, frames) on ``device``),
    ``y`` (window labels, -1 without labels), ``rec`` (recording index of each
    window, numpy) and ``recordings`` (the rows, index reset). Trimming to the
    annotated part is applied only when ``training`` is True.
    """
    device = device or best_device()
    recordings = recordings.reset_index(drop=True)
    mean, std = (np.asarray(s, dtype=np.float32)[:, None] for s in stats)
    win = int(round(cfg.window_s * FRAMES_PER_SECOND))
    hop = int(round(cfg.hop_s * FRAMES_PER_SECOND))
    label_col = "label" if cfg.label_mode == "recording" else "murmur"
    has_labels = label_col in recordings.columns
    xs, ys, recs = [], [], []
    for i, rec in recordings.iterrows():
        spec = _load_spec(rec["recording_id"], cfg, cache_dir).astype(np.float32)
        if training and cfg.trim_to_annotation and not np.isnan(rec.get("ann_start_s", np.nan)):
            a = int(rec["ann_start_s"] * FRAMES_PER_SECOND)
            b = int(np.ceil(rec["ann_end_s"] * FRAMES_PER_SECOND))
            if b - a >= win:
                spec = spec[:, a:b]
        spec = (spec - mean) / std
        if spec.shape[1] < win:
            spec = np.pad(spec, ((0, 0), (0, win - spec.shape[1])))
        starts = window_starts(spec.shape[1], win, hop)
        xs.append(np.stack([spec[:, s:s + win] for s in starts]).astype(np.float16))
        label = CLASS_TO_IDX[rec[label_col]] if has_labels else -1
        ys.extend([label] * len(starts))
        recs.extend([i] * len(starts))
    return {"x": torch.from_numpy(np.concatenate(xs)).to(device),
            "y": torch.tensor(ys, dtype=torch.long, device=device),
            "rec": np.array(recs), "recordings": recordings}


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def spec_augment(x: torch.Tensor, cfg: TrainConfig) -> torch.Tensor:
    """Frequency and time masks (same as ``train.spec_augment``), parameters from ``cfg``."""
    n, F, T = x.shape
    dev = x.device
    for n_masks, max_w, size, axis in ((cfg.n_freq, cfg.max_freq, F, 1), (cfg.n_time, cfg.max_time, T, 2)):
        for _ in range(n_masks):
            width = torch.randint(0, max_w + 1, (n, 1), device=dev)
            start = (torch.rand(n, 1, device=dev) * (size - width + 1)).long()
            pos = torch.arange(size, device=dev).unsqueeze(0)
            mask = (pos >= start) & (pos < start + width)
            x = x.masked_fill(mask[:, :, None] if axis == 1 else mask[:, None, :], 0.0)
    return x


def _class_weights(y: torch.Tensor, mode: str) -> torch.Tensor:
    counts = torch.bincount(y, minlength=3).float().clamp(min=1)
    if mode == "inverse":
        w = len(y) / (3 * counts)
    elif mode == "sqrt":
        w = (len(y) / (3 * counts)).sqrt()
    elif mode == "none":
        w = torch.ones(3, device=y.device)
    else:
        raise ValueError(f"unknown class_weights {mode!r}")
    return w


@torch.no_grad()
def recording_probs(model, prepare, windows: dict, batch_size: int = 512) -> np.ndarray:
    """(n_recordings, 3) mean window softmax of each recording."""
    model.eval()
    out = []
    for i in range(0, len(windows["x"]), batch_size):
        out.append(torch.softmax(model(prepare(windows["x"][i:i + batch_size].float())), 1).cpu())
    probs = torch.cat(out).numpy().astype(np.float64)
    return evaluate.recording_probabilities(probs, windows["rec"], len(windows["recordings"]))


@torch.no_grad()
def _val_loss(model, prepare, windows: dict, loss_fn, batch_size: int = 512) -> float:
    model.eval()
    total = 0.0
    for i in range(0, len(windows["x"]), batch_size):
        xb, yb = windows["x"][i:i + batch_size].float(), windows["y"][i:i + batch_size]
        total += loss_fn(model(prepare(xb)), yb).item() * len(yb)
    return total / len(windows["x"])


def fit(cfg: TrainConfig, train_w: dict, val_w: dict, patient_labels: pd.Series,
        seed: int = 42, device=None, verbose: bool = False, init_weights: dict | None = None,
        time_limit_s: float | None = None):
    """Train ``cfg`` on ``train_w``; early stopping on ``val_w``.

    ``init_weights``: state dict loaded before training (transfer learning,
    ``src/transfer.py``). ``time_limit_s``: stop after the epoch that passes
    this wall time (hyperparameter search budget); ``best["truncated"]`` says
    whether it happened.

    Returns (model with the best weights, best, history). ``best`` has wa,
    epoch, t_p, t_u, val_loss and ``rec_probs`` (validation recording
    probabilities at the best epoch).
    """
    device = device or train_w["x"].device
    torch.manual_seed(seed)
    np.random.seed(seed)
    model, prepare = make_model(cfg)
    if init_weights is not None:
        model.load_state_dict(init_weights)
    model.to(device)
    t_start, truncated = time.time(), False
    weights = _class_weights(train_w["y"], cfg.class_weights).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=weights, label_smoothing=cfg.label_smoothing)
    val_loss_fn = nn.CrossEntropyLoss(weight=weights)  # same weights, no smoothing
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = None
    if cfg.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    elif cfg.scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
    augment = cfg.n_freq > 0 or cfg.n_time > 0
    gen = torch.Generator().manual_seed(seed)
    val_patients = val_w["recordings"]["patient_id"]

    history, best, bad = [], {"wa": -1.0, "val_loss": np.inf, "score": -np.inf}, 0
    n = len(train_w["x"])
    for epoch in range(1, cfg.epochs + 1):
        start = time.time()
        model.train()
        perm = torch.randperm(n, generator=gen).to(device)
        total = 0.0
        for i in range(0, n, cfg.batch_size):
            idx = perm[i:i + cfg.batch_size]
            xb, yb = train_w["x"][idx].float(), train_w["y"][idx]
            if augment:
                xb = spec_augment(xb, cfg)
            optimizer.zero_grad()
            loss = loss_fn(model(prepare(xb)), yb)
            loss.backward()
            if cfg.clip:
                torch.nn.utils.clip_grad_norm_(params, cfg.clip)
            optimizer.step()
            total += loss.item() * len(idx)
        rp = recording_probs(model, prepare, val_w)
        t_p, t_u, wa = evaluate.tune_thresholds(rp, val_patients, patient_labels)
        vloss = _val_loss(model, prepare, val_w, val_loss_fn)
        history.append({"epoch": epoch, "train_loss": total / n, "val_loss": vloss, "val_wa": wa,
                        "lr": optimizer.param_groups[0]["lr"], "seconds": time.time() - start})
        if verbose:
            print(f"epoch {epoch:02d} | loss {total / n:.4f} | val loss {vloss:.4f} | val WA {wa:.4f} "
                  f"({t_p}, {t_u}) | {time.time() - start:.0f} s", flush=True)
        if scheduler is not None:
            scheduler.step(wa) if cfg.scheduler == "plateau" else scheduler.step()
        score = wa if cfg.select == "wa" else -vloss
        if score > best["score"]:
            best = {"score": score, "wa": wa, "epoch": epoch, "t_p": t_p, "t_u": t_u, "val_loss": vloss,
                    "rec_probs": rp, "weights": copy.deepcopy(model.state_dict())}
            bad = 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
        if time_limit_s is not None and time.time() - t_start > time_limit_s and epoch < cfg.epochs:
            truncated = True
            break
    best["truncated"] = truncated
    model.load_state_dict(best["weights"])
    return model, prepare, best, pd.DataFrame(history)


def save_model(path: Path, model, cfg: TrainConfig, stats, extra: dict | None = None) -> None:
    """Weights, configuration and normalization statistics in one file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"weights": {k: v.cpu() for k, v in model.state_dict().items()},
                "config": cfg.to_dict(), "mean": np.asarray(stats[0]), "std": np.asarray(stats[1]),
                **(extra or {})}, path)


def load_model(path: Path, device=None):
    """Returns (model in eval mode, prepare, TrainConfig, stats, checkpoint)."""
    device = device or best_device()
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    d = dict(ckpt["config"])
    d["band"] = tuple(d["band"])
    cfg = TrainConfig(**d)
    model, prepare = make_model(cfg)
    model.load_state_dict(ckpt["weights"])
    return model.to(device).eval(), prepare, cfg, (ckpt["mean"], ckpt["std"]), ckpt
