"""Transfer learning for the RNN: pre-training on another heart-sound dataset.

Source data: PhysioNet/Computing in Cardiology Challenge 2016, training set
(3,240 heart-sound recordings from 6 databases, labelled normal or abnormal;
none of them comes from the CirCor campaigns, so no patient can be in both):
https://physionet.org/content/challenge-2016/1.0.0/ ::

    mkdir -p data/pcg2016 && cd data/pcg2016
    curl -O https://physionet-open.s3.amazonaws.com/challenge-2016/1.0.0/training.zip   # 190 MB
    unzip -q training.zip -d raw

Steps:

1. ``preprocess``: every recording (2,000 Hz) is resampled to 4,000 Hz and goes
   through the same pipeline as CirCor (band-pass 25-800 Hz, amplitude
   normalization, 64-band log-mel), cached in ``data/cache_pcg2016``. The
   windows are standardized with the **CirCor training** statistics, so the
   network sees the same input scale in both datasets.
2. ``pretrain``: the chosen RNN configuration (``src/hparam.py``) is trained on
   4 s windows of 2016 recordings, abnormal -> output "Present", normal ->
   output "Absent" (the "Unknown" output is not used). 10% of the recordings
   are kept aside for early stopping on the loss. Nothing of CirCor is used.
3. ``finetune``: the pre-trained weights are the starting point of the normal
   CirCor training (all layers trained, same hyperparameters, 3 seeds, early
   stopping and thresholds on the CirCor validation split). The runs are
   saved next to the search runs with the tag ``_tl``; ``hparam.choose`` keeps
   them only if their mean validation WA is higher than training from scratch.

    python -m src.transfer preprocess
    python -m src.transfer pretrain            # chosen RNN configuration of src/hparam.py
    python -m src.transfer finetune
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import REPO_ROOT
from .features import BAND, SR, logmel, preprocess_signal, variant_name

PCG_RAW = REPO_ROOT / "data" / "pcg2016" / "raw"
PCG_CACHE = REPO_ROOT / "data" / "cache_pcg2016"
TL_MODELS = REPO_ROOT / "models" / "transfer"
TL_RESULTS = REPO_ROOT / "results" / "transfer"


def pcg_manifest() -> pd.DataFrame:
    rows = []
    for ref in sorted(PCG_RAW.glob("training-*/REFERENCE.csv")):
        for rec_id, y in pd.read_csv(ref, header=None).itertuples(index=False):
            rows.append({"recording_id": rec_id, "patient_id": rec_id, "database": ref.parent.name,
                         "wav": str(ref.parent / f"{rec_id}.wav"),
                         "label": "Present" if int(y) == 1 else "Absent"})  # abnormal / normal
    if not rows:
        raise FileNotFoundError(f"no REFERENCE.csv under {PCG_RAW}: download the 2016 data first")
    return pd.DataFrame(rows)


def _cache_one(args) -> float:
    import soundfile as sf
    from scipy.signal import resample_poly

    wav, out = args
    x, sr = sf.read(wav, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        x = resample_poly(x, SR, sr).astype(np.float32)
    np.save(out, logmel(preprocess_signal(x, BAND), BAND).astype(np.float16))
    return len(x) / SR


def preprocess(workers: int = 6) -> pd.DataFrame:
    man = pcg_manifest()
    out_dir = PCG_CACHE / variant_name(BAND) / "logmel"
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(w, out_dir / f"{r}.npy") for w, r in zip(man["wav"], man["recording_id"])]
    with ProcessPoolExecutor(workers) as ex:
        man["duration_s"] = list(ex.map(_cache_one, jobs, chunksize=16))
    man.to_csv(PCG_CACHE / "manifest.csv", index=False)
    print(man.groupby(["database", "label"]).size().unstack(fill_value=0))
    print(f"{len(man)} recordings, {man['duration_s'].sum() / 3600:.1f} h")
    return man


def _chosen_rnn(config: str | None = None):
    """The RNN configuration to pre-train: ``config``, else the one chosen by the search."""
    from . import hparam

    config = config or hparam.stage2_table("rnn").index[0]
    return config, hparam.configurations("rnn")[config]


def pretrain(seed: int = 42, config: str | None = None) -> Path:
    from . import hparam
    from .fasttrain import build_windows, fit, save_model

    config, hp = _chosen_rnn(config)
    device = hparam.job_device("rnn", hp)
    cfg = hparam.train_config("rnn", hp)
    cfg = replace(cfg, epochs=20, patience=4, select="loss")
    _, stats, _ = hparam.split_windows(cfg, device, parts=())  # CirCor training statistics
    man = pd.read_csv(PCG_CACHE / "manifest.csv")
    rng = np.random.default_rng(seed)
    held = np.zeros(len(man), bool)
    for _, idx in man.groupby(["database", "label"]).groups.items():  # stratified 10% aside
        idx = rng.permutation(np.asarray(idx))
        held[idx[:max(1, len(idx) // 10)]] = True
    tr_w = build_windows(man[~held], cfg, stats, cache_dir=PCG_CACHE, device=device)
    va_w = build_windows(man[held], cfg, stats, cache_dir=PCG_CACHE, device=device)
    labels = man.set_index("patient_id")["label"]
    print(f"pre-training {config} on {device}: {len(tr_w['x'])} windows, {len(va_w['x'])} held-out windows",
          flush=True)
    net, _, best, hist = fit(cfg, tr_w, va_w, labels, seed=seed, device=device, verbose=True)
    path = TL_MODELS / f"pretrained_rnn_{config}.pt"
    save_model(path, net, cfg, stats, {"config": config, "hp": hp, "epoch": best["epoch"],
                                       "heldout_loss": best["val_loss"], "heldout_wa": best["wa"]})
    TL_RESULTS.mkdir(parents=True, exist_ok=True)
    hist.to_csv(TL_RESULTS / f"pretrain_history_{config}.csv", index=False)
    (TL_RESULTS / f"pretrain_{config}.json").write_text(json.dumps(
        {"config": config, "hp": hp, "best_epoch": best["epoch"], "heldout_loss": best["val_loss"],
         "heldout_binary_wa": best["wa"], "train_windows": int(len(tr_w["x"])),
         "heldout_windows": int(len(va_w["x"])), "recordings": int(len(man)),
         "heldout_recordings": int(held.sum())}, indent=1))
    print(f"saved {path} (best epoch {best['epoch']}, held-out loss {best['val_loss']:.4f})")
    return path


def finetune(seeds=(42, 1, 2), config: str | None = None) -> None:
    from . import hparam

    config, hp = _chosen_rnn(config)
    device = hparam.job_device("rnn", hp)
    ckpt = torch.load(TL_MODELS / f"pretrained_rnn_{config}.pt", map_location="cpu", weights_only=False)
    windows, stats, labels = hparam.split_windows(hparam.train_config("rnn", hp), device)
    for s in seeds:
        hparam.run_one("rnn", config, hp, s, windows, stats, labels, device,
                       init_weights=ckpt["weights"], tag="_tl")
    print(hparam.stage2_table("rnn", "_tl").round(4).to_string())
    scratch = hparam.stage2_table("rnn")
    if config in scratch.index:
        print(scratch.loc[[config]].round(4).to_string())


def main():
    p = argparse.ArgumentParser(description="Transfer learning for the RNN (PhysioNet 2016 pre-training).")
    p.add_argument("command", choices=["preprocess", "pretrain", "finetune"])
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 2])
    p.add_argument("--config", help="RNN configuration of src/hparam.py (default: the one chosen by the search)")
    args = p.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.command == "preprocess":
        preprocess()
    elif args.command == "pretrain":
        pretrain(config=args.config)
    else:
        finetune(seeds=tuple(args.seeds), config=args.config)


if __name__ == "__main__":
    main()
