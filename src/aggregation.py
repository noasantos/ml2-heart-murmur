"""Comparison of recording -> patient aggregation rules on out-of-fold
probabilities (``results/cv/<config>/oof_*.csv``).

Every rule turns the recording probabilities of a patient into two scores,
s_Present and s_Unknown, and the hierarchical decision is kept: Present if
s_Present >= t_present, otherwise Unknown if s_Unknown >= t_unknown,
otherwise Absent. Thresholds are tuned on 4 folds and applied to the 5th, so
the comparison is not favoured by tuning on the scored patients.

Rules:

- ``max`` (current): highest P(Present) and highest P(Unknown) over the recordings;
- ``mean``: mean over the recordings;
- ``top2``: mean of the two highest values (a single noisy recording counts less);
- ``noisy_or``: 1 - prod(1 - p), the chance that at least one recording is positive;
- ``stack``: multinomial logistic regression on patient features (max, mean,
  min and std of each class probability, number of recordings), trained on
  the other folds; its class probabilities are the scores.

    python -m src.aggregation crnn
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import evaluate
from .cv import CV_DIR, load_folds
from .data import CLASSES

GRID = np.round(np.arange(0.02, 0.99, 0.02), 2)


def _features(oof: pd.DataFrame) -> pd.DataFrame:
    g = oof.groupby("patient_id")
    feats = {}
    for c in CLASSES:
        col = g[f"p_{c}"]
        feats[f"max_{c}"], feats[f"mean_{c}"] = col.max(), col.mean()
        feats[f"min_{c}"], feats[f"std_{c}"] = col.min(), col.std().fillna(0)
        feats[f"top2_{c}"] = col.apply(lambda s: s.nlargest(2).mean())
        feats[f"nor_{c}"] = col.apply(lambda s: 1 - np.prod(1 - s.to_numpy()))
    out = pd.DataFrame(feats)
    out["n_rec"] = g.size()
    out["fold"] = g["fold"].first()
    return out


def _scores(feats: pd.DataFrame, rule: str, labels: pd.Series) -> pd.DataFrame:
    if rule in ("max", "mean", "top2"):
        return pd.DataFrame({"sP": feats[f"{rule}_Present"], "sU": feats[f"{rule}_Unknown"]})
    if rule == "noisy_or":
        return pd.DataFrame({"sP": feats["nor_Present"], "sU": feats["nor_Unknown"]})
    if rule == "stack":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        cols = [c for c in feats.columns if c not in ("fold",) and not c.startswith(("top2", "nor"))]
        out = pd.DataFrame(index=feats.index, columns=["sP", "sU"], dtype=float)
        y = labels.loc[feats.index]
        for k in sorted(feats["fold"].unique()):
            tr, te = feats["fold"] != k, feats["fold"] == k
            m = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=3000, class_weight="balanced"))
            m.fit(feats.loc[tr, cols], y[tr])
            p = pd.DataFrame(m.predict_proba(feats.loc[te, cols]), columns=m.classes_, index=feats.index[te])
            out.loc[te, "sP"], out.loc[te, "sU"] = p["Present"], p["Unknown"]
        return out
    raise ValueError(rule)


def _tune(sP, sU, y):
    best = (-1, 0.5, 0.5)
    for tp in GRID:
        for tu in GRID:
            pred = np.where(sP >= tp, "Present", np.where(sU >= tu, "Unknown", "Absent"))
            wa = evaluate.weighted_accuracy(y, pred)
            if wa > best[0]:
                best = (wa, tp, tu)
    return best


def compare(oof: pd.DataFrame, labels: pd.Series, rules=("max", "mean", "top2", "noisy_or", "stack")) -> pd.DataFrame:
    feats = _features(oof)
    y = labels.loc[feats.index].to_numpy()
    rows = []
    for rule in rules:
        s = _scores(feats, rule, labels)
        preds = np.empty(len(feats), dtype=object)
        for k in sorted(feats["fold"].unique()):
            out, inside = (feats["fold"] != k).to_numpy(), (feats["fold"] == k).to_numpy()
            _, tp, tu = _tune(s["sP"].to_numpy()[out], s["sU"].to_numpy()[out], y[out])
            preds[inside] = np.where(s["sP"].to_numpy()[inside] >= tp, "Present",
                                     np.where(s["sU"].to_numpy()[inside] >= tu, "Unknown", "Absent"))
        m = evaluate.classification_metrics(y, preds.astype(str))
        wa_all, _, _ = _tune(s["sP"].to_numpy(), s["sU"].to_numpy(), y)
        rows.append({"rule": rule, "wa_cv": m["weighted_accuracy"], "wa_tuned_all": wa_all,
                     "recall_Present": m["recall_Present"], "recall_Unknown": m["recall_Unknown"],
                     "recall_Absent": m["recall_Absent"]})
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("config")
    p.add_argument("--oof", default="oof_ensemble.csv")
    args = p.parse_args()
    labels = load_folds().set_index("patient_id")["murmur"]
    oof = pd.read_csv(CV_DIR / args.config / args.oof)
    print(compare(oof, labels).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
