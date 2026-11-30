# RNN reproduction on this repository (Apple M5, 30/11/2026)

The RNN of notebook section 2.2 (trained on Colab, results never committed) was moved to
`src/rnn.py` and every run was trained again from scratch with the same code, splits, seeds
(42, 1, 2) and settings. Different hardware (CPU for GRU/simple RNN, MPS for LSTM and CRNN-LSTM,
CUDA in the notebook) means different random streams, so the numbers are expected to agree within
seed noise, not exactly.

Commands: `python -m src.rnn train <names>`, `python -m src.rnn ensembles`, `python -m src.rnn test`.
Logs in `logs/`. Training: about 70 min wall time (3 CPU workers, one per seed, plus 1 MPS worker),
237 min of epoch time in total.

## Validation (mean ± std over 3 seeds) and test (single models, reference only)

| experiment | val, notebook | val, here | Δ val | test, notebook | test, here | device |
|---|---|---|---|---|---|---|
| rnn_400 | 0.580 ± 0.023 | 0.577 ± 0.011 | -0.003 | 0.662 | 0.680 | cpu |
| rnn_200 | 0.595 ± 0.011 | 0.574 ± 0.027 | -0.021 | 0.669 | 0.655 | cpu |
| gru_400 | 0.783 ± 0.015 | 0.782 ± 0.009 | -0.001 | 0.796 | 0.820 | cpu |
| gru_200 | 0.771 ± 0.022 | 0.770 ± 0.011 | -0.001 | 0.821 | 0.820 | cpu |
| lstm_400 | 0.770 ± 0.027 | 0.783 ± 0.030 | +0.013 | 0.833 | 0.810 | mps |
| lstm_200 | 0.776 ± 0.023 | 0.768 ± 0.035 | -0.008 | 0.806 | 0.815 | mps |
| gru_400_bi | 0.811 ± 0.009 | 0.790 ± 0.009 | -0.021 | 0.837 | 0.822 | cpu |
| gru_400_2layers | 0.782 ± 0.020 | 0.790 ± 0.015 | +0.008 | 0.825 | 0.822 | cpu |
| gru_400_mean | 0.769 ± 0.011 | 0.761 ± 0.009 | -0.008 | 0.844 | 0.836 | cpu |
| crnn_lstm_specaug | 0.798 ± 0.005 | 0.809 ± 0.025 | +0.011 | 0.820 | 0.810 | mps |
| crnn_lstm4_specaug | 0.790 ± 0.021 | 0.796 ± 0.025 | +0.006 | 0.843 | 0.818 | mps |

Same conclusions as the notebook: the simple RNN does not learn (~0.58); gated units reach
0.77-0.79; CRNN-LSTM is the best single recurrent-family model on validation.

Two differences of about 0.02 (one seed std or so): `rnn_200` (irrelevant: it stays at chance level)
and `gru_400_bi` (0.790 here vs 0.811). Here the bidirectional GRU no longer stands out from
the other tuning runs: it ties exactly with `gru_400_2layers` (mean 0.78991 for both; WA takes few
distinct values). The tie is broken by the smaller std over seeds (`summary()`), so
`gru_400_bi` stays the best recurrent experiment, as in the notebook.

## Ensembles (validation) and final model

The final RNN must be recurrent only (group decision): the notebook's final ensemble
"CRNN-LSTM + CRNN-GRU" contains the 3 CRNN-GRU of the final CNN model. All 5 ensembles are still
scored (`ensembles.csv`) and their test results are in `test_ensembles.csv`, for reference only.

| ensemble | recurrent only | val, notebook | val, here | test, here |
|---|---|---|---|---|
| 3 CRNN-LSTM | no | 0.817 | 0.831 | 0.819 |
| CRNN-LSTM + CRNN-GRU (notebook's final) | no | 0.820 | 0.810 | 0.866 (notebook 0.844) |
| 3 CRNN-LSTM (4 blocks) | no | 0.803 | 0.806 | 0.808 |
| CRNN-LSTM + best RNN (gru_400_bi) | no | 0.803 | 0.782 | 0.822 |
| **3 best RNN (gru_400_bi)** (final) | yes | 0.796 | 0.775 | **0.808** |

**Final RNN model: 3 best RNN (gru_400_bi)**, thresholds 0.40 / 0.60, validation WA 0.775.
Test (read once): WA 0.808, accuracy 0.796, macro F1 0.646; recall Present 0.90, Unknown 0.33,
Absent 0.81. Confusion matrix [pred x true]: [[26, 2, 15], [0, 3, 5], [3, 4, 84]].
Always Present: 0.525. Final CNN (3 CRNN): 0.859.

Note: the ensemble of the 3 `gru_400_2layers` seeds (the other half of the tie) reaches 0.799
on validation (thresholds 0.30 / 0.75), higher than the bi-GRU ensemble. The selection rule
of the notebook picks the experiment by mean single-run validation WA, not by ensemble WA, and
the tie-break was fixed before this was computed, so the final model was not changed. Its test
set was not read.
