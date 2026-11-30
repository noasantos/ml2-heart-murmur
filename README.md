# Heart Murmur Detection from Phonocardiograms

Machine Learning II (CC3043), DCC/FCUP, 2026/2027.

Group project: deep learning classifiers that detect heart murmurs in
cardiac auscultation recordings from the CirCor DigiScope dataset. The
full project statement is in [`docs/project_statement.pdf`](docs/project_statement.pdf).

## Group

| Name | Student number | Main part |
|------|----------------|-----------|
| Noa Santos | up202201392 | pre-processing, split and evaluation protocol; audit, cross-validation, hyperparameter search, transfer learning |
| Telma Freitas | up202301622 | CNN |
| Yunnie Zita | up202309709 | RNN |

Professor: Francesco Renna

## Results

Final models (`src/hparam.py`, section [Hyperparameter search](#4-hyperparameter-search-and-final-models)); to reproduce them, see [How to run](#how-to-run). The
weighted accuracy (WA) is the metric of the PhysioNet Challenge 2022 (Present x5, Unknown x3, Absent x1),
computed per patient.

| Classifier | Final model | Validation WA, 3 seeds | 5-fold CV WA | **Test WA** (95% CI) |
|---|---|---|---|---|
| **CNN** | average of 3 CRNNs (3 Conv1d blocks + bidirectional GRU), the first final CNN, confirmed by cross-validation | 0.808 ± 0.011 | **0.773** | **0.859** (0.783-0.922) |
| **RNN** | average of 3 bidirectional GRUs (2 layers x 128 units, 200 steps), after the hyperparameter search | 0.816 ± 0.010 | not run | **0.844** (0.769-0.907) |
| Always predict Present (trivial) | | 0.493 | 0.493 | 0.525 |

Additional metrics on the test set (`results/hparam/test_summary.csv`):

| Classifier | Recall Present | Recall Unknown | Recall Absent | Macro F1 | Accuracy |
|---|---|---|---|---|---|
| CNN | 0.97 | 0.22 | 0.88 | 0.660 | 0.852 |
| RNN | 0.97 | 0.33 | 0.81 | 0.662 | 0.810 |

Patient-level confusion matrices on the test set, rows = predicted, columns = true (Present, Unknown, Absent):

| CNN | true P | true U | true A |
|---|---|---|---|
| pred Present | 28 | 3 | 7 |
| pred Unknown | 0 | 2 | 6 |
| pred Absent | 1 | 4 | 91 |

| RNN | true P | true U | true A |
|---|---|---|---|
| pred Present | 28 | 3 | 16 |
| pred Unknown | 0 | 3 | 4 |
| pred Absent | 1 | 3 | 84 |

Both classifiers find 28 of the 29 Present patients; Unknown (a recording-quality label, not a sound) stays the
hard class. The two test WAs are within each other's confidence interval.

How to read these numbers:

- **The test set made no decision.** Every choice (architecture, hyperparameters, ensemble, thresholds,
  early stopping, transfer learning) was made on the validation split; the test set was read once per
  final model. Single experiments and other ensembles were never evaluated on it.
- **The validation WA of the final models is optimistic**: it is the best of many configurations tried on
  the same 146 patients (selection bias). The mean over 3 seeds and, for the CNN, the 5-fold
  cross-validation of the chosen configuration are the fairer estimates.
- **The test set is small**: 142 patients, of which 29 Present and 9 Unknown. One Present patient is worth
  about 0.018 of WA; the 95% interval (bootstrap over children) is about +-0.07. The test has fewer
  Unknown patients (6.3%) than validation (8.9%), the class every model gets wrong most, which pushes the
  test WA up.

## How to run

Everything runs from the repository root, on a normal computer: **no GPU and no notebook needed**.
The trained models are included, so the results are reproduced without training.

### Quick start: reproduce the results (about 10 minutes plus the download)

```bash
# 1. install (Python 3.10 or newer)
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. download the CirCor data into data/circor/ (not included; see "Downloading the data" below for other ways)
curl -L -o circor.zip https://physionet.org/content/circor-heart-sound/get-zip/1.0.3/     # 470 MB
unzip -q circor.zip -d data && mv data/the-circor-digiscope-phonocardiogram-dataset-1.0.3 data/circor

# 3. pre-process: log-mel spectrograms and training statistics in data/cache/ (a few minutes)
python -m src.preprocess

# 4. final results of both classifiers on the test set (about 1 minute on a CPU)
python -m src.hparam test
```

Step 4 prints, for the CNN and the RNN, the weighted accuracy, the patient-level confusion matrix, the
recall per class and the 95% interval, and saves them in `results/hparam/`. Expected output:

```
model   config    val_wa_ensemble  test_wa  ci95_low  ci95_high  macro_f1  recall_Present  recall_Unknown  recall_Absent
  cnn   baseline            0.824    0.859     0.783      0.922     0.660           0.966           0.222          0.875
  rnn   c09                 0.820    0.844     0.769      0.907     0.662           0.966           0.333          0.808
```

The patient split (`splits/patient_split.csv`) is included, so step 3 gives the same subsets.

### Downloading the data

After any of these, `data/circor/training_data.csv` (patient table) and `data/circor/training_data/`
(`.wav`, `.hea`, `.tsv`, `.txt` files) must exist.

| Option | Commands |
|---|---|
| **Browser** (any system) | On the [dataset page](https://physionet.org/content/circor-heart-sound/1.0.3/) click "Download the ZIP file" (470 MB), unzip it inside `data/` and rename the folder `the-circor-digiscope-phonocardiogram-dataset-1.0.3` to `circor` |
| **macOS / Linux** (curl) | `curl -L -o circor.zip https://physionet.org/content/circor-heart-sound/get-zip/1.0.3/` then `unzip -q circor.zip -d data && mv data/the-circor-digiscope-phonocardiogram-dataset-1.0.3 data/circor` |
| **Windows** (PowerShell) | `Invoke-WebRequest https://physionet.org/content/circor-heart-sound/get-zip/1.0.3/ -OutFile circor.zip` then `Expand-Archive circor.zip -DestinationPath data` and `Rename-Item data\the-circor-digiscope-phonocardiogram-dataset-1.0.3 circor` |
| **AWS CLI** (fastest) | `pip install awscli` then `aws s3 sync --no-sign-request s3://physionet-open/circor-heart-sound/1.0.3/ data/circor` |
| **wget** | `wget -r -N -c -np -nH --cut-dirs=3 -P data/circor https://physionet.org/files/circor-heart-sound/1.0.3/` |

On Windows, create the environment with `py -m venv .venv` if `python` is not found, and activate it with
`.venv\Scripts\activate`.

### Predictions on the hidden data (bonus)

```bash
python -m src.predict --recordings-dir data/hidden
```

`data/hidden/` holds the patient `.txt` and `.wav` files (no labels needed). The command computes the
spectrograms with the same pipeline and writes `submission/predictions.csv` (`patient_id,murmur`, one row per
patient) with the CNN, the only final model with a cross-validation estimate (`--model rnn` uses the RNN).

### Notebook (optional)

`notebooks/ml2_heart_murmur_final.ipynb` explains every step with figures and tables. It imports the code from
`src/`, needs steps 1 to 3, and trains nothing (it reads `results/` and `models/`), so it runs in a few minutes.
On Google Colab, run its first cell: it mounts Google Drive, downloads the data and builds the cache.

### Retraining (optional, hours)

Each command skips the runs whose results already exist, so it can be stopped and resumed.

| What | Command | Time (Apple M5) |
|---|---|---|
| CNN experiments of section 2 (8 x 3 seeds) | `python -m src.experiments all` | ~2 h |
| first final CNN on the test set | `python -m src.final_evaluation` | 1 min |
| RNN experiments of section 3 (11 x 3 seeds) | `python -m src.rnn train all` ; `python -m src.rnn ensembles` ; `python -m src.rnn test` | ~1.5 h |
| hyperparameter search, CNN | `python -m src.hparam stage1 cnn` ; `python -m src.hparam stage2 cnn` | ~1.5 h |
| hyperparameter search, RNN | `python -m src.hparam stage1 rnn` ; `python -m src.hparam stage2 rnn` | ~3 h |
| cross-validation of CNN configurations | `python -m src.cv crnn` ; `python -m src.hparam cv cnn --configs c11` | ~30 min each |
| transfer learning (RNN) | see `src/transfer.py` (downloads PhysioNet 2016, 190 MB) | ~1.5 h |
| final models (thresholds on validation) | `python -m src.hparam final cnn` ; `python -m src.hparam final rnn` | seconds |
| figures | `python -m src.plots` ; `python -m src.eda` ; `python -m src.rnn figures` | 1 min |

Devices: CUDA or Apple GPU are used when available. On an Apple GPU, GRUs are slower than on the CPU, so the
search runs them on the CPU (`ML2_DEVICE=cpu` forces the CPU everywhere). With 16 GB of unified memory, set
`PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.4 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.3` so the GPU does not take all of it.
`requirements-lock.txt` has the exact package versions used for `results/`.

## Method

**Data.** CirCor DigiScope Phonocardiogram Dataset 1.0.3, public part: 3163 recordings from 942 patients
([dataset](https://physionet.org/content/circor-heart-sound/1.0.3/),
[paper](https://ieeexplore.ieee.org/abstract/document/9658215)).

**Pre-processing** (`src/features.py`): band-pass 25-800 Hz (4th-order Butterworth, zero phase);
amplitude normalization; log-mel spectrogram, 64 bands, 50 ms window, 10 ms step (100 frames/s);
standardization of each band with the **training** statistics; windows of 4 s (64 x 400) with a 2 s step.

**Split** (`src/data.py`): 70/15/15 by patient, stratified by `Murmur` (train 654, validation 146, test 142
patients). 70 children attended both screening campaigns and have two patient IDs (`Additional ID`); both
IDs are always in the same subset.

**Labels.** Training labels are per recording: the recording of a Present patient at a location where
the murmur was not heard (`Murmur locations`) is labelled Absent. Evaluation always uses the patient label.

**One prediction per patient** (`src/evaluate.py`). Recording probability = mean over its windows. The
patient is Present if some recording has P(Present) >= `t_present`, otherwise Unknown if some recording has
P(Unknown) >= `t_unknown`, otherwise Absent (a murmur may be audible at a single location). Both thresholds
are tuned on validation. On cross-validated predictions this maximum rule was compared with the mean, the
mean of the top 2, noisy-OR and a stacked logistic regression (`src/aggregation.py`); the differences
were within the seed spread, so the simple rule was kept.

**Training** (all models): cross-entropy weighted by the class frequency of the training windows, Adam,
gradient clipping (norm 1), at most 30 epochs, early stopping (patience 6) on the patient-level
validation WA, SpecAugment (random frequency and time masks on the spectrogram) as data augmentation.

**Metric.** `WA = (5 m_PP + 3 m_UU + m_AA) / (5 (m_PP + m_UP + m_AP) + 3 (m_PU + m_UU + m_AU) + (m_PA + m_UA + m_AA))`,
where `m_ij` = patients predicted `i` with true class `j`. Our implementation gives the same values as the
[official code](https://github.com/physionetchallenges/evaluation-2022) (checked on 3000 random cases).
We report the WA and the patient-level confusion matrix (mandatory) and, as additional metrics, recall,
precision and F1 per class, macro F1 and accuracy.

## Development, step by step

### 1. Pre-processing and protocol (Noa Santos)

Pipeline above, patient split, metric and patient-level rule, checkpoint of 5 November. Trivial
references on the test set: always Present 0.525, always Absent 0.377.

### 2. CNN (Telma Freitas)

Fixed hyperparameters (Adam lr 1e-3, weight decay 1e-4, batch 64, dropout 0.3, SpecAugment 2+2 masks),
3 seeds per experiment (`src/experiments.py`, `results/experiments.csv`):

| Experiment | Architecture | Validation WA (mean ± std) |
|---|---|---|
| `cnn_base` | 2D CNN, no augmentation | 0.749 ± 0.017 |
| `cnn_specaug` | 2D CNN | 0.759 ± 0.008 |
| `resnet18_specaug` | ResNet18 pre-trained on ImageNet (transfer learning) | 0.797 ± 0.011 |
| `resnet18_specaug_lr3e-5` | ResNet18, learning rate 3e-5 | 0.776 ± 0.011 |
| `resnet18_freeze2_specaug` | ResNet18, first 2 layer groups frozen | 0.784 ± 0.027 |
| `resnet18_freeze3_specaug` | ResNet18, first 3 layer groups frozen | 0.754 ± 0.009 |
| `cnn1d_specaug` | 1D CNN (bands as channels, filters over time) | 0.782 ± 0.004 |
| `crnn_specaug` | CRNN: 3 Conv1d blocks + bidirectional GRU | 0.808 ± 0.011 |

The average of the 3 CRNNs was the best of 5 ensembles on validation (0.824) and the first final CNN:
test WA 0.859 (`python -m src.final_evaluation`). Its 5-fold cross-validation WA is 0.773
(`results/cv/crnn/`): the 0.824 of validation was optimistic.

### 3. RNN (Yunnie Zita)

Same input read as a sequence of frames and the same protocol (`src/rnn.py`; first run on Colab,
retrained here, comparison in `results/rnn/reproduction.md`). Validation WA, mean ± std over 3 seeds:

| Experiment | Validation WA |
|---|---|
| simple RNN (tanh), 400 / 200 steps | 0.577 ± 0.011 / 0.574 ± 0.027 |
| GRU, 400 / 200 steps | 0.782 ± 0.009 / 0.770 ± 0.011 |
| LSTM, 400 / 200 steps | 0.783 ± 0.030 / 0.768 ± 0.035 |
| GRU 400, bidirectional / 2 layers / mean of the outputs | 0.790 ± 0.009 / 0.790 ± 0.015 / 0.761 ± 0.009 |
| CRNN-LSTM (Conv1d blocks + bidirectional LSTM), 3 / 4 blocks | 0.809 ± 0.025 / 0.796 ± 0.025 |

The simple RNN stays near the trivial classifier: its gradient has to go through hundreds of steps of the
same layer (vanishing gradients), while it can still overfit 200 windows, so the code is correct. Gated
units fix it. Convolutional blocks in front of the recurrent layer help, but a CRNN is a CNN with a
recurrent head, and the first "final RNN" (an ensemble of CRNN-LSTM and the CRNN-GRU of the final CNN)
contained the final CNN itself. **The final RNN must be recurrent only**, so that the two classifiers are
distinct: with the fixed hyperparameters it was the ensemble of 3 bidirectional GRUs, validation 0.775,
test 0.808 (`results/rnn/`).

### 4. Hyperparameter search and final models

The fixed hyperparameters above were common defaults, not chosen. `src/hparam.py` searches them for each
classifier, on validation only:

| | CNN (CRNN family) | RNN (recurrent only) |
|---|---|---|
| searched | lr {3e-4, 1e-3, 3e-3}, weight decay {0, 1e-4, 1e-3}, batch {32, 64, 128}, SpecAugment {none, light, default, strong}, class weights {inverse, sqrt}, GRU units {32, 64, 128}, dropout {0.1, 0.3, 0.5} | same training hyperparameters, plus cell {GRU, LSTM}, units {32, 64, 128}, layers {1, 2}, uni/bidirectional, last state or mean of the outputs, sequence of 400 / 200 / 100 steps, dropout {0, 0.3} |
| stage 1 | 16 random configurations + the fixed one (`baseline`), 1 seed | 15 random + `baseline`, 1 seed (one LSTM did not fit in GPU memory) |
| stage 2 | the best 3, two more seeds; choice on the mean of 3 seeds | same |

Results (`results/hparam/<cnn|rnn>/stage1.csv`, `stage2.csv`, `results/cv/hparam_cnn_*`):

| | CNN | RNN |
|---|---|---|
| stage 1, validation WA of the configurations (1 seed) | 0.746-0.856 (`baseline` 0.803) | 0.658-0.827 (`baseline` 0.792) |
| stage 2, best 3 (mean ± std of 3 seeds) | c11 0.842 ± 0.016, c08 0.839 ± 0.008, c02 0.837 ± 0.009 | c09 0.816 ± 0.010, c08 0.791 ± 0.011, c12 0.789 ± 0.011 |
| configuration used before (3 seeds) | 0.808 ± 0.011 | 0.790 ± 0.009 |
| 5-fold cross-validation | **before: 0.773**, c08 0.769, c11 0.731 | not run (time) |
| final | **the configuration used before** (first final CNN, unchanged) | **c09**: bidirectional GRU, 2 x 128 units, 200 steps, lr 3e-4, no weight decay, dropout 0.3, strong SpecAugment, sqrt class weights |

- **CNN: the validation gain was selection bias.** The best search configurations (all with strong SpecAugment)
  beat the old one by about 0.03 on the 146 validation patients, but not on the 800 patients of the
  cross-validation: choosing the best of 17 tries on the same patients partly selects for luck on them. The
  configuration with the highest cross-validation WA, the one used before, was kept, so the final CNN did not
  change and its test set was not read again.
- **RNN: the search helped** (validation 0.790 -> 0.816 over 3 seeds; test 0.808 -> 0.844). Lower learning rate,
  more units and layers on a shorter sequence (200 steps), more regularization (dropout, strong SpecAugment) and
  softer class weights. It could not be checked with cross-validation in the time available (its GRU trains on
  the CPU), so part of the gain may be selection bias as well.

**Transfer learning (RNN).** The chosen RNN configuration was pre-trained on the
[PhysioNet/CinC Challenge 2016](https://physionet.org/content/challenge-2016/1.0.0/) heart sounds (3,240
recordings from 6 other databases, normal/abnormal; resampled to 4 kHz, same pre-processing, CirCor
training statistics; abnormal -> "Present", normal -> "Absent"; 10% held out for early stopping), then
fine-tuned on CirCor with the same hyperparameters (3 seeds). The rule, fixed before the runs, keeps it
only if its mean validation WA is higher than training from scratch.

Result (`results/transfer/`, `results/hparam/rnn/stage2.csv`): the pre-trained network separates normal from
abnormal 2016 recordings well (held-out WA 0.92, best epoch 16), but after fine-tuning it reaches 0.808 ± 0.005 on
CirCor validation, against 0.816 ± 0.010 from scratch, so **it was not kept**. The 2016 recordings come mostly from
adults, other stethoscopes and a binary task; for a network of this size the 654 CirCor training patients are
enough. (The CNN already tried transfer learning in section 2: ResNet18 pre-trained on ImageNet, 0.797.)

## Comparison with published results

Same task and metric (CirCor, Present/Unknown/Absent, WA 5/3/1):

| Work | Protocol | WA |
|---|---|---|
| HearHeart (1st in the Challenge) | 5-fold CV on public data / hidden test | 0.793 ± 0.03 / 0.780 |
| CUED_Acoustics (2nd) | 5-fold CV / hidden test | 0.798 / 0.776 |
| HearTech+ (2nd) | 5-fold CV / hidden test | 0.81 / 0.776 |
| PathToMyHeart (4th) | single held-out split / hidden test | 0.780 / 0.771 |
| Niizumi et al. 2024 (M2D) | 65/10/25 split, mean of 15 runs | 0.832 |
| **this project** | 5-fold CV (CNN) / single 142-patient test (CNN, RNN) | 0.773 / 0.859, 0.844 |

The hidden test of the Challenge (top 0.78) is the non-public 40% of CirCor and is not directly comparable.
Sources: [Challenge results](https://moody-challenge.physionet.org/2022/results/),
[Reyna et al. 2023](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324),
[HearHeart](https://physionet.org/files/challenge-2022/1.0.0/papers/CinC2022-165.pdf),
[CUED_Acoustics](https://pmc.ncbi.nlm.nih.gov/articles/PMC11588198/),
[HearTech+](https://physionet.org/files/challenge-2022/1.0.0/papers/CinC2022-439.pdf),
[PathToMyHeart](https://arxiv.org/abs/2305.16691),
[Niizumi et al.](https://arxiv.org/html/2404.17107v1).

## Limitations

- **One test split of 142 patients**: the 95% interval is about ±0.07.
- **Unknown is rarely right.** It is a recording-quality label, not a sound; the models split those patients
  between Present and Absent.
- **Patients with fewer recordings and infants score lower** (first CNN: test WA 0.76 with 1-3 recordings
  against 0.90 with 4; 0.72 for infants). A hidden set with fewer recordings per patient would score lower.
- **The RNN has no cross-validation estimate**, for lack of time (its 400/200-step GRUs train on the CPU);
  its fairer estimate is the mean validation WA over 3 seeds.
- **Training is not bit-for-bit reproducible across devices** (CUDA, Apple GPU, CPU); the seed changes a
  run's validation WA by about 0.02.
- **Checks for leakage and shortcuts**: no child in two subsets; no duplicated audio across children;
  statistics from training patients only; classifiers that only see metadata (age, sex, campaign, number
  and length of recordings) score 0.46-0.55, like always predicting Present; the reproduced first CNN
  gives the same test probabilities as the original run (to 1e-5).

## Repository structure

```
.
├── data/            dataset and caches (not versioned)
├── docs/            project statement
├── models/
│   ├── hparam/      final models: cnn/ and rnn/, 3 networks each        <- results above
│   ├── transfer/    RNN pre-trained on PhysioNet 2016
│   ├── rnn/         RNN experiments of section 3 (one checkpoint per run) and their recurrent-only ensemble
│   └── crnn_specaug_seed*.pt, final_ensemble.json   first final CNN (section 2)
├── notebooks/       ml2_heart_murmur_final.ipynb (walkthrough of the whole project)
├── results/
│   ├── hparam/      search tables (stage1.csv, stage2.csv), final.json, test metrics of the final models
│   ├── transfer/    pre-training history
│   ├── rnn/         RNN experiments (experiments.csv, ensembles.csv, histories), first final RNN on test
│   ├── cv/          5-fold cross-validation (first CNN and final CNN configuration)
│   ├── experiments.csv, ensembles.csv, histories/, figures/   CNN experiments, first final CNN
│   └── data_summary.csv                                        data exploration (src/eda.py)
├── splits/          patient split (train/val/test) and the 5 cross-validation folds
├── src/
│   ├── data.py, features.py, preprocess.py   recordings, labels, split, log-mel, cache
│   ├── evaluate.py        weighted accuracy, confusion matrix, window -> patient, bootstrap interval
│   ├── models.py          2D CNN, 1D CNN, CRNN, ResNet18, recurrent classifier
│   ├── train.py, experiments.py, final_evaluation.py   CNN experiments (section 2)
│   ├── rnn.py             RNN experiments (section 3)
│   ├── fasttrain.py       training with the windows in (GPU) memory, used by the search and the CV
│   ├── hparam.py          hyperparameter search, final models, test
│   ├── transfer.py        pre-training on PhysioNet 2016
│   ├── cv.py, aggregation.py   cross-validation, aggregation rules
│   ├── predict.py         predictions on the hidden data
│   └── eda.py, plots.py   figures
└── submission/      predictions on the hidden data
```

## Deliverables

Submitted on Moodle by 30 November 2026, 23:59: code with instructions (this repository, without the
dataset), slides (PDF), predictions on the hidden data (`.csv`), self-assessment form. Presentations on
3 and 10 December 2026.
