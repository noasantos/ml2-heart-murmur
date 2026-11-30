# Slides (10-minute presentation, 3 and 10 December 2026)

- **PDF to submit:** `ml2_heart_murmur_slides.pdf` (10 slides, 1920×1080; no appendix: the group limit is 10 slides).
- **Live deck (with animations, speaker notes, editable):** the claude.ai Slides artifact
  “Heart murmur detection — ML II” (private to Noa; share it from the page). It can also export PDF/PPTX
  (Share › Export).
- **Speaker notes:** `falas_slides.md` (also inside each slide).

## Structure and who presents

| Chapter | Slides | Who | Time |
|---|---|---|---|
| 01 Listen: task and metric, signal, window → child + protocol | 1–4 | Noa | ~2.5 min |
| 02 See: CNN experiments, CRNN, search vs CV + CNN result | 5–7 | Telma | ~2.5 min |
| 03 Remember: RNN experiments, search + transfer learning, final RNN | 8–9 | Yunnie | ~2 min |
| 04 Judge: comparison, limitations, future work | 10 | Noa, then one line each | ~1.5 min |

## Rebuild

Every number comes from `results/`, `splits/` or `slides/data/`. RNN experiments:
`slides/data/rnn_experiments.csv` (results/rnn/experiments.csv of the RNN reproduction, commit 8007415).
Final models of both classifiers: `slides/data/hparam/` (copy of `results/hparam/` from branch
`experiments/final-cleanup`, commit 76aa291) and `slides/data/final.json`. Test numbers appear only for the
two final models (CNN: original 3 × CRNN, chosen by 5-fold CV; RNN: c09 bi-GRU, chosen on validation, no CV).

```bash
.venv/bin/python slides/scripts/extract_signal.py   # real PCG excerpts -> slides/data/signal.json (needs data/circor)
.venv/bin/python slides/scripts/render_images.py    # log-mel PNGs -> slides/assets/
python3 slides/scripts/build_deck.py                # deck source -> slides/deck/project/, notes -> falas_slides.md
python3 slides/scripts/render_pdf.py --check        # layout check: content must end above y 900 on every slide
python3 slides/scripts/render_pdf.py                # PDF via headless Brave/Chrome
```

`slides/data/assets.json` maps the uploaded log-mel images (`/_blob/…` in the deck) to the local PNGs.

## Design

Warm paper (#F2EDE4) and ink (#17151C), signal red accent. Instrument Serif for headlines and hero
numbers, Geist for text, Geist Mono for labels. Fixed colours on every chart: Present #D23F2A,
Unknown #D0900F, Absent #3466A8 (validated for colour-vision deficiency; always direct-labelled),
CNN #008F82, RNN #8A3FA0.
