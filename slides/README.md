# Slides (10-minute presentation, 3 and 10 December 2026)

- **PDF to submit:** `ml2_heart_murmur_slides.pdf` (13 slides + 4 appendix slides, 1920×1080).
- **Live deck (with animations, speaker notes, editable):** the claude.ai Slides artifact
  “Heart murmur detection — ML II” (private to Noa; share it from the page). It can also export PDF/PPTX
  (Share › Export).
- **Speaker notes:** `falas_slides.md` (also inside each slide).

## Structure and who presents

| Chapter | Slides | Who | Time |
|---|---|---|---|
| 01 Listen: task, metric, signal, window → patient, protocol | 1–5 | Noa | ~3 min |
| 02 See: CNN experiments, CRNN, CNN result | 6–8 | Telma | ~2.5 min |
| 03 Remember: RNN cells, tuning, RNN result | 9–11 | Yunnie | ~2.5 min |
| 04 Judge: how to read the numbers, takeaways | 12–13 | Noa, then one line each | ~1.5 min |

## Rebuild

Every number comes from `results/`, `splits/` or `slides/data/`. RNN experiments:
`slides/data/rnn_experiments.csv` (results/rnn/experiments.csv of the RNN reproduction, commit 8007415).
Final models of both classifiers: `slides/data/final.json`, marked *provisional* until the
hyperparameter search lands. No single-model or single-variant test number is shown.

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
