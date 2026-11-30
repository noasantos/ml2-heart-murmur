"""Render the log-mel images used on the slides -> slides/assets/*.png.

Reads slides/data/signal.json (from extract_signal.py). Both examples share one
colour scale, so their energy can be compared by eye.

    .venv/bin/python slides/scripts/render_images.py
"""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "slides" / "assets"
OUT.mkdir(parents=True, exist_ok=True)

# one hue, light -> dark: paper -> signal red -> deep oxblood
CMAP = LinearSegmentedColormap.from_list("paper_red", ["#F2EDE4", "#E9B7A6", "#D23F2A", "#7A1E12", "#2A0A06"])


def main():
    sig = json.loads((ROOT / "slides" / "data" / "signal.json").read_text())
    specs = {k: np.array(sig[k]["logmel"]) for k in ("present", "absent")}
    lo = min(np.percentile(s, 5) for s in specs.values())
    hi = max(np.percentile(s, 99.5) for s in specs.values())
    for name, s in specs.items():
        fig = plt.figure(figsize=(18, 3.6), dpi=100)  # 1800 x 360 px, shown at 900 x 180
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(s, origin="lower", aspect="auto", cmap=CMAP, vmin=lo, vmax=hi, interpolation="bilinear")
        ax.axis("off")
        path = OUT / f"logmel_{name}.png"
        fig.savefig(path)
        plt.close(fig)
        print("wrote", path)


if __name__ == "__main__":
    main()
