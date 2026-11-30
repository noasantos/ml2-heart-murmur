"""Render the deck to PDF locally (headless Brave/Chrome), the same HTML/CSS the Slides page shows.

Joins project/deck.css and every slide in deck.json order into one page (as the Slides
viewer does), maps /_blob/<id> images to the local files in slides/assets/, shows every
fragment, and prints one 1920x1080 page per slide.

    python3 slides/scripts/render_pdf.py [--out slides/ml2_heart_murmur_slides.pdf]
"""
import argparse
import html
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DECK = ROOT / "slides" / "deck" / "project"
BUILD = ROOT / "slides" / "build"
BROWSERS = [
    "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
]

VIEWER_CSS = """
* { margin: 0 }
@page { size: 1920px 1080px; margin: 0 }
html, body { background: #555 }
body { font: 32px/1.2 sans-serif }
body > section { width: 1920px !important; height: 1080px !important; overflow: hidden !important; box-sizing: border-box !important; position: relative; isolation: isolate; break-after: page; page-break-after: always }
section[hidden], aside, noscript { display: none !important }
h1 { font-size: 96px; font-weight: 600 }
h2 { font-size: 64px; font-weight: 600 }
h3 { font-size: 44px; font-weight: 600 }
p, li, h1, h2, h3, td, th { overflow-wrap: break-word; text-wrap: pretty }
table { width: 100%; border-collapse: separate; border-spacing: 0; border: solid #0003; border-width: 2px 0 0 2px }
th, td { padding: .35em .6em; text-align: left; border: solid #0003; border-width: 0 2px 2px 0 }
x-shape, x-icon, x-embed { display: block }
x-shape[kind=ellipse] { border-radius: 50% }
x-shape[kind=arrow-right] { clip-path: polygon(0 35%, 60% 35%, 60% 0, 100% 50%, 60% 100%, 60% 65%, 0 65%) }
x-icon[name=Check]::before { content: "✓"; font-size: 32px; font-weight: 700; line-height: 36px }
.cover-wave { z-index: -1 }
*, *::before, *::after { animation: none !important; transition: none !important }
.fragment { opacity: 1 !important; transform: none !important }
"""


MEASURE_JS = r"""
document.fonts.ready.then(() => setTimeout(() => {
  const res = {fonts: [...new Set([...document.fonts].filter(f => f.status === 'loaded').map(f => f.family))], slides: []};
  for (const s of document.querySelectorAll('body > section')) {
    const o = s.getBoundingClientRect(), foot = s.querySelector('.foot'), probs = [];
    let bottom = 0;
    const els = [...s.querySelectorAll('p,h1,h2,h3,img,svg,table,x-shape,div')].filter(e => !(foot && foot.contains(e)) && !e.closest('.cover-wave') && e !== foot);
    for (const e of els) {
      const r = e.getBoundingClientRect(); if (!r.height || !r.width) continue;
      const b = r.bottom - o.top, x = r.right - o.left;
      if (b > bottom) bottom = Math.round(b);
      if (x > 1793) probs.push('past right edge: ' + (e.textContent || e.tagName).trim().slice(0, 40));
    }
    if (foot && bottom > 900) probs.push('content reaches y ' + bottom + ' (footer band starts at 920)');
    if (!foot && bottom > 1000) probs.push('content reaches y ' + bottom);
    for (const e of s.querySelectorAll('p,td,th,.dp-val')) {
      if (e.scrollWidth > e.clientWidth + 2) probs.push('text wider than its box: ' + e.textContent.trim().slice(0, 40));
    }
    res.slides.push({id: s.id, bottom, problems: [...new Set(probs)]});
  }
  const pre = document.createElement('pre'); pre.id = 'measure'; pre.textContent = JSON.stringify(res); document.body.appendChild(pre);
}, 500));
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "slides" / "ml2_heart_murmur_slides.pdf"))
    ap.add_argument("--check", action="store_true", help="only measure layout (overflow past y 900, past x 1792, wide words)")
    args = ap.parse_args()
    idx = json.loads((DECK / "deck.json").read_text())
    assets = json.loads((ROOT / "slides" / "data" / "assets.json").read_text())
    blob_to_file = {url: (ROOT / "slides" / "assets" / f"{name}.png").as_uri() for name, url in assets.items()}
    fonts = "".join(f'<link rel="stylesheet" href="{f["href"]}">' for f in idx["faces"].values() if "href" in f)
    body = []
    for sid in idx["order"]:
        h = (DECK / "slides" / f"{sid}.html").read_text()
        for url, uri in blob_to_file.items():
            h = h.replace(f'src="{url}"', f'src="{uri}"')
        body.append(h)
    page = (f"<!doctype html><html><head><meta charset='utf-8'>{fonts}<style>{VIEWER_CSS}</style>"
            f"<style>{(DECK / 'deck.css').read_text()}</style></head><body>{''.join(body)}</body></html>")
    BUILD.mkdir(exist_ok=True)
    html_path = BUILD / "preview.html"
    html_path.write_text(page)
    browser = next(b for b in BROWSERS if Path(b).exists())
    if args.check:
        mpath = BUILD / "measure.html"
        mpath.write_text(page.replace("</body>", f"<script>{MEASURE_JS}</script></body>"))
        dom = subprocess.run([browser, "--headless=new", "--disable-gpu", "--virtual-time-budget=15000",
                              "--allow-file-access-from-files", "--dump-dom", mpath.as_uri()],
                             check=True, capture_output=True, text=True).stdout
        res = json.loads(html.unescape(re.search(r'<pre id="measure">(.*?)</pre>', dom, re.S).group(1)))
        print("web fonts loaded:", res["fonts"])
        bad = [r for r in res["slides"] if r["problems"]]
        for r in res["slides"]:
            print(f'  {r["id"]:14s} bottom {r["bottom"]:4d}  {"; ".join(r["problems"]) or "ok"}')
        raise SystemExit(1 if bad else 0)
    subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--run-all-compositor-stages-before-draw",
                    "--virtual-time-budget=15000", "--allow-file-access-from-files", f"--print-to-pdf={args.out}", html_path.as_uri()],
                   check=True, capture_output=True)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
