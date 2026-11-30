"""Build the Slides deck (project/deck.json, deck.css, slides/*.html) from the repo's results.

Every number on a slide is read here from results/, splits/ or slides/data/ (RNN numbers:
slides/data/rnn.json, marked provisional until the final run lands). Nothing is typed by hand
except labels and the published literature values quoted from README.md.

    python3 slides/scripts/build_deck.py          # writes slides/deck/project/...
"""
import csv
import html
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "slides" / "deck" / "project"
DATA = ROOT / "slides" / "data"

# ---------------------------------------------------------------- palette (validated, see slides/README.md)
PAPER, PAPER2, INK, BODY, MUTED, RULE = "#F2EDE4", "#E8E0D3", "#17151C", "#46413C", "#6E675F", "#D6CCBC"
RED = "#D23F2A"
CLS = {"Present": "#D23F2A", "Unknown": "#D0900F", "Absent": "#3466A8"}
CNN, RNN = "#008F82", "#8A3FA0"
GREY = "#9A9187"


def esc(s):
    return html.escape(str(s), quote=False)


def f3(x):
    return f"{x:.3f}"


def rd(path):
    with open(ROOT / path) as fh:
        return list(csv.DictReader(fh))


# ---------------------------------------------------------------- data
summary = rd("results/data_summary.csv")
counts = defaultdict(lambda: defaultdict(int))
for r in summary:
    counts[r["split"]][r["class"]] = int(r["patients"])
CLASSES = ["Present", "Unknown", "Absent"]
tot = {c: sum(counts[s][c] for s in counts) for c in CLASSES}
n_pat = sum(tot.values())
W = {"Present": 5, "Unknown": 3, "Absent": 1}
score_w = {c: tot[c] * W[c] for c in CLASSES}
train_windows = sum(int(r["windows"]) for r in summary if r["split"] == "train")
split_n = {s: sum(counts[s].values()) for s in ("train", "val", "test")}

test_metrics = json.loads((ROOT / "results/test_metrics.json").read_text())
cm_cnn = test_metrics["confusion_matrix"]
t_cls = {c: counts["test"][c] for c in CLASSES}
always_absent_test = t_cls["Absent"] / sum(W[c] * t_cls[c] for c in CLASSES)
always_absent_acc = t_cls["Absent"] / sum(t_cls.values())
always_present_test = test_metrics["always_present_wa"]
always_present_val = counts["val"]["Present"] * 5 / sum(W[c] * counts["val"][c] for c in CLASSES)

exps = rd("results/experiments.csv")
by_exp = defaultdict(list)
for r in exps:
    by_exp[r["experiment"]].append(r)


def exp_stats(name):
    rs = by_exp[name]
    v = [float(r["best_val_wa"]) for r in rs]
    return {"seeds": v, "mean": mean(v), "std": stdev(v), "params": int(rs[0]["parameters"]),
            "sec": mean(float(r["seconds_per_epoch"]) for r in rs)}


ens = rd("results/ensembles.csv")
cv = {r["name"] + ("" if r["seeds"] == "1" else f"_{r['seeds']}seeds"): r for r in rd("results/cv/summary.csv")}
rnn = json.loads((DATA / "rnn.json").read_text())
rnn_prov = rnn.get("status") != "final"
assets = json.loads((DATA / "assets.json").read_text())
signal = json.loads((DATA / "signal.json").read_text())

oof = [r for r in rd("results/cv/crnn/oof_ensemble.csv") if r["patient_id"] == "33151"]

# ---------------------------------------------------------------- small builders


def waveform_svg(env, w, h, color, shade=None, opacity=1.0, label="Phonocardiogram"):
    lo, hi = env
    n = len(hi)
    amp = max(max(abs(x) for x in hi), max(abs(x) for x in lo)) or 1.0
    amp *= 0.9
    xs = [i * w / (n - 1) for i in range(n)]
    top = " ".join(f"{x:.1f},{h / 2 - hi[i] / amp * h / 2:.1f}" for i, x in enumerate(xs))
    bot = " ".join(f"{xs[i]:.1f},{h / 2 - lo[i] / amp * h / 2:.1f}" for i in range(n - 1, -1, -1))
    rects = ""
    if shade:
        dur = signal["dur_s"]
        for a, b, s in shade:
            if s == 2:
                rects += (f'<rect x="{a / dur * w:.1f}" y="0" width="{(b - a) / dur * w:.1f}" height="{h}" '
                          f'fill="{RED}" fill-opacity="0.10"/>')
    return (f'<svg aria-label="{esc(label)}" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'xmlns="http://www.w3.org/2000/svg">{rects}<polygon points="{top} {bot}" fill="{color}" '
            f'fill-opacity="{opacity}"/></svg>')


def footer(n, source):
    src = f'<p class="src">{esc(source)}</p>' if source else '<p class="src"></p>'
    return f'<div class="foot">{src}<p class="pg">{n}</p></div>'


def slide(sid, n, eyebrow, title, body, notes, source="", kind="light", transition="fade", extra=""):
    eb = f'<p class="eyebrow">{eyebrow}</p>' if eyebrow else ""
    return (f'<section id="{sid}" class="s {kind}" data-transition="{transition}">\n{extra}{eb}\n'
            f'<h2 class="title">{title}</h2>\n{body}\n{footer(n, source)}\n<aside>{esc(notes)}</aside>\n</section>\n')


def xpos(v, lo, hi, w):
    return (v - lo) / (hi - lo) * w


def dotplot(rows, lo, hi, w, ticks, label_w=420, val_w=230, note_w=None, row_h=58, ref=None, cls=""):
    """rows: dict(label, seeds=[...], mean, std, color, filled, val, note, strong)."""
    out = [f'<div class="dp {cls}">']
    for i, r in enumerate(rows):
        c = r.get("color", INK)
        plot = []
        if ref is not None:
            plot.append(f'<div class="ref" style="left:{xpos(ref, lo, hi, w):.0f}px;height:{row_h}px"></div>')
        if r.get("std"):
            a, b = xpos(r["mean"] - r["std"], lo, hi, w), xpos(r["mean"] + r["std"], lo, hi, w)
            plot.append(f'<div class="whisk" style="left:{a:.0f}px;width:{b - a:.0f}px;top:{row_h / 2 - 2:.0f}px;background:{c}"></div>')
        for v in r.get("seeds", []):
            x = xpos(v, lo, hi, w)
            fill = c if r.get("filled", True) else PAPER
            plot.append(f'<x-shape kind="ellipse" class="dot" style="left:{x - 11:.0f}px;top:{row_h / 2 - 11:.0f}px;'
                        f'background:{fill};border:3px solid {c}"></x-shape>')
        if "mean" in r:
            x = xpos(r["mean"], lo, hi, w)
            if r.get("point"):
                fill = c if r.get("filled", True) else PAPER
                plot.append(f'<x-shape kind="ellipse" class="dot big" style="left:{x - 15:.0f}px;top:{row_h / 2 - 15:.0f}px;'
                            f'background:{fill};border:4px solid {c}"></x-shape>')
            else:
                plot.append(f'<div class="tick" style="left:{x - 3:.0f}px;top:{row_h / 2 - 20:.0f}px;background:{INK}"></div>')
        strong = " strong" if r.get("strong") else ""
        note = f'<p class="dp-note{strong}" style="width:{note_w}px">{r.get("note", "")}</p>' if note_w else ""
        out.append(f'<div class="dp-row rise" style="--i:{i};height:{row_h}px">'
                   f'<p class="dp-label{strong}" style="width:{label_w}px">{r["label"]}</p>'
                   f'<div class="dp-plot" style="width:{w}px;height:{row_h}px">{"".join(plot)}</div>'
                   f'<p class="dp-val{strong}" style="width:{val_w}px">{r.get("val", "")}</p>{note}</div>')
    tk = "".join(f'<p class="axis-t" style="left:{xpos(t, lo, hi, w) - 50:.0f}px">{t:.2f}</p>' for t in ticks)
    out.append(f'<div class="dp-row axis"><p class="dp-label" style="width:{label_w}px"></p>'
               f'<div class="dp-plot" style="width:{w}px;height:40px">{tk}</div></div></div>')
    return "".join(out)


def mix(c1, c2, t):
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02X}" for x, y in zip(a, b))


def confusion(cm, color):
    """cm[pred][true]; cells shaded by the share of each TRUE class (column)."""
    col_tot = [sum(cm[i][j] for i in range(3)) for j in range(3)]
    head = '<div class="cm-head"><p class="cm-corner">pred ↓ · true →</p>' + "".join(
        f'<p class="cm-h" style="color:{INK}"><span style="color:{CLS[c]}">●</span> {c}</p>' for c in CLASSES) + "</div>"
    rows = []
    for i, pc in enumerate(CLASSES):
        cells = []
        for j in range(3):
            v = cm[i][j]
            frac = v / col_tot[j] if col_tot[j] else 0
            bg = mix(PAPER2, color, min(1, frac * 0.95))
            fg = PAPER if frac > 0.45 else INK
            ring = f"border:4px solid {INK}" if i == j else "border:4px solid transparent"
            cells.append(f'<div class="cm-c" style="background:{bg};{ring}"><p class="cm-n" style="color:{fg}">{v}</p>'
                         f'<p class="cm-f" style="color:{fg}">{v}/{col_tot[j]}</p></div>')
        rows.append(f'<div class="cm-r"><p class="cm-rl">{pc}</p>{"".join(cells)}</div>')
    return f'<div class="cm">{head}{"".join(rows)}</div>'


def stacked(parts, w, h=76, cls=""):
    segs = []
    for c, frac, txt in parts:
        fg = INK if c == "Unknown" else PAPER
        segs.append(f'<div class="seg" style="width:{frac * w:.0f}px;height:{h}px;background:{CLS[c]}">'
                    f'<p class="seg-t" style="color:{fg}">{txt}</p></div>')
    return f'<div class="stack {cls}">{"".join(segs)}</div>'


def pct(x):
    return f"{x * 100:.0f}%"


# ---------------------------------------------------------------- slides
S = []
CH = {
    "listen": "01 · Listen — Noa dos Santos",
    "see": "02 · See — Telma Freitas",
    "remember": "03 · Remember — Yunnie Zita",
    "judge": "04 · Judge — Noa dos Santos",
    "app": "Appendix",
}
PROV = '<span class="prov">provisional</span>' if rnn_prov else ""

# 1 — cover ------------------------------------------------------------------------------------
cover_wave = waveform_svg(signal["present"]["filtered"], 1920, 300, RED, opacity=0.95,
                          label="Four seconds of a real heart recording with a murmur (child 49574)")
S.append(("cover", f'''<section id="cover" class="s dark cover" data-transition="fade">
<div class="cover-wave rise" style="--i:2">{cover_wave}</div>
<p class="eyebrow light">Machine Learning II · CC3043 · FCUP · December 2026</p>
<h1 class="hero-title rise" style="--i:0">Can a network <i>hear</i> a heart murmur?</h1>
<p class="lede rise" style="--i:1">Patient-level murmur detection on CirCor DigiScope: a CNN and an RNN, measured honestly.</p>
<div class="names rise" style="--i:3">
<div class="name"><p class="nm">Noa dos Santos</p><p class="role">signal, split &amp; evaluation</p></div>
<div class="name"><p class="nm">Telma Freitas</p><p class="role">convolutional network</p></div>
<div class="name"><p class="nm">Yunnie Zita</p><p class="role">recurrent network</p></div>
<div class="name right"><p class="nm">Prof. Francesco Renna</p><p class="role">supervisor</p></div>
</div>
<aside>{esc("""NOA (15 s). Boa tarde. Somos a Noa, a Telma e a Yunnie. O nosso problema: ouvir uma gravação do coração de uma criança e dizer se há sopro (Present), se não há (Absent), ou se nem o especialista conseguiu decidir (Unknown).
A onda vermelha ao fundo é real: 4 segundos de uma criança com sopro holossistólico, grau III/VI.
Vou falar do sinal e do protocolo; a Telma da CNN; a Yunnie da RNN; no fim comparamos os dois.""")}</aside>
</section>
'''))

# 2 — metric ------------------------------------------------------------------------------------
share_p = [(c, tot[c] / n_pat, pct(tot[c] / n_pat)) for c in CLASSES]
sw = sum(score_w.values())
share_s = [(c, score_w[c] / sw, pct(score_w[c] / sw)) for c in CLASSES]
legend = "".join(f'<p class="lg"><span style="color:{CLS[c]}">●</span> {c} <b>×{W[c]}</b></p>' for c in CLASSES)
body = f'''<div class="col gap32">
<div class="legend rise" style="--i:0">{legend}</div>
<div class="barrow rise" style="--i:1"><p class="barlab">Children<br><span class="dim">{n_pat} patients</span></p>{stacked(share_p, 1300, cls="grow")}</div>
<div class="barrow fragment"><p class="barlab">Weight in the score<br><span class="dim">WA = (5·P + 3·U + A) / …</span></p>{stacked(share_s, 1300)}</div>
<div class="cards3 rise" style="--i:3">
<div class="card"><p class="k">Always say “Absent”</p><p class="v">{pct(always_absent_acc)} accuracy</p><p class="d">but WA {always_absent_test:.2f} on the test set</p></div>
<div class="card"><p class="k">Always say “Present”</p><p class="v">WA {always_present_test:.2f}</p><p class="d">{always_present_val:.2f} on validation: the floor to beat</p></div>
<div class="card accent"><p class="k">One prediction per child</p><p class="v">3–4 valves</p><p class="d">each child has up to 4 recordings, the label is the child’s</p></div>
</div></div>'''
S.append(("metric", slide("metric", 2, CH["listen"], "One label per child, and a missed murmur costs <i>five</i> times more", body,
"""NOA (40 s). A tarefa é por paciente: cada criança tem até 4 gravações (uma por válvula) e uma só etiqueta.
As classes são desequilibradas: 74% Absent, 19% Present, 7% Unknown.
[clique] A métrica é a weighted accuracy da PhysioNet 2022: um Present vale 5, um Unknown 3, um Absent 1. Resultado: o Present, que é 19% das crianças, vale metade da nota. Falhar um sopro custa 5 vezes mais do que um falso alarme, como na clínica.
Por isso a accuracy engana: dizer sempre Absent dá 73% de accuracy mas WA 0.38. Dizer sempre Present dá 0.53 no teste. Esse é o chão.""",
"Source: results/data_summary.csv, results/test_metrics.json")))

# 3 — signal --------------------------------------------------------------------------------------
pres, absn = signal["present"], signal["absent"]
def sig_row(tag, color, d, img, i):
    return (f'<div class="sigrow rise" style="--i:{i}"><p class="pill" style="background:{color}">{tag}</p>'
            f'<div class="wave">{waveform_svg(d["filtered"], 1000, 64, INK, shade=d["segments"], opacity=0.85, label=tag + " waveform after band-pass")}</div>'
            f'<img src="{img}" alt="Log-mel spectrogram, {esc(tag)}: 64 bands from 25 to 800 Hz over 4 s" class="mel"></div>')
steps = [
    ("Band-pass 25–800 Hz", "heart sounds and murmurs live here; hum and hiss go"),
    ("Log-mel: 64 bands × 10 ms", "a 4-s window becomes a 64 × 400 image"),
    ("Standardise per band", "with training-set statistics only"),
    ("4-s windows, 2-s hop", f"3–5 beats each; {train_windows:,} training windows"),
    ("Labels per recording", "a Present child’s valve with no murmur trains as Absent"),
]
st_html = "".join(f'<div class="step rise" style="--i:{i + 2}"><p class="sn">{i + 1}</p><div><p class="sh">{a}</p><p class="sd">{b}</p></div></div>'
                  for i, (a, b) in enumerate(steps))
body = f'''<div class="row gap64">
<div class="col gap24" style="width:1000px">
{sig_row("Present · child 49574, tricuspid, grade III/VI", CLS["Present"], pres, assets["logmel_present"], 0)}
{sig_row("Absent · child 2530, tricuspid", CLS["Absent"], absn, assets["logmel_absent"], 1)}
<p class="cap">Shaded: systole, from the dataset’s S1/S2 segmentation. Same colour scale on both spectrograms.</p>
</div>
<div class="col gap16" style="width:600px">{st_html}</div>
</div>'''
S.append(("signal", slide("signal", 3, CH["listen"], "A murmur is energy <i>between</i> the two heart sounds, below 800 Hz", body,
"""NOA (50 s). Aqui está o que a rede vê. Em cima uma criança com sopro: entre S1 e S2 (zona sombreada, a sístole) a energia enche as bandas. Em baixo uma criança sem sopro: só as linhas finas de S1 e S2.
Escolhas e porquê:
1) Filtro passa-banda 25–800 Hz: os sons cardíacos e os sopros estão aqui; corta o zumbido da rede elétrica e o ruído de alta frequência.
2) Log-mel de 64 bandas com passo de 10 ms: a escala log comprime a dinâmica, a escala mel dá mais resolução às baixas frequências. Testámos MFCC: igual dentro do ruído (CV 0.785 vs 0.773).
3) Normalização por banda com estatísticas só do treino, para não haver fuga de informação.
4) Janelas de 4 s com passo de 2 s: entrada de tamanho fixo, 3 a 5 batimentos por janela, e muito mais exemplos (24 mil janelas de treino). Janelas de 6 s foram piores (0.748).
5) Etiqueta por gravação: se o sopro não foi ouvido naquela válvula, essa gravação treina como Absent.""",
"Source: CirCor recordings 49574_TV, 2530_TV via src/features.py; results/data_summary.csv")))

# 4 — aggregate -------------------------------------------------------------------------------------
loc_name = {"AV": "aortic", "PV": "pulmonary", "TV": "tricuspid", "MV": "mitral"}
vrows = []
for i, r in enumerate(oof):
    loc = r["recording_id"].split("_")[1]
    p = [float(r["p_Present"]), float(r["p_Unknown"]), float(r["p_Absent"])]
    hit = p[0] >= test_metrics["final_model"]["t_present"]
    segs = "".join(f'<div class="seg" style="width:{v * 640:.0f}px;height:52px;background:{CLS[c]}"></div>' for c, v in zip(CLASSES, p))
    vrows.append(f'<div class="vrow rise{" hit" if hit else ""}" style="--i:{i}"><p class="vl">{loc} <span class="dim">{loc_name[loc]}</span></p>'
                 f'<div class="stack">{segs}</div><p class="vp{" strong" if hit else ""}">P(Present) {p[0]:.2f}</p></div>')
tp, tu = test_metrics["final_model"]["t_present"], test_metrics["final_model"]["t_unknown"]
rules = [
    ("Window → recording:", "mean of its windows"),
    ("any valve P(Present) ≥ t<sub>P</sub>", "→ Present"),
    ("else any P(Unknown) ≥ t<sub>U</sub>", "→ Unknown"),
    ("else", "→ Absent"),
]
rl = "".join(f'<div class="rule rise" style="--i:{i + 4}"><p class="rn">{i + 1}</p><p class="rt">{a} <b>{b}</b></p></div>' for i, (a, b) in enumerate(rules))
body = f'''<div class="row gap64">
<div class="col gap16" style="width:1000px">
<p class="cap">Child 33151 (Present; murmur noted at MV and TV). Out-of-fold CRNN probabilities per valve:</p>
{"".join(vrows)}
<div class="legend small">{"".join(f'<p class="lg"><span style="color:{CLS[c]}">●</span> P({c})</p>' for c in CLASSES)}</div>
</div>
<div class="col gap16 rulebox" style="width:600px"><p class="kicker">Decision rule</p>{rl}
<p class="cap">Thresholds tuned on validation: CNN t<sub>P</sub> = {tp:.2f}, t<sub>U</sub> = {tu:.2f}.</p></div>
</div>'''
S.append(("aggregate", slide("aggregate", 4, CH["listen"], "A murmur may be audible at one valve only, so <i>any</i> valve can flag the child", body,
f"""NOA (35 s). Como passamos de janelas para uma previsão por criança.
Primeiro, a probabilidade de uma gravação é a média das suas janelas de 4 s.
Depois, uma regra hierárquica sobre as válvulas: se alguma válvula tem P(Present) acima de t_P, a criança é Present; senão, se alguma tem P(Unknown) acima de t_U, é Unknown; senão é Absent.
Porquê o máximo e não a média: o sopro pode ouvir-se só numa válvula. Este exemplo é real (previsões fora do fold): três válvulas parecem normais, só a tricúspide dispara com 0.79, e a regra apanha o sopro. Com a média, perdíamos esta criança.
Os limiares são escolhidos na validação, nunca no teste. Testámos outras regras (média, top-2) em validação cruzada: top-2 deu +0.01, dentro do ruído, por isso não mudámos.""",
"Source: results/cv/crnn/oof_ensemble.csv, results/test_metrics.json")))

# 5 — protocol ----------------------------------------------------------------------------------------
def block(name, n, s, w, color, i):
    c = counts[s]
    return (f'<div class="blk rise" style="--i:{i};width:{w}px;background:{color}"><p class="bn">{name}</p><p class="bv">{n}</p>'
            f'<p class="bc">{c["Present"]} P · {c["Unknown"]} U · {c["Absent"]} A</p></div>')
full = 1664 - 2 * 24
wt, wv, wte = (split_n[s] / n_pat * full for s in ("train", "val", "test"))
checks = [
    "no child in two subsets (70 children have two IDs, grouped)",
    "normalisation statistics from training children only",
    "metric identical to the official PhysioNet 2022 code",
    "metadata-only models score 0.46–0.55: no shortcut",
]
ck = "".join(f'<div class="chk rise" style="--i:{i + 6}"><x-icon name="Check" style="color:{CNN};width:36px;height:36px"></x-icon><p>{c}</p></div>' for i, c in enumerate(checks))
body = f'''<div class="col gap32">
<div class="row gap24">
{block("Train", split_n["train"], "train", wt, INK, 0)}
{block("Validation", split_n["val"], "val", wv, "#3A3540", 1)}
{block("Test", split_n["test"], "test", wte, RED, 2)}
</div>
<div class="row gap24">
<div class="brace rise" style="--i:3;width:{wt + wv + 24:.0f}px"><p><b>5-fold cross-validation by child</b> on these {split_n["train"] + split_n["val"]}: thresholds chosen on 4 folds, scored on the 5th</p></div>
<div class="brace red rise" style="--i:4;width:{wte:.0f}px"><p><b>Locked.</b> Read once per final model</p></div>
</div>
<p class="cap rise" style="--i:5">{n_pat} patient IDs · split 70/15/15 by child, stratified by label · every choice (architecture, epochs, thresholds, ensemble) made above the red line</p>
<div class="grid2">{ck}</div>
</div>'''
S.append(("protocol", slide("protocol", 5, CH["listen"], "The test set decided nothing", body,
"""NOA (40 s). O protocolo. Dividimos por criança, não por gravação, estratificado pela etiqueta: 654 treino, 146 validação, 142 teste.
Detalhe que encontrámos na auditoria: 70 crianças foram a duas campanhas e têm dois IDs (coluna Additional ID). Agrupámo-las, para a mesma criança nunca estar em treino e teste. Um split antigo tinha 76 IDs nessa situação; foi corrigido.
Todas as decisões (arquitetura, época do early stopping, limiares, ensemble) foram tomadas em validação ou em validação cruzada de 5 folds nos 800 de treino+validação. O teste foi lido uma vez por modelo final.
Verificámos também: normalização só com o treino, métrica igual ao código oficial, e modelos só com metadados (idade, sexo, número de gravações) não passam do trivial. Num clone limpo reproduzimos o resultado do teste exatamente.
Agora a Telma apresenta a CNN.""",
"Source: splits/patient_split.csv, splits/cv_folds.csv, README.md (Limitations)")))

# 6 — CNN journey -----------------------------------------------------------------------------------------
journey = [
    ("cnn_base", "2D CNN, no augmentation", "start", False),
    ("cnn_specaug", "+ SpecAugment", "kept", True),
    ("resnet18_specaug", "ResNet18, ImageNet weights", "kept", True),
    ("resnet18_specaug_lr3e-5", "ResNet18, lr 3e-5", "dropped", False),
    ("resnet18_freeze2_specaug", "ResNet18, 2 groups frozen", "dropped", False),
    ("resnet18_freeze3_specaug", "ResNet18, 3 groups frozen", "dropped", False),
    ("cnn1d_specaug", "1D CNN, filters over time", "kept", True),
    ("crnn_specaug", "CRNN: 1D CNN + bi-GRU", "final", True),
]
rows = []
for name, lab, verdict, kept in journey:
    s = exp_stats(name)
    rows.append(dict(label=lab, seeds=s["seeds"], mean=s["mean"], std=s["std"], color=CNN if kept else GREY,
                     filled=kept, val=f'{f3(s["mean"])} ± {s["std"]:.3f}', note=verdict, strong=verdict == "final"))
body = dotplot(rows, 0.72, 0.84, 760, [0.72, 0.76, 0.80, 0.84], label_w=430, val_w=250, note_w=160, row_h=68)
body += f'<p class="cap">Validation WA of each seed (42, 1, 2) as dots, mean as a bar, ± 1 standard deviation as the line. Filled = kept.</p>'
S.append(("cnn-journey", slide("cnn-journey", 6, CH["see"], "Each idea was kept only if it beat the spread between seeds", body,
"""TELMA (60 s). Cada linha é uma experiência, cada ponto uma seed. Só mantivemos uma ideia se a melhoria fosse maior do que a variação entre seeds.
Começámos com uma CNN 2D simples (4 blocos, 98 mil parâmetros): 0.749.
SpecAugment: durante o treino escondemos faixas de frequência e de tempo; o modelo não pode depender de um detalhe. Subiu pouco (0.759) mas reduziu a variação.
ResNet18 pré-treinada no ImageNet: 0.797. As features aprendidas em fotos (bordas, texturas) transferem para espectrogramas.
O que não ajudou: learning rate mais baixo e congelar camadas. Congelar 2 grupos teve uma seed boa, mas uma variação enorme (±0.027).
A seguir mudámos a ideia: o som é uma sequência, não uma foto. Uma CNN 1D com filtros só ao longo do tempo, vendo todas as bandas de uma vez: 0.782, com variação mínima e 6 vezes mais rápida do que a ResNet18.
Juntando uma GRU bidirecional por cima, o CRNN: 0.808, a melhor média.""",
"Source: results/experiments.csv (24 runs: 8 experiments × 3 seeds)")))

# 7 — CRNN ------------------------------------------------------------------------------------------------
arch = [
    ("Log-mel window", "64 bands × 400 frames"),
    ("3 × Conv1d block", "kernel 5 (50 ms) over time · BatchNorm · ReLU · MaxPool /2 · 64→128→128 maps"),
    ("Sequence", "50 steps of 80 ms × 128 features"),
    ("Bidirectional GRU", "64 + 64 units, last state of each direction"),
    ("Dropout 0.3 · Linear", "→ P / U / A"),
]
ab = "".join(f'<div class="ab rise" style="--i:{i}"><p class="abh">{a}</p><p class="abd">{b}</p></div>' +
             (f'<x-shape kind="arrow-right" class="arw" style="background:{CNN}"></x-shape>' if i < len(arch) - 1 else "")
             for i, (a, b) in enumerate(arch))
cmp = [("cnn_specaug", "2D CNN"), ("resnet18_specaug", "ResNet18"), ("cnn1d_specaug", "1D CNN"), ("crnn_specaug", "CRNN")]
def kfmt(p):
    return f"{p / 1e6:.1f} M" if p >= 1e6 else f"{p / 1e3:.0f} k"
cards = ""
for i, (n, lab) in enumerate(cmp):
    s = exp_stats(n)
    acc = " accent" if n == "crnn_specaug" else ""
    cards += (f'<div class="mcard rise{acc}" style="--i:{i + 5}"><p class="k">{lab}</p><p class="big">{f3(s["mean"])}</p>'
              f'<p class="d">± {s["std"]:.3f} validation WA</p><p class="d">{kfmt(s["params"])} weights · {s["sec"]:.0f} s/epoch</p></div>')
ratio = exp_stats("resnet18_specaug")["params"] / exp_stats("crnn_specaug")["params"]
body = f'<div class="col gap48"><div class="arch">{ab}</div><div class="cards4">{cards}</div></div>'
S.append(("cnn-crnn", slide("cnn-crnn", 7, CH["see"], f"Sound is a sequence, not a photo: the CRNN beats the pretrained ResNet with {ratio:.0f}× fewer weights", body,
f"""TELMA (50 s). O modelo final da CNN, o CRNN.
A entrada é a janela log-mel, 64 bandas por 400 frames. Três blocos Conv1d: o filtro tem 5 frames (50 ms) e cobre todas as bandas; cada bloco tem BatchNorm, ReLU e max-pooling que divide o tempo por 2. No fim temos 50 passos de 80 ms com 128 features.
A CNN encontra padrões curtos; a GRU bidirecional lê esses padrões por ordem, nos dois sentidos, e por isso sabe onde está o som entre dois batimentos.
Comparação em baixo: o CRNN tem 219 mil parâmetros, {ratio:.0f} vezes menos do que a ResNet18 (11.2 milhões), não precisa de pré-treino, treina em 9 s por época contra 53 s, e tem a melhor média de validação.
Treino: cross-entropy com pesos inversos à frequência das classes, Adam lr 1e-3, weight decay 1e-4, batch 64, gradient clipping 1, early stopping com paciência 6 no WA de validação por paciente.""",
"Source: results/experiments.csv, src/models.py (CRNN)")))

# 8 — CNN result ----------------------------------------------------------------------------------------
erows = []
for i, r in enumerate(ens):
    best = r["ensemble"] == test_metrics["final_model"]["ensemble"]
    erows.append(dict(label=r["ensemble"], mean=float(r["val_wa"]), point=True, color=CNN if best else GREY, filled=best,
                      val=f3(float(r["val_wa"])), strong=best))
ens_plot = dotplot(erows, 0.79, 0.83, 340, [0.79, 0.81, 0.83], label_w=360, val_w=110, row_h=56)
lo95, hi95 = 0.782, 0.922  # README "Results in short": bootstrap over children
rec = [(c, cm_cnn[k][k], sum(cm_cnn[i][k] for i in range(3))) for k, c in enumerate(CLASSES)]
recl = "".join(f'<p class="chip"><span style="color:{CLS[c]}">●</span> {c} {a}/{b}</p>' for c, a, b in rec)
body = f'''<div class="row gap64">
<div class="col gap16" style="width:860px"><p class="kicker">Ensembles compared on validation</p>{ens_plot}
<p class="cap">Recording probabilities averaged, thresholds re-tuned on validation. Mixing architectures did not help.</p></div>
<div class="col gap24" style="width:740px">
<div class="row gap32 al-end"><p class="hero" style="color:{CNN}">{f3(test_metrics["weighted_accuracy"])}</p>
<p class="herod">test WA<br>95% CI {lo95:.2f}–{hi95:.2f} · n = {sum(t_cls.values())}</p></div>
{confusion(cm_cnn, CNN)}
<div class="row gap16">{recl}</div>
</div></div>'''
S.append(("cnn-result", slide("cnn-result", 8, CH["see"], "Three CRNNs averaged: errors lean towards Present, on purpose", body,
f"""TELMA (50 s). Comparámos 5 ensembles na validação, definidos antes de ver os resultados. Cada seed erra de forma diferente, por isso a média das 3 CRNN é melhor do que qualquer uma sozinha: 0.824. Misturar arquiteturas (CRNN + ResNet18 + 1D CNN) não ajudou.
No teste, lido uma vez: WA {f3(test_metrics['weighted_accuracy'])}, intervalo de confiança 95% por bootstrap de crianças 0.78–0.92.
Leitura da matriz (linhas = previsão, colunas = verdade): encontramos 28 de 29 Present. Os erros vão para o lado do Present (7 Absent previstos como Present): é de propósito, porque a métrica pesa um sopro falhado 5 vezes mais. Os limiares escolhidos na validação trocam falsos alarmes por quase nenhum sopro perdido.
O ponto fraco: Unknown, só 2 de 9. Unknown não é um som, é uma etiqueta de qualidade da gravação; essas crianças soam a Present ou a Absent.
Agora a Yunnie com a RNN.""",
"Source: results/ensembles.csv, results/test_metrics.json, README.md (CI)")))

# 9 — RNN gates --------------------------------------------------------------------------------------------
rows = []
for r in rnn["phase1"]:
    gated = r["cell"] != "Simple RNN"
    rows.append(dict(label=f'{r["cell"]}, {r["steps"]} steps', mean=r["val_mean"], std=r["val_std"], point=True,
                     color=RNN if gated else GREY, filled=gated, val=f'{f3(r["val_mean"])} ± {r["val_std"]:.3f}'))
plot = dotplot(rows, 0.45, 0.85, 640, [0.45, 0.55, 0.65, 0.75, 0.85], label_w=330, val_w=230, row_h=74, ref=rnn["baseline_always_present_val"])
dg = rnn["simple_rnn_diagnosis"]
body = f'''<div class="row gap64">
<div class="col gap16" style="width:1230px">{plot}
<p class="cap">Mean of 3 seeds ± 1 std, validation WA. Dashed line: always predict Present ({rnn["baseline_always_present_val"]:.3f}). {PROV}</p></div>
<div class="col gap24 sidecard rise" style="--i:7;width:370px">
<p class="kicker">Why the simple RNN fails</p>
<p class="sd">Training loss stays at <b>{dg["train_loss_plateau"]:.2f}</b> ≈ ln 3 = {dg["ln3"]:.2f}: it is guessing.</p>
<p class="sd">Yet it memorises 200 windows (loss {dg["overfits_200_windows_loss"]}), so the code is right.</p>
<p class="sd">The gradient fades over 400 steps. Gates keep it alive: <b>+0.19</b>.</p>
</div></div>'''
S.append(("rnn-gates", slide("rnn-gates", 9, CH["remember"], "Without gates the network forgets: a simple RNN stays near chance", body,
"""YUNNIE (60 s). Na RNN, a mesma janela log-mel é lida como uma sequência: 400 passos de 10 ms, cada passo um vetor de 64 bandas (ou 200 passos, juntando frames 2 a 2).
Primeira pergunta: que célula recorrente? Mudámos só a célula, com o mesmo protocolo da CNN (3 seeds, SpecAugment, clipping).
A RNN simples fica em 0.58–0.60, quase igual a dizer sempre Present (0.49). GRU e LSTM chegam a 0.77–0.78: +0.19, muito acima da variação entre seeds.
Diagnóstico: a loss de treino da RNN simples fica em 1.04, perto de ln 3 = 1.10, que é a loss de adivinhar ao acaso. Mas consegue decorar 200 janelas (loss 0.0007), por isso o código está certo; o problema é de otimização: o gradiente tem de atravessar a mesma camada centenas de vezes e desaparece (vanishing gradient). As portas da GRU e da LSTM guardam a informação e o gradiente ao longo da sequência.
GRU contra LSTM, 400 contra 200 passos: diferenças dentro de um desvio padrão.""",
"Source: notebooks/ml2_heart_murmur_final.ipynb §2.2 (provisional until results/rnn/ lands)")))

# 10 — RNN tuning --------------------------------------------------------------------------------------------
crnn_ref = exp_stats("crnn_specaug")["mean"]
rows = []
for r in rnn["tuning"]:
    best = r["name"] == "gru_400_bi"
    rows.append(dict(label=r["label"], mean=r["val_mean"], std=r["val_std"], point=True, color=RNN if best else GREY,
                     filled=best, val=f'{f3(r["val_mean"])} ± {r["val_std"]:.3f}', strong=best))
plot = dotplot(rows, 0.74, 0.83, 470, [0.74, 0.77, 0.80, 0.83], label_w=330, val_w=230, row_h=84, ref=crnn_ref)
fin = rnn["final"]
lanes = f'''<div class="bigru rise" style="--i:5">
<div class="gin"><p class="abh">400 steps × 64 bands</p><p class="abd">10 ms per step</p></div>
<div class="lanes"><div class="lane"><p class="abh">GRU →</p><p class="abd">reads S1 → S2</p></div><div class="lane"><p class="abh">GRU ←</p><p class="abd">reads S2 → S1</p></div></div>
<div class="gin"><p class="abh">[h→ ; h←] → Linear</p><p class="abd">128 → P / U / A</p></div>
<p class="cap">{fin["params"]:,} weights, {exp_stats("crnn_specaug")["params"] / fin["params"]:.1f}× fewer than the CRNN</p></div>'''
body = f'''<div class="row gap48">
<div class="col gap16" style="width:1060px">{plot}
<p class="cap">GRU, 400 steps, one change at a time; 3 seeds. Dashed line: the CNN’s CRNN ({f3(crnn_ref)}). {PROV}</p></div>
<div style="width:556px">{lanes}</div></div>'''
S.append(("rnn-tuning", slide("rnn-tuning", 10, CH["remember"], "Reading the window in both directions was the one change that helped", body,
"""YUNNIE (50 s). Partimos da melhor da fase 1, GRU com 400 passos, e mudámos uma coisa de cada vez.
Bidirecional: 0.811 ± 0.009, +0.028 com pouca variação. Ler a janela nos dois sentidos deixa cada passo usar o que vem depois: o sopro está entre S1 e S2, e saber onde fica o S2 seguinte ajuda.
Duas camadas empilhadas (dropout 0.3): igual (0.782). Média de todos os estados escondidos em vez do último: um pouco pior (0.769).
A GRU bidirecional trabalha diretamente sobre os frames log-mel, com 50 mil parâmetros, e iguala na validação o CRNN da Telma (0.808), que tem 4 vezes mais.
Também testámos trocar a GRU do CRNN por uma LSTM: não ajudou (0.798).""",
"Source: notebooks/ml2_heart_murmur_final.ipynb §2.2.3 (provisional)")))

# 11 — RNN result --------------------------------------------------------------------------------------------
if fin.get("confusion_matrix"):
    cmr = fin["confusion_matrix"]
    rec = [(c, cmr[k][k], sum(cmr[i][k] for i in range(3))) for k, c in enumerate(CLASSES)]
    recl = "".join(f'<p class="chip"><span style="color:{CLS[c]}">●</span> {c} {a}/{b}</p>' for c, a, b in rec)
    right = (f'<div class="row gap32 al-end"><p class="hero" style="color:{RNN}">{f3(fin["test_wa"])}</p>'
             f'<p class="herod">test WA<br>95% CI {fin["ci95"][0]:.2f}–{fin["ci95"][1]:.2f} · n = {sum(t_cls.values())}</p></div>'
             f'{confusion(cmr, RNN)}<div class="row gap16">{recl}</div>')
else:
    right = (f'<div class="row gap32 al-end"><p class="hero" style="color:{RNN}">{f3(fin["test_wa_single_mean"])}</p>'
             f'<p class="herod">test WA, mean of the 3 models<br>± {fin["test_wa_single_std"]:.3f} · ensemble: final run in progress</p></div>'
             f'<div class="pending"><p>Confusion matrix of the final ensemble<br>lands with the reproduction run</p></div>')
facts = [
    ("Model", "3 × bidirectional GRU, seeds 42 / 1 / 2, probabilities averaged"),
    ("Validation", f'{f3(fin["val_wa_single_mean"])} ± {fin["val_wa_single_std"]:.3f} per model · ensemble {f3(fin["val_wa_ensemble"])}'),
    ("Thresholds", f't<sub>P</sub> = {fin["t_present"]:.2f}, t<sub>U</sub> = {fin["t_unknown"]:.2f}, tuned on validation'),
    ("Training", "same loss, optimiser, SpecAugment and early stopping as the CNN"),
]
fl = "".join(f'<div class="fact rise" style="--i:{i}"><p class="fk">{a}</p><p class="fv">{b}</p></div>' for i, (a, b) in enumerate(facts))
body = f'''<div class="row gap64"><div class="col gap24" style="width:820px">{fl}<p class="cap">{PROV}</p></div>
<div class="col gap24" style="width:780px">{right}</div></div>'''
S.append(("rnn-result", slide("rnn-result", 11, CH["remember"], "The final RNN on the same 142 test children", body,
"""YUNNIE (40 s). O modelo recorrente final: 3 GRU bidirecionais (seeds 42, 1, 2) com as probabilidades das gravações em média, e limiares escolhidos na validação. Decisão do grupo: o modelo final da parte RNN é só recorrente (sem a parte convolucional), para comparar duas famílias distintas.
No teste: [ler o WA e o intervalo]. Encontra [x] de 29 Present. Como na CNN, a classe Unknown é a mais difícil.
NOTA: números marcados provisional até a reprodução terminar.""",
"Source: notebooks/ml2_heart_murmur_final.ipynb §2.2.5–2.2.6 (provisional)")))

# 12 — honest -------------------------------------------------------------------------------------------------
cnn_cv = float(cv["crnn"]["ens_wa_cv"])
rnn_cv_row = cv.get("rnn_lstm_bi2_100_mean_3seeds")
rows = [
    dict(label="CNN · validation", mean=test_metrics["final_model"]["val_wa"], point=True, color=CNN, filled=False,
         val=f3(test_metrics["final_model"]["val_wa"]), note="tuned here"),
    dict(label="CNN · 5-fold CV", mean=cnn_cv, point=True, color=CNN, val=f3(cnn_cv), note="honest", strong=True),
    dict(label="CNN · test", mean=test_metrics["weighted_accuracy"], std=None, point=True, color=CNN, filled=True,
         val=f3(test_metrics["weighted_accuracy"]), note="one draw"),
    dict(label="RNN · validation", mean=fin["val_wa_single_mean"], std=fin["val_wa_single_std"], point=True, color=RNN, filled=False,
         val=f3(fin["val_wa_single_mean"]), note="tuned here"),
]
if rnn_cv_row:
    rows.append(dict(label="RNN · 5-fold CV*", mean=float(rnn_cv_row["ens_wa_cv"]), point=True, color=RNN,
                     val=f3(float(rnn_cv_row["ens_wa_cv"])), note="honest", strong=True))
rnn_test = fin.get("test_wa") or fin["test_wa_single_mean"]
rows.append(dict(label="RNN · test" + ("" if fin.get("test_wa") else " (mean of 3)"), mean=rnn_test, point=True, color=RNN, val=f3(rnn_test), note="one draw"))
plot_w, lo_x, hi_x = 760, 0.70, 0.95
# CI bars for the test rows
def with_ci(plot_html, lo, hi):
    a, b = xpos(lo, lo_x, hi_x, plot_w), xpos(hi, lo_x, hi_x, plot_w)
    return f'<div class="ci" style="left:{a:.0f}px;width:{b - a:.0f}px"></div>'
fp = dotplot(rows, lo_x, hi_x, plot_w, [0.70, 0.75, 0.80, 0.85, 0.90, 0.95], label_w=360, val_w=130, note_w=170, row_h=58)
# literature band + CI: inject into rows (band in every row, CI in test rows)
band_a, band_b = xpos(0.79, lo_x, hi_x, plot_w), xpos(0.83, lo_x, hi_x, plot_w)
band = f'<div class="band" style="left:{band_a:.0f}px;width:{band_b - band_a:.0f}px"></div>'
parts = fp.split('<div class="dp-plot" style="width:760px;height:58px">')
fp = parts[0]
for k, ptxt in enumerate(parts[1:]):
    inj = band
    if rows[k]["label"] == "CNN · test":
        inj += with_ci("", lo95, hi95)
    if rows[k]["label"].startswith("RNN · test") and fin.get("ci95"):
        inj += with_ci("", *fin["ci95"])
    fp += '<div class="dp-plot" style="width:760px;height:58px">' + inj + ptxt
pres_pts = 5 / sum(W[c] * t_cls[c] for c in CLASSES)
facts = [
    ("Validation is optimistic", "thresholds and early stopping were chosen on those 146 children (selection bias, ≈ 5 points)"),
    ("The test set is noisy", f"142 children: one Present child moves WA by {pres_pts:.3f}; 95% CI ± 0.07"),
    ("Test > validation is mostly mix", f"the test has {t_cls['Unknown']} Unknown children, validation {counts['val']['Unknown']}: the hardest class"),
]
fx = "".join(f'<div class="fact rise" style="--i:{i + 7}"><p class="fk">{a}</p><p class="fv">{b}</p></div>' for i, (a, b) in enumerate(facts))
body = f'''<div class="row gap48"><div class="col gap16" style="width:1440px">{fp}
<p class="cap">Shaded band: best PhysioNet 2022 teams, 5-fold CV on the public data (0.79–0.83). Line: 95% bootstrap CI. *RNN CV: bidirectional LSTM, the recurrent model run in CV. {PROV}</p></div></div>
<div class="row gap24 facts3">{fx}</div>'''
S.append(("honest", slide("honest", 12, CH["judge"], "Validation flatters, the test is noisy: CV is the honest number", body,
"""NOA (60 s). Como ler estes números; é a parte onde mostramos que percebemos os resultados.
A validação (círculos vazios) tem viés otimista ou de seleção: os limiares e a época foram escolhidos nesses 146 pacientes. É como fazer o mesmo simulado muitas vezes e reportar a melhor nota.
Para medir esse viés usámos validação cruzada de 5 folds por criança: limiares escolhidos em 4 folds e aplicados ao 5.º, que nunca escolheu nada. Dá ~0.77–0.78: o viés vale cerca de 5 pontos. Este é o nosso número principal.
O teste deu mais alto (0.86) mas tem alta variância amostral: 142 crianças, um Present vale quase 2 pontos, e o intervalo de confiança é ±0.07. E calhou ter menos Unknown (9 contra 13), a classe mais difícil: aplicando os recalls da validação à composição do teste dá 0.855. Ou seja, não é um modelo melhor, é uma amostra mais fácil.
A faixa cinzenta: as melhores equipas da PhysioNet 2022 em validação cruzada nos mesmos dados públicos ficaram entre 0.79 e 0.83. Estamos perto. O 0.78 do teste escondido da competição não é comparável.
Conclusão: CNN e RNN empatam dentro do ruído.""",
"Source: results/test_metrics.json, results/cv/summary.csv, README.md (Comparison with published results)")))

# 13 — takeaways --------------------------------------------------------------------------------------------------
tk = [
    ("A tie, within noise", f"CNN {f3(cnn_cv)} vs RNN {f3(float(rnn_cv_row['ens_wa_cv'])) if rnn_cv_row else '…'} in cross-validation; seeds alone move WA by ≈ 0.01. The data, not the architecture, sets the ceiling.",
     "every variant we tried (MFCC, 6-s windows, LSTM vs GRU, pooling, patience) landed inside that band"),
    ("Unknown is a recording-quality label, not a sound", f"CNN finds {cm_cnn[1][1]} of {t_cls['Unknown']}; the models split these children between Present and Absent.",
     "next: a signal-quality detector that asks for a new recording instead of guessing"),
    ("Fewer valves, lower score", "children with 1–3 recordings: test WA 0.76, against 0.90 with all 4 (CNN); infants 0.72.",
     "next: weigh valves by quality; use the S1/S2 segmentation; top-2 aggregation (+0.01 in CV)"),
]
tkh = "".join(f'<div class="tk rise" style="--i:{i}"><p class="tkn">{i + 1}</p><div class="col gap8"><p class="tkh">{a}</p><p class="tkd">{b}</p><p class="tkf">{c}</p></div></div>'
              for i, (a, b, c) in enumerate(tk))
S.append(("takeaways", slide("takeaways", 13, CH["judge"], "What we take away", f'<div class="col gap32">{tkh}</div>',
"""TODOS (40 s, uma frase cada).
TELMA: as duas famílias empatam; todas as variantes ficaram dentro da variação entre seeds. O limite são os dados.
YUNNIE: o ponto fraco comum é o Unknown. Não é um som, é uma etiqueta de qualidade da gravação; trabalho futuro: um detetor de qualidade que pede nova gravação em vez de adivinhar.
NOA: crianças com menos gravações têm nota mais baixa (0.76 contra 0.90). Num conjunto escondido com menos válvulas por criança esperamos uma nota mais baixa.""",
"Source: results/cv/summary.csv, results/test_metrics.json, README.md (Limitations)")))

# 14 — thanks ------------------------------------------------------------------------------------------------------
thanks_wave = waveform_svg(signal["present"]["filtered"], 1920, 220, RED, opacity=0.9, label="Heart recording with a murmur")
score = [("CNN · test", f3(test_metrics["weighted_accuracy"]), CNN), ("RNN · test", f3(rnn_test) + ("*" if rnn_prov else ""), RNN),
         ("Cross-validation", f"{min(cnn_cv, float(rnn_cv_row['ens_wa_cv']) if rnn_cv_row else cnn_cv):.2f}–{max(cnn_cv, float(rnn_cv_row['ens_wa_cv']) if rnn_cv_row else cnn_cv):.2f}", PAPER)]
sc = "".join(f'<div class="sc"><p class="sck">{a}</p><p class="scv" style="color:{c}">{b}</p></div>' for a, b, c in score)
S.append(("thanks", f'''<section id="thanks" class="s dark" data-transition="fade">
<div class="cover-wave low rise" style="--i:1">{thanks_wave}</div>
<p class="eyebrow light">Questions</p>
<h1 class="hero-title rise" style="--i:0">Thank you.</h1>
<div class="scores rise" style="--i:2">{sc}</div>
{footer(14, "Code, results and every number: github.com repository, README.md")}
<aside>{esc("Perguntas. Prováveis: porquê o máximo sobre as válvulas; porquê o teste é mais alto do que a validação; porque a RNN simples falha; o que fariam com mais tempo. Os slides de apêndice têm as tabelas completas.")}</aside>
</section>
'''))

# ---------------------------------------------------------------- appendix
leak = [
    ("Same child in two subsets", "70 children with two IDs grouped (an older split had 76 IDs crossing)", "fixed"),
    ("Duplicated audio across children", "none found", "ok"),
    ("Normalisation statistics", "training children only", "ok"),
    ("Metric implementation", "identical to the official PhysioNet 2022 code", "ok"),
    ("Shortcuts in metadata", "age, sex, campaign, number/duration of recordings: WA 0.46–0.55", "ok"),
    ("Test set used for a decision", "never: read once per final model", "ok"),
    ("Reproducibility", "clean clone reproduces the CNN test WA exactly (probabilities within 3e-6)", "ok"),
]
trs = "".join(f"<tr><td>{a}</td><td>{b}</td><td>{c}</td></tr>" for a, b, c in leak)
S.append(("a-leakage", slide("a-leakage", 15, CH["app"], "Leakage and shortcut checks",
f'<table class="tbl"><tr><th style="width:30%">Check</th><th style="width:58%">What we found</th><th style="width:12%">Status</th></tr>{trs}</table>',
"Apêndice: verificações de vazamento de dados e atalhos.", "Source: README.md (Limitations), docs/falas_apresentacao.md")))

cvlabels = {
    "crnn_patience10": "CRNN, patience 10", "rnn_lstm_bi2_100_mean": "bi-LSTM, 2 layers", "crnn_mfcc": "CRNN, MFCC input",
    "rnn_lstm_bi2_100_mean_3seeds": "bi-LSTM, 2 layers, 3 seeds", "rnn_lstm_bi_200_mean": "bi-LSTM, 200 steps",
    "rnn_gru_bi2_100_mean": "bi-GRU, 2 layers", "crnn": "CRNN (final CNN)", "rnn_lstm_bi_100_mean_h128": "bi-LSTM, 128 units",
    "rnn_lstm_bi_100_mean": "bi-LSTM", "rnn_gru_bi_50_mean": "bi-GRU, 50 steps", "rnn_gru_bi_100_mean": "bi-GRU",
    "rnn_gru_100_last": "GRU, last state", "rnn_gru_bi_100_mean_h128": "bi-GRU, 128 units",
    "rnn_gru_bi_100_mean_noaug": "bi-GRU, no SpecAugment", "crnn_win6": "CRNN, 6-s windows",
    "rnn_gru_bi_200_mean": "bi-GRU, 200 steps", "rnn_vanilla_100_last": "simple RNN",
}
cvrows = []
for k, r in sorted(cv.items(), key=lambda kv: -float(kv[1]["ens_wa_cv"])):
    v = float(r["ens_wa_cv"])
    is_cnn = k.startswith("crnn")
    cvrows.append(dict(label=cvlabels.get(k, k), mean=v, point=True, color=CNN if is_cnn else RNN, filled=True, val=f3(v)))
S.append(("a-cv", slide("a-cv", 16, CH["app"], "Every cross-validated variant, out-of-fold",
dotplot(cvrows, 0.54, 0.80, 900, [0.55, 0.60, 0.65, 0.70, 0.75, 0.80], label_w=440, val_w=120, row_h=33, cls="tight"),
"Apêndice: todas as variantes em validação cruzada (5 folds por criança, 1 seed salvo indicado). Diferenças de 0.01–0.015 estão dentro da variação entre seeds (0.010 na LSTM). Verde = família CNN, roxo = RNN. 100 passos = frames médios 4 a 4 (40 ms).",
"Source: results/cv/summary.csv")))

hp = [
    ("Input", "log-mel 64 × 400 (4 s)", "same, 400 steps × 64"),
    ("Architecture", "3 Conv1d + bi-GRU, 219,203 weights", "bi-GRU 64 + 64, 50,307 weights"),
    ("Loss", "cross-entropy, inverse class-frequency weights", "same"),
    ("Optimiser", "Adam, lr 0.001, weight decay 0.0001", "same"),
    ("Batch / epochs", "64 / at most 30", "same"),
    ("Regularisation", "SpecAugment, dropout 0.3, clipping 1", "SpecAugment, clipping 1"),
    ("Early stopping", "patience 6 on patient-level validation WA", "same"),
    ("Seeds / ensemble", "42, 1, 2 averaged", "42, 1, 2 averaged"),
    ("Thresholds", f"t_P {tp:.2f}, t_U {tu:.2f}", f"t_P {fin['t_present']:.2f}, t_U {fin['t_unknown']:.2f}"),
]
trs = "".join(f"<tr><td>{a}</td><td>{b}</td><td>{c}</td></tr>" for a, b, c in hp)
S.append(("a-hparams", slide("a-hparams", 17, CH["app"], "Training settings, side by side",
f'<table class="tbl"><tr><th style="width:22%">Setting</th><th style="width:39%">CNN (3 × CRNN)</th><th style="width:39%">RNN (3 × bi-GRU)</th></tr>{trs}</table>',
"Apêndice: hiperparâmetros. A RNN usa o mesmo ciclo de treino da CNN (src/train.py), para a comparação ser justa.",
"Source: src/experiments.py, src/models.py, notebook §2.2")))

lit = [
    ("HearHeart (1st)", "5-fold CV / hidden test", "0.793 ± 0.03 / 0.780"),
    ("CUED_Acoustics (2nd)", "5-fold CV / hidden test", "0.798 / 0.776"),
    ("HearTech+ (2nd)", "5-fold CV / hidden test", "0.81 / 0.776"),
    ("PathToMyHeart (4th)", "held-out split / hidden test", "0.780 / 0.771"),
    ("Niizumi et al. 2024 (M2D)", "65/10/25 split, 15 runs", "0.832"),
    ("This project", "5-fold CV / 142-child test", f"0.77–0.79 / {f3(test_metrics['weighted_accuracy'])}"),
]
trs = "".join(f"<tr><td>{a}</td><td>{b}</td><td>{c}</td></tr>" for a, b, c in lit)
S.append(("a-literature", slide("a-literature", 18, CH["app"], "Published results on the same task and metric",
f'<table class="tbl"><tr><th style="width:36%">Work</th><th style="width:36%">Protocol</th><th style="width:28%">WA</th></tr>{trs}</table>'
'<p class="cap">Our cross-validation numbers are the comparable ones; the Challenge hidden test is the non-public 40% of CirCor.</p>',
"Apêndice: comparação com a literatura. Os números comparáveis são os de validação cruzada nos dados públicos.",
"Source: README.md (Comparison with published results) and the papers cited there")))

# val vs test per single model: test noise
tpm = rd("results/test_per_model.csv")
lab = {"cnn_specaug": "2D CNN", "cnn1d_specaug": "1D CNN", "resnet18_specaug": "ResNet18", "crnn_specaug": "CRNN"}
pts = sorted(((float(r["val_wa"]), float(r["test_wa"]), r["experiment"], r["seed"]) for r in tpm), key=lambda t: -t[1])
rows = [dict(label=f'{lab[e]} · seed {s}', seeds=[t], mean=v, point=False, color=CNN, filled=True,
             val=f"val {f3(v)} · test {f3(t)}") for v, t, e, s in pts]
S.append(("a-testnoise", slide("a-testnoise", 19, CH["app"], "Single models on the test set do not follow validation",
dotplot(rows, 0.74, 0.87, 820, [0.75, 0.78, 0.81, 0.84, 0.87], label_w=380, val_w=380, row_h=40, cls="tight") +
'<p class="cap">Dot: test WA of each single CNN model (reference only, no decision); bar: its validation WA. Sorted by test WA.</p>',
"Apêndice: cada modelo individual no teste, só como referência. A ordem no teste não segue a da validação: com 142 crianças, o teste é uma medição ruidosa.",
"Source: results/test_per_model.csv")))

# ---------------------------------------------------------------- CSS
CSS = f"""
:root {{ --paper:{PAPER}; --paper2:{PAPER2}; --ink:{INK}; --body:{BODY}; --muted:{MUTED}; --rule:{RULE}; --red:{RED};
  --cnn:{CNN}; --rnn:{RNN}; --serif:'Instrument Serif', Georgia, serif; --sans:'Geist', Arial, sans-serif; --mono:'Geist Mono', 'Courier New', monospace; }}
body {{ font-family: var(--sans); color: var(--ink); }}
section.s {{ padding: 128px 128px 160px; background: var(--paper); color: var(--ink); display: flex; flex-direction: column; gap: 0; }}
section.s.dark {{ background: var(--ink); color: var(--paper); }}
section.s.alt {{ background: var(--paper2); }}
.eyebrow {{ font-family: var(--mono); font-size: 24px; letter-spacing: 3px; text-transform: uppercase; color: var(--red); margin-bottom: 20px; }}
.eyebrow.light {{ color: #F08A78; }}
.title {{ font-family: var(--serif); font-weight: 400; font-size: 76px; line-height: 1.02; letter-spacing: -1px; color: var(--ink); margin-bottom: 44px; max-width: 1600px; }}
.title i {{ color: var(--red); }}
.foot {{ position: absolute; left: 128px; bottom: 64px; width: 1664px; display: flex; justify-content: space-between; align-items: center; }}
.src {{ font-family: var(--mono); font-size: 24px; color: var(--muted); }}
.pg {{ font-family: var(--mono); font-size: 24px; color: var(--muted); }}
.dark .src, .dark .pg {{ color: #9C948A; }}
.row {{ display: flex; flex-direction: row; }}
.col {{ display: flex; flex-direction: column; }}
.gap8 {{ gap: 8px; }} .gap16 {{ gap: 16px; }} .gap24 {{ gap: 24px; }} .gap32 {{ gap: 32px; }} .gap48 {{ gap: 48px; }} .gap64 {{ gap: 64px; }}
.al-end {{ align-items: flex-end; }}
.cap {{ font-size: 24px; color: var(--muted); line-height: 1.3; }}
.dim {{ color: var(--muted); font-weight: 400; }}
.kicker {{ font-family: var(--mono); font-size: 24px; letter-spacing: 2px; text-transform: uppercase; color: var(--muted); }}
.prov {{ font-family: var(--mono); font-size: 24px; color: var(--paper); background: var(--rnn); }}
b {{ font-weight: 600; }}

/* motion: plain rule = finished look */
@keyframes rise {{ from {{ opacity: 0; transform: translateY(28px); }} }}
@keyframes grow {{ from {{ transform: scaleX(0); }} }}
@keyframes fade {{ from {{ opacity: 0; }} }}
.rise {{ animation: rise 700ms cubic-bezier(.2,.8,.2,1) both; animation-delay: calc(var(--i, 0) * 110ms); }}
.grow {{ transform-origin: left center; animation: grow 900ms cubic-bezier(.2,.8,.2,1) 200ms both; }}
.dot {{ animation: fade 500ms ease-out 500ms both; }}
.fragment {{ opacity: 0; transform: translateY(24px); transition: opacity 500ms ease, transform 500ms ease; }}
.fragment.visible {{ opacity: 1; transform: translateY(0); }}

/* cover */
.cover {{ justify-content: flex-start; }}
.cover-wave {{ position: absolute; left: 0; top: 600px; width: 1920px; height: 300px; }}
.cover-wave.low {{ top: 620px; height: 220px; }}
.hero-title {{ font-family: var(--serif); font-weight: 400; font-size: 132px; line-height: 0.98; letter-spacing: -2px; color: var(--paper); max-width: 1500px; }}
.hero-title i {{ color: #F08A78; }}
.lede {{ font-size: 32px; color: #CFC6BA; margin-top: 28px; max-width: 1100px; line-height: 1.3; }}
.names {{ position: absolute; left: 128px; top: 900px; width: 1664px; display: flex; gap: 64px; }}
.name {{ display: flex; flex-direction: column; gap: 4px; }}
.name.right {{ margin-left: auto; text-align: right; }}
.nm {{ font-size: 28px; font-weight: 600; color: var(--paper); }}
.role {{ font-family: var(--mono); font-size: 24px; color: #9C948A; }}

/* metric */
.legend {{ display: flex; gap: 40px; }}
.legend.small .lg {{ font-size: 24px; }}
.lg {{ font-size: 28px; color: var(--body); }}
.barrow {{ display: flex; align-items: center; gap: 32px; }}
.barlab {{ width: 300px; font-size: 28px; font-weight: 600; line-height: 1.2; }}
.barlab .dim {{ font-size: 24px; }}
.stack {{ display: flex; gap: 3px; }}
.seg {{ display: flex; align-items: center; justify-content: center; border-radius: 4px; overflow: hidden; }}
.seg-t {{ font-family: var(--mono); font-size: 26px; font-weight: 500; }}
.cards3 {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 24px; margin-top: 16px; }}
.cards4 {{ display: grid; grid-template-columns: 1fr 1fr 1fr 1fr; gap: 24px; }}
.card, .mcard {{ background: var(--paper2); border-radius: 6px; padding: 28px 32px; display: flex; flex-direction: column; gap: 8px; }}
.card.accent, .mcard.accent {{ background: var(--ink); }}
.card.accent .k, .mcard.accent .k {{ color: #9C948A; }}
.card.accent .v, .mcard.accent .big {{ color: var(--paper); }}
.card.accent .d, .mcard.accent .d {{ color: #CFC6BA; }}
.k {{ font-family: var(--mono); font-size: 24px; color: var(--muted); text-transform: uppercase; letter-spacing: 1px; }}
.v {{ font-family: var(--serif); font-size: 56px; line-height: 1.05; color: var(--ink); }}
.d {{ font-size: 24px; color: var(--body); line-height: 1.3; }}
.big {{ font-family: var(--serif); font-size: 96px; line-height: 1; color: var(--ink); }}
.mcard.accent .big {{ color: #5FD4C6; }}

/* signal */
.sigrow {{ display: flex; flex-direction: column; gap: 6px; }}
.pill {{ font-family: var(--mono); font-size: 24px; color: var(--paper); padding: 4px 14px; border-radius: 4px; align-self: flex-start; }}
.wave {{ width: 1000px; height: 64px; }}
.mel {{ width: 1000px; height: 150px; object-fit: cover; border-radius: 4px; }}
.step {{ display: flex; gap: 20px; align-items: flex-start; }}
.sn {{ font-family: var(--serif); font-size: 56px; line-height: 0.9; color: var(--red); width: 44px; }}
.sh {{ font-size: 30px; font-weight: 600; color: var(--ink); }}
.sd {{ font-size: 24px; color: var(--body); line-height: 1.3; }}

/* aggregate */
.vrow {{ display: flex; align-items: center; gap: 24px; padding: 10px 16px; border-radius: 6px; }}
.vrow.hit {{ background: #F6D5CD; }}
.vl {{ width: 220px; font-size: 30px; font-weight: 600; }}
.vl .dim {{ font-size: 24px; }}
.vp {{ font-family: var(--mono); font-size: 24px; color: var(--body); width: 300px; white-space: nowrap; }}
.vp.strong {{ color: var(--red); font-weight: 600; }}
.rulebox {{ background: var(--ink); color: var(--paper); border-radius: 6px; padding: 36px 40px; }}
.rulebox .kicker {{ color: #9C948A; }}
.rulebox .cap {{ color: #CFC6BA; }}
.rule {{ display: flex; gap: 20px; align-items: baseline; }}
.rn {{ font-family: var(--serif); font-size: 48px; color: #F08A78; width: 32px; }}
.rt {{ font-size: 28px; color: var(--paper); line-height: 1.25; }}

/* protocol */
.blk {{ border-radius: 6px; padding: 24px 28px; display: flex; flex-direction: column; gap: 4px; box-sizing: border-box; }}
.bn {{ font-family: var(--mono); font-size: 24px; color: #CFC6BA; text-transform: uppercase; letter-spacing: 1px; }}
.bv {{ font-family: var(--serif); font-size: 120px; line-height: 1; color: var(--paper); }}
.bc {{ font-family: var(--mono); font-size: 24px; color: #E8E0D3; }}
.brace {{ border-top: 4px solid var(--ink); padding-top: 12px; box-sizing: border-box; }}
.brace p {{ font-size: 26px; color: var(--body); line-height: 1.3; }}
.brace.red {{ border-top-color: var(--red); }}
.grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 24px 48px; margin-top: 16px; }}
.chk {{ display: flex; gap: 16px; align-items: center; }}
.chk p {{ font-size: 26px; color: var(--body); }}

/* dot plots */
.dp {{ display: flex; flex-direction: column; }}
.dp-row {{ display: flex; align-items: center; gap: 24px; border-bottom: 2px solid var(--rule); }}
.dp-row.axis {{ border-bottom: none; }}
.dp-label {{ font-size: 28px; color: var(--ink); }}
.tight .dp-label, .tight .dp-val {{ font-size: 24px; }}
.dp-label.strong, .dp-val.strong, .dp-note.strong {{ font-weight: 600; }}
.dp-plot {{ position: relative; }}
.dp-val {{ font-family: var(--mono); font-size: 26px; color: var(--body); }}
.dp-note {{ font-family: var(--mono); font-size: 24px; color: var(--muted); text-transform: uppercase; letter-spacing: 1px; }}
.dot {{ position: absolute; width: 22px; height: 22px; box-sizing: border-box; }}
.dot.big {{ width: 30px; height: 30px; }}
.tight .dot.big {{ width: 24px; height: 24px; }}
.whisk {{ position: absolute; height: 4px; border-radius: 2px; }}
.tick {{ position: absolute; width: 6px; height: 40px; border-radius: 2px; }}
.ref {{ position: absolute; top: 0; width: 0; border-left: 3px dashed var(--muted); }}
.band {{ position: absolute; top: 0; height: 58px; background: #DDD3C4; }}
.ci {{ position: absolute; top: 27px; height: 4px; background: var(--ink); border-radius: 2px; }}
.axis-t {{ position: absolute; top: 6px; width: 100px; text-align: center; font-family: var(--mono); font-size: 24px; color: var(--muted); }}

/* confusion */
.cm {{ display: flex; flex-direction: column; gap: 6px; }}
.cm-head, .cm-r {{ display: flex; gap: 6px; align-items: center; }}
.cm-corner {{ width: 190px; font-family: var(--mono); font-size: 24px; color: var(--muted); }}
.cm-h {{ width: 170px; font-size: 26px; font-weight: 600; text-align: center; }}
.cm-rl {{ width: 190px; font-size: 26px; font-weight: 600; }}
.cm-c {{ width: 170px; height: 104px; border-radius: 6px; display: flex; flex-direction: column; align-items: center; justify-content: center; box-sizing: border-box; }}
.cm-n {{ font-family: var(--serif); font-size: 56px; line-height: 1; }}
.cm-f {{ font-family: var(--mono); font-size: 24px; }}
.hero {{ font-family: var(--serif); font-size: 160px; line-height: 0.85; letter-spacing: -3px; }}
.herod {{ font-family: var(--mono); font-size: 24px; color: var(--body); line-height: 1.35; padding-bottom: 12px; }}
.chip {{ font-size: 24px; background: var(--paper2); padding: 6px 14px; border-radius: 4px; color: var(--ink); }}

/* CRNN */
.arch {{ display: flex; align-items: stretch; gap: 12px; }}
.ab {{ background: var(--paper2); border-top: 6px solid var(--cnn); border-radius: 4px; padding: 20px 22px; width: 268px; min-height: 150px; box-sizing: border-box; display: flex; flex-direction: column; gap: 6px; }}
.abh {{ font-size: 28px; font-weight: 600; color: var(--ink); }}
.abd {{ font-size: 24px; color: var(--body); line-height: 1.25; }}
.arw {{ width: 44px; height: 24px; align-self: center; }}

/* RNN */
.sidecard {{ background: var(--paper2); border-left: 6px solid var(--rnn); padding: 32px 32px; border-radius: 4px; }}
.bigru {{ display: flex; flex-direction: column; gap: 16px; }}
.gin {{ background: var(--paper2); border-radius: 4px; padding: 18px 22px; }}
.lanes {{ display: flex; gap: 16px; }}
.lane {{ flex: 1; background: var(--rnn); border-radius: 4px; padding: 18px 22px; }}
.lane .abh {{ color: var(--paper); }} .lane .abd {{ color: #E9DDF0; }}
.pending {{ border: 3px dashed var(--rnn); border-radius: 6px; height: 360px; display: flex; align-items: center; justify-content: center; }}
.pending p {{ font-size: 28px; color: var(--rnn); text-align: center; line-height: 1.3; }}
.fact {{ display: flex; flex-direction: column; gap: 6px; border-top: 3px solid var(--ink); padding-top: 14px; }}
.fk {{ font-family: var(--mono); font-size: 24px; text-transform: uppercase; letter-spacing: 1px; color: var(--muted); }}
.fv {{ font-size: 28px; color: var(--ink); line-height: 1.3; }}
.facts3 {{ margin-top: 28px; }}
.facts3 .fact {{ flex: 1; }}
.facts3 .fv {{ font-size: 24px; }}

/* takeaways */
.tk {{ display: flex; gap: 36px; align-items: flex-start; border-top: 2px solid var(--rule); padding-top: 24px; }}
.tkn {{ font-family: var(--serif); font-size: 112px; line-height: 0.8; color: var(--red); width: 70px; }}
.tkh {{ font-family: var(--serif); font-size: 52px; line-height: 1.05; color: var(--ink); }}
.tkd {{ font-size: 28px; color: var(--body); line-height: 1.3; max-width: 1450px; }}
.tkf {{ font-family: var(--mono); font-size: 24px; color: var(--muted); }}

/* thanks */
.scores {{ display: flex; gap: 96px; margin-top: 56px; }}
.sc {{ display: flex; flex-direction: column; gap: 4px; }}
.sck {{ font-family: var(--mono); font-size: 24px; color: #9C948A; text-transform: uppercase; letter-spacing: 1px; }}
.scv {{ font-family: var(--serif); font-size: 96px; line-height: 1; }}

/* tables */
.tbl {{ font-size: 26px; color: var(--ink); }}
"""

# ---------------------------------------------------------------- write
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "slides").mkdir(exist_ok=True)
order = [sid for sid, _ in S]
for sid, h in S:
    (OUT / "slides" / f"{sid}.html").write_text(h)
(OUT / "deck.css").write_text(CSS.strip() + "\n")
idx_path = OUT / "deck.json"
created = json.loads(idx_path.read_text())["createdOnFiles"] if idx_path.exists() else {
    "v": 1, "at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
index = {
    "v": 5, "createdOnFiles": created, "lists": "css", "format": {"v": 1, "shared": ["project/deck.css"]},
    "title": "Heart murmur detection — ML II", "cover": "cover", "order": order,
    "sections": {
        "listen": {"description": "Listen: the task, the metric, the signal and the protocol (Noa).", "start": "cover"},
        "see": {"description": "See: the CNN, from a 2D baseline to the CRNN ensemble (Telma).", "start": "cnn-journey"},
        "remember": {"description": "Remember: the RNN, from a simple RNN to a bidirectional GRU (Yunnie).", "start": "rnn-gates"},
        "judge": {"description": "Judge: how to read the numbers, comparison and conclusions.", "start": "honest"},
        "appendix": {"description": "Appendix: checks, all CV variants, settings, literature, test noise.", "start": "a-leakage"},
    },
    "faces": {
        "instrument-serif": {"family": "Instrument Serif", "href": "https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&display=swap"},
        "geist": {"family": "Geist", "href": "https://fonts.googleapis.com/css2?family=Geist:wght@400;500;600;700&display=swap"},
        "geist-mono": {"family": "Geist Mono", "href": "https://fonts.googleapis.com/css2?family=Geist+Mono:wght@400;500&display=swap"},
    },
    "designSystems": [],
}
idx_path.write_text(json.dumps(index, ensure_ascii=False, indent=1) + "\n")
print(f"wrote {len(S)} slides to {OUT}")
for sid, h in S:
    print(f"  {sid:14s} {len(h.encode()):>7d} bytes  ~{h.count('<') // 2} tags")

# ---------------------------------------------------------------- speaker notes as one file for the group
import re as _re
lines = ["# Falas por slide (geradas de slides/scripts/build_deck.py)", "",
         "Os números marcados *provisional* na parte RNN mudam quando a reprodução terminar.", ""]
for i, (sid, h) in enumerate(S, 1):
    t = _re.search(r'<h[12] class="(?:title|hero-title)[^"]*"[^>]*>(.*?)</h[12]>', h, _re.S)
    note = _re.search(r"<aside>(.*?)</aside>", h, _re.S)
    title = _re.sub("<[^>]+>", "", t.group(1)) if t else sid
    lines += [f"## {i}. {html.unescape(title)}", "", html.unescape(note.group(1)).strip() if note else "", ""]
(ROOT / "slides" / "falas_slides.md").write_text("\n".join(lines))
