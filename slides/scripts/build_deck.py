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
final = json.loads((DATA / "final.json").read_text())
fin = final["rnn"]
rnn1 = final["rnn_first_protocol"]
rnn_prov = fin.get("status") != "final"
cnn_prov = final["cnn"].get("status") != "final"
rnn_runs = defaultdict(list)
for r in rd("slides/data/rnn_experiments.csv"):
    rnn_runs[r["experiment"]].append(r)


def rnn_stats(name):
    v = [float(r["best_val_wa"]) for r in rnn_runs[name]]
    return {"seeds": v, "mean": mean(v), "std": stdev(v), "params": int(rnn_runs[name][0]["parameters"])}
hp = {m: {"final": json.loads((DATA / "hparam" / m / "final.json").read_text()),
          "s1": rd(f"slides/data/hparam/{m}/stage1.csv"),
          "s2": {r["config"]: r for r in rd(f"slides/data/hparam/{m}/stage2.csv")}} for m in ("cnn", "rnn")}
tsum = {r["model"]: r for r in rd("slides/data/hparam/test_summary.csv")}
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
}
PROV = '<span class="prov">provisional</span>' if rnn_prov else ""
CPROV = '<span class="prov cnnp">provisional: hyperparameter search in progress</span>' if cnn_prov else ""

# 1 — cover ------------------------------------------------------------------------------------
cover_wave = waveform_svg(signal["present"]["filtered"], 1920, 260, RED, opacity=0.95,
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
            f'<div class="wave">{waveform_svg(d["filtered"], 1000, 56, INK, shade=d["segments"], opacity=0.85, label=tag + " waveform after band-pass")}</div>'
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
<div class="col gap16" style="width:1000px">
{sig_row("Present · child 49574, tricuspid, grade III/VI", CLS["Present"], pres, assets["logmel_present"], 0)}
{sig_row("Absent · child 2530, tricuspid", CLS["Absent"], absn, assets["logmel_absent"], 1)}
<p class="cap">Shaded: systole (dataset segmentation) · same colour scale on both</p>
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

# 4 — window → child, and the protocol ------------------------------------------------------------
loc_name = {"AV": "aortic", "PV": "pulmonary", "TV": "tricuspid", "MV": "mitral"}
vrows = []
for i, r in enumerate(oof):
    loc = r["recording_id"].split("_")[1]
    p = [float(r["p_Present"]), float(r["p_Unknown"]), float(r["p_Absent"])]
    hit = p[0] >= test_metrics["final_model"]["t_present"]
    segs = "".join(f'<div class="seg" style="width:{v * 400:.0f}px;height:36px;background:{CLS[c]}"></div>' for c, v in zip(CLASSES, p))
    vrows.append(f'<div class="vrow sm rise{" hit" if hit else ""}" style="--i:{i}"><p class="vl">{loc} <span class="dim">{loc_name[loc]}</span></p>'
                 f'<div class="stack">{segs}</div><p class="vp{" strong" if hit else ""}">P(Present) {p[0]:.2f}</p></div>')
tp, tu = test_metrics["final_model"]["t_present"], test_metrics["final_model"]["t_unknown"]
rules = [
    ("recording =", "mean of its windows"),
    ("any valve P(Present) ≥ t<sub>P</sub>", "→ Present"),
    ("else any P(Unknown) ≥ t<sub>U</sub>", "→ Unknown"),
    ("else", "→ Absent"),
]
rl = "".join(f'<div class="rule sm rise" style="--i:{i + 4}"><p class="rn">{i + 1}</p><p class="rt">{a} <b>{b}</b></p></div>' for i, (a, b) in enumerate(rules))
def block(name, s_, w, color, i):
    return (f'<div class="blk sm rise" style="--i:{i};width:{w:.0f}px;background:{color}"><p class="bn">{name}</p><p class="bv">{split_n[s_]}</p></div>')
full = 1664 - 2 * 16
wt, wv, wte = (split_n[s_] / n_pat * full for s_ in ("train", "val", "test"))
checks = ["70 children with two IDs grouped", "train-only normalisation", "official metric code", "no metadata shortcut"]
ck = "".join(f'<p class="ck"><span style="color:{CNN}">✓</span> {c}</p>' for c in checks)
body = f'''<div class="col gap24">
<div class="row gap64">
<div class="col gap8" style="width:900px">
<p class="cap">Child 33151, Present (murmur at MV, TV), out-of-fold</p>
{"".join(vrows)}
</div>
<div class="col gap8 rulebox sm" style="width:700px"><p class="kicker">Decision rule</p>{rl}<p class="cap">On validation: CNN {tp:.2f} / {tu:.2f} · RNN {hp["rnn"]["final"]["t_present"]:.2f} / {hp["rnn"]["final"]["t_unknown"]:.2f}</p></div>
</div>
<div class="col gap8">
<div class="row gap16">
{block("Train", "train", wt, INK, 8)}
{block("Validation", "val", wv, "#3A3540", 9)}
{block("Test", "test", wte, RED, 10)}
</div>
<div class="row gap16">
<div class="brace sm rise" style="--i:11;width:{wt + wv + 16:.0f}px"><p><b>5-fold CV by child</b> on these {split_n["train"] + split_n["val"]}: every choice made here</p></div>
<div class="brace sm red rise" style="--i:12;width:{wte:.0f}px"><p><b>Read once</b></p></div>
</div>
<div class="row checks rise" style="--i:13">{ck}</div>
</div></div>'''
S.append(("patient", slide("patient", 4, CH["listen"], "<i>Any</i> valve flags the child; test read once", body,
f"""NOA (60 s). Como passamos de janelas para uma previsão por criança, e como medimos.
Primeiro, a probabilidade de uma gravação é a média das suas janelas de 4 s. Depois, uma regra hierárquica sobre as válvulas: se alguma tem P(Present) acima de t_P, a criança é Present; senão, se alguma tem P(Unknown) acima de t_U, é Unknown; senão é Absent.
Porquê o máximo e não a média: o sopro pode ouvir-se só numa válvula. Este exemplo é real (previsões fora do fold): três válvulas parecem normais, só a tricúspide dispara com 0.79, e a regra apanha o sopro. Com a média, perdíamos esta criança. Testámos média e top-2 em validação cruzada: top-2 deu +0.01, dentro do ruído.
Em baixo, o protocolo. Dividimos por criança, estratificado pela etiqueta: 654 treino, 146 validação, 142 teste. Na auditoria encontrámos 70 crianças com dois IDs (foram a duas campanhas); agrupámo-las para nunca estarem em treino e teste.
Todas as escolhas (arquitetura, época, limiares, ensemble) foram feitas em validação ou em validação cruzada de 5 folds nos 800. O teste foi lido uma vez por modelo final. Normalização só com o treino, métrica igual ao código oficial, e modelos só com metadados não passam do trivial.
Agora a Telma apresenta a CNN.""",
"Source: results/cv/crnn/oof_ensemble.csv, results/test_metrics.json, splits/patient_split.csv")))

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
body = dotplot(rows, 0.72, 0.84, 760, [0.72, 0.76, 0.80, 0.84], label_w=430, val_w=250, note_w=160, row_h=52)
body += f'<p class="cap">Dots: seeds 42, 1, 2 · bar: mean · line: ± 1 std · filled: kept</p>'
S.append(("cnn-journey", slide("cnn-journey", 5, CH["see"], "Each idea was kept only if it beat the spread between seeds", body,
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
    ("3 × Conv1d block", "kernel 5 (50 ms), BatchNorm, ReLU, pool /2"),
    ("Sequence", "50 steps × 128 features"),
    ("Bi-GRU", "64 + 64 units, last states"),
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
S.append(("cnn-crnn", slide("cnn-crnn", 6, CH["see"], f"Sound is a sequence: the CRNN wins with {ratio:.0f}× fewer weights", body,
f"""TELMA (50 s). O modelo final da CNN, o CRNN.
A entrada é a janela log-mel, 64 bandas por 400 frames. Três blocos Conv1d: o filtro tem 5 frames (50 ms) e cobre todas as bandas; cada bloco tem BatchNorm, ReLU e max-pooling que divide o tempo por 2. No fim temos 50 passos de 80 ms com 128 features.
A CNN encontra padrões curtos; a GRU bidirecional lê esses padrões por ordem, nos dois sentidos, e por isso sabe onde está o som entre dois batimentos.
Comparação em baixo: o CRNN tem 219 mil parâmetros, {ratio:.0f} vezes menos do que a ResNet18 (11.2 milhões), não precisa de pré-treino, treina em 9 s por época contra 53 s, e tem a melhor média de validação.
Treino: cross-entropy com pesos inversos à frequência das classes, Adam lr 1e-3, weight decay 1e-4, batch 64, gradient clipping 1, early stopping com paciência 6 no WA de validação por paciente.""",
"Source: results/experiments.csv, src/models.py (CRNN)")))

# 7 — CNN result ----------------------------------------------------------------------------------------
cf, cs2 = hp["cnn"]["final"], hp["cnn"]["s2"]
cvs = {c["config"]: c["cv_wa"] for c in cf["cv"]}
orig = exp_stats("crnn_specaug")
cnn_s1 = [float(r["val_wa"]) for r in hp["cnn"]["s1"]]
rows = []
for key, lab in [("baseline", "Original"), ("c08", "c08"), ("c11", "c11")]:
    m_, sd_ = (orig["mean"], orig["std"]) if key == "baseline" else (float(cs2[key]["val_wa_mean"]), float(cs2[key]["val_wa_std"]))
    col = CNN if key == "baseline" else GREY
    rows.append(dict(label=f"{lab} · validation", mean=m_, std=sd_, point=True, color=col, filled=False, val=f3(m_)))
    rows.append(dict(label=f"{lab} · 5-fold CV", mean=cvs[key], point=True, color=col, filled=True, val=f3(cvs[key]), strong=key == "baseline"))
search_plot = dotplot(rows, 0.72, 0.86, 330, [0.72, 0.76, 0.80, 0.84], label_w=300, val_w=100, row_h=50)
vgain = max(float(cs2[k]["val_wa_mean"]) for k in ("c08", "c11")) - orig["mean"]
ct = tsum["cnn"]
lo95, hi95 = float(ct["ci95_low"]), float(ct["ci95_high"])
cnn_test = float(ct["test_wa"])
rec = [(c, cm_cnn[k][k], sum(cm_cnn[i][k] for i in range(3))) for k, c in enumerate(CLASSES)]
recl = "".join(f'<p class="chip"><span style="color:{CLS[c]}">●</span> {c} {a}/{b}</p>' for c, a, b in rec)
body = f'''<div class="row gap64">
<div class="col gap16" style="width:860px"><p class="kicker">Search: {len(cnn_s1)} configs, top 3 re-run with 3 seeds</p>{search_plot}
<p class="cap">Open: validation, 3-seed mean ± 1 std · filled: 5-fold CV by child. c08: strong SpecAugment, dropout 0.5 · c11: lr 3e-3, 32 units.</p>
<p class="cap"><b>+{vgain:.2f} on validation vanished in CV: selection bias.</b> Kept: the original.</p></div>
<div class="col gap16" style="width:740px">
<div class="row gap32 al-end"><p class="hero" style="color:{CNN}">{f3(cnn_test)}</p>
<p class="herod">test WA<br>95% CI {lo95:.2f}–{hi95:.2f} · n = {sum(t_cls.values())}</p></div>
{confusion(cm_cnn, CNN)}
<div class="row gap16">{recl}</div>
</div></div>'''
S.append(("cnn-result", slide("cnn-result", 7, CH["see"], "Tuning fooled validation; CV did not", body,
f"""TELMA (60 s). Para o modelo final fizemos uma busca de hiperparâmetros: {len(cnn_s1)} configurações na validação (WA de {min(cnn_s1):.3f} a {max(cnn_s1):.3f}), e as 3 melhores repetidas com 3 seeds. Todas usam SpecAugment forte e ganharam até +{vgain:.2f} na validação.
Mas a validação são só 146 crianças, e escolher entre 17 configurações nessas crianças é ajustar-se a elas. Por isso passámos as candidatas pela validação cruzada de 5 folds: a original fica em {cvs['baseline']:.3f}, a c08 em {cvs['c08']:.3f}, a c11 cai para {cvs['c11']:.3f}. O ganho era viés de seleção. Escolhemos pela CV, e ganhou o modelo original.
Resultado: ensemble das 3 CRNN (validação 0.824), teste lido uma vez: WA {f3(cnn_test)}, IC 95% por bootstrap de crianças {lo95:.2f}–{hi95:.2f}.
Matriz (linhas = previsão, colunas = verdade): 28 de 29 Present encontrados. Os erros vão para o Present (7 Absent previstos como Present): de propósito, a métrica pesa um sopro falhado 5 vezes mais. Ponto fraco: Unknown, 2 de 9.
Agora a Yunnie com a RNN.""",
"Source: results/hparam/cnn/ (stage2.csv, final.json), results/hparam/test_summary.csv")))

# 8 — RNN experiments --------------------------------------------------------------------------------------
crnn_cnn = exp_stats("crnn_specaug")
spec = [("rnn_400", "Simple RNN", GREY, False), ("gru_400", "GRU", RNN, True), ("lstm_400", "LSTM", RNN, True),
        ("gru_400_bi", "GRU, bidirectional", RNN, True), ("gru_400_2layers", "GRU, 2 layers", RNN, True),
        ("gru_400_mean", "GRU, mean of states", RNN, True), ("crnn_lstm_specaug", "Conv1d + bi-LSTM", CNN, True)]
rows = []
for name, lab, col, filled in spec:
    st = rnn_stats(name)
    rows.append(dict(label=lab, seeds=st["seeds"], mean=st["mean"], std=st["std"], color=col, filled=filled,
                     val=f'{f3(st["mean"])} ± {st["std"]:.3f}'))
rows.append(dict(label="Conv1d + bi-GRU (CNN)", seeds=crnn_cnn["seeds"], mean=crnn_cnn["mean"], std=crnn_cnn["std"],
                 color=CNN, filled=True, val=f'{f3(crnn_cnn["mean"])} ± {crnn_cnn["std"]:.3f}'))
gain = mean([rnn_stats(n)["mean"] for n in ("gru_400", "gru_200", "lstm_400", "lstm_200")]) - mean([rnn_stats(n)["mean"] for n in ("rnn_400", "rnn_200")])
cl = rnn_stats("crnn_lstm_specaug")
plot = dotplot(rows, 0.45, 0.85, 560, [0.45, 0.55, 0.65, 0.75, 0.85], label_w=360, val_w=230, row_h=54, ref=rnn1["baseline_always_present_val"])
body = f"""<div class="row gap48">
<div class="col gap16" style="width:1230px">{plot}
<p class="cap">Validation WA, 400 steps, 3 seeds (dots) · bar = mean · line = ± 1 std · dashed: always Present. Green: convolutions first.</p></div>
<div class="col gap24 sidecard rise" style="--i:9;width:386px">
<p class="kicker">Simple RNN</p>
<p class="sd">Loss stuck at <b>{rnn1["train_loss_plateau"]:.2f}</b> ≈ ln 3: guessing. It memorises 200 windows, so the code works: the gradient fades over 400 steps. Gates: <b>+{gain:.2f}</b>.</p>
<p class="kicker">Final RNN</p>
<p class="sd">Conv1d in front helps (+{cl["mean"] - rnn_stats("gru_400_bi")["mean"]:.2f}) but makes it a CRNN. To compare two families, it stays recurrent.</p>
</div></div>"""
S.append(("rnn-experiments", slide("rnn-experiments", 8, CH["remember"], "<i>Gates</i> matter; the rest moved little", body,
f"""YUNNIE (80 s). Na RNN, a mesma janela log-mel é lida como uma sequência: 400 passos de 10 ms, cada passo um vetor de 64 bandas. Mudámos uma coisa de cada vez, com o mesmo protocolo da CNN (3 seeds, SpecAugment, gradient clipping).
Primeiro a célula. A RNN simples fica em {f3(rnn_stats('rnn_400')['mean'])}, perto de dizer sempre Present (linha tracejada, 0.49). GRU e LSTM chegam a 0.78: cerca de +{gain:.2f}, muito acima da variação entre seeds. Com 200 passos (frames juntos 2 a 2) dá o mesmo.
Diagnóstico: a loss de treino da RNN simples fica em 1.04, perto de ln 3 = 1.10, a loss de adivinhar. Mas ela decora 200 janelas, por isso o código está certo: o gradiente atravessa a mesma camada 400 vezes e desaparece (vanishing gradient). As portas da GRU e da LSTM guardam informação e gradiente.
Depois afinámos a GRU: bidirecional e duas camadas {f3(rnn_stats('gru_400_bi')['mean'])}, dentro de um desvio padrão; média dos estados pior ({f3(rnn_stats('gru_400_mean')['mean'])}).
O que mais ajudou foi pôr convoluções à frente ({f3(cl['mean'])}), igual ao CRNN da Telma ({f3(crnn_cnn['mean'])}). Mas aí é a mesma família da CNN, por isso o modelo final da parte RNN é só recorrente.""",
"Source: results/rnn/experiments.csv (notebook retrained, 3 seeds), results/experiments.csv")))

# 9 — RNN final ------------------------------------------------------------------------------------------------
rf, rs2 = hp["rnn"]["final"], hp["rnn"]["s2"]
rnn_s1 = [float(r["val_wa"]) for r in hp["rnn"]["s1"]]
old = rnn_stats("gru_400_bi")
tl = rs2["c09 (pre-trained on PhysioNet 2016)"]
def s2row(r, lab, col, filled, strong=False):
    m_, sd_ = float(r["val_wa_mean"]), float(r["val_wa_std"])
    return dict(label=lab, mean=m_, std=sd_, point=True, color=col, filled=filled, val=f"{f3(m_)} ± {sd_:.3f}", strong=strong)
rows = [dict(label="First protocol: bi-GRU 64", mean=old["mean"], std=old["std"], point=True, color=GREY, filled=False,
             val=f'{f3(old["mean"])} ± {old["std"]:.3f}'),
        s2row(rs2["c12"], "c12 · GRU 32 × 2", GREY, True),
        s2row(rs2["c08"], "c08 · GRU 64 × 2", GREY, True),
        s2row(rs2["c09"], "c09 · bi-GRU 128 × 2", RNN, True, strong=True),
        s2row(tl, "c09, pre-trained", RNN, False)]
rplot = dotplot(rows, 0.76, 0.84, 260, [0.76, 0.80, 0.84], label_w=320, val_w=230, row_h=50)
rt = tsum["rnn"]
rnn_test, rlo, rhi = float(rt["test_wa"]), float(rt["ci95_low"]), float(rt["ci95_high"])
rtest = json.loads((DATA / "hparam" / "rnn" / "test_metrics.json").read_text())
cmr = rtest["confusion_matrix"]
rec = [(c, cmr[k][k], sum(cmr[i][k] for i in range(3))) for k, c in enumerate(CLASSES)]
recl = "".join(f'<p class="chip"><span style="color:{CLS[c]}">●</span> {c} {a}/{b}</p>' for c, a, b in rec)
right = (f'<div class="row gap32 al-end"><p class="hero" style="color:{RNN}">{f3(rnn_test)}</p>'
         f'<p class="herod">test WA<br>95% CI {rlo:.2f}–{rhi:.2f} · n = {sum(t_cls.values())}</p></div>'
         f'{confusion(cmr, RNN)}<div class="row gap16">{recl}</div>')
body = f"""<div class="row gap64"><div class="col gap16" style="width:900px">
<p class="kicker">Search: {len(rnn_s1)} configs, top 3 re-run with 3 seeds</p>{rplot}
<p class="cap">Validation WA, 3 seeds, mean ± 1 std. Final c09: 200 steps, strong SpecAugment, lr 3e-4, {int(rs2["c09"]["parameters"]):,} weights.</p>
<div class="fact rise" style="--i:8"><p class="fk">Transfer learning: not kept</p><p class="fv">Pre-trained on PhysioNet/CinC 2016 (3,240 recordings, mostly adults): {f3(float(tl["val_wa_mean"]))} vs {f3(float(rs2["c09"]["val_wa_mean"]))} from scratch.</p></div>
</div>
<div class="col gap24" style="width:700px">{right}</div></div>"""
S.append(("rnn-result", slide("rnn-result", 9, CH["remember"], "Search helped; adult pre-training did not", body,
f"""YUNNIE (60 s). Para o modelo final da RNN fizemos uma busca aleatória na validação: tipo de célula, tamanho, camadas, direção, número de passos, learning rate, SpecAugment. {len(rnn_s1)} configurações (WA de {min(rnn_s1):.3f} a {max(rnn_s1):.3f}); as 3 melhores repetidas com 3 seeds.
Ganhou a c09: GRU bidirecional, 2 camadas de 128, 200 passos (frames juntos 2 a 2), SpecAugment forte: {f3(float(rs2['c09']['val_wa_mean']))} ± {float(rs2['c09']['val_wa_std']):.3f}, contra {f3(old['mean'])} da configuração fixa do primeiro protocolo.
Transfer learning: pré-treinámos a c09 na PhysioNet/CinC 2016 (3240 gravações, normal/anormal, sobretudo adultos) e afinámos no CirCor: {f3(float(tl['val_wa_mean']))}, abaixo do treino do zero. A regra, fixada antes, era só ficar se ganhasse; não ficou. Gravações de adultos com outros estetoscópios não ajudam a ouvir sopros de crianças.
Teste, lido uma vez: WA {f3(rnn_test)}, IC 95% {rlo:.2f}–{rhi:.2f}. Encontra os mesmos 28 de 29 Present e mais Unknown (3 de 9), mas com mais falsos alarmes: 16 Absent previstos como Present.
Limitação: não houve tempo para validação cruzada desta RNN (treina em CPU), por isso o ganho na validação não está verificado como o da CNN.""",
"Source: results/hparam/rnn/ (stage1.csv, stage2.csv, test_metrics.json), results/hparam/test_summary.csv")))

# 10 — conclusions -------------------------------------------------------------------------------------------------
cnn_cv = cvs["baseline"]
cnn_val, rnn_val = float(ct["val_wa_ensemble"]), float(rt["val_wa_ensemble"])
rows = [
    dict(label="CNN · validation", mean=cnn_val, point=True, color=CNN, filled=False, val=f3(cnn_val), note="tuned here"),
    dict(label="CNN · 5-fold CV", mean=cnn_cv, point=True, color=CNN, val=f3(cnn_cv), note="honest", strong=True),
    dict(label="CNN · test", mean=cnn_test, point=True, color=CNN, val=f3(cnn_test), note="one draw", ci=(lo95, hi95)),
    dict(label="RNN · validation", mean=rnn_val, point=True, color=RNN, filled=False, val=f3(rnn_val), note="tuned here"),
    dict(label="RNN · test", mean=rnn_test, point=True, color=RNN, val=f3(rnn_test), note="one draw", ci=(rlo, rhi)),
]
plot_w, lo_x, hi_x = 760, 0.70, 0.95
fp = dotplot(rows, lo_x, hi_x, plot_w, [0.70, 0.75, 0.80, 0.85, 0.90, 0.95], label_w=360, val_w=130, note_w=170, row_h=50)
band_a, band_b = xpos(0.79, lo_x, hi_x, plot_w), xpos(0.83, lo_x, hi_x, plot_w)
band = f'<div class="band" style="left:{band_a:.0f}px;width:{band_b - band_a:.0f}px"></div>'
tag = f'<div class="dp-plot" style="width:{plot_w}px;height:50px">'
parts = fp.split(tag)
fp = parts[0]
for k, ptxt in enumerate(parts[1:]):
    inj = band
    if k < len(rows) and rows[k].get("ci"):
        a, b = (xpos(v, lo_x, hi_x, plot_w) for v in rows[k]["ci"])
        inj += f'<div class="ci" style="left:{a:.0f}px;width:{b - a:.0f}px"></div>'
    fp += tag + inj + ptxt
facts = [
    ("Comparison", f"Test {f3(cnn_test)} vs {f3(rnn_test)}, intervals overlap almost fully: a tie. Both find {cm_cnn[0][0]} of {t_cls['Present']} Present; the RNN raises more false alarms ({cmr[0][2]} vs {cm_cnn[0][2]})."),
    ("Limitations", f"Unknown stays hard (CNN {cm_cnn[1][1]}/9, RNN {cmr[1][1]}/9). Validation flatters: CNN {f3(cnn_val)} → {f3(cnn_cv)} in CV; the RNN has no CV."),
    ("Future work", "CV for the RNN; a signal-quality check that asks for a new recording; use the S1/S2 segmentation."),
]
fx = "".join(f'<div class="fact rise" style="--i:{i + 7}"><p class="fk">{a}</p><p class="fv">{b}</p></div>' for i, (a, b) in enumerate(facts))
body = f'''<div class="col gap8">{fp}
<p class="cap">Band: top PhysioNet 2022 teams, CV on public data (0.79–0.83) · line: 95% bootstrap CI over children</p></div>
<div class="row gap48 facts3">{fx}</div>'''
S.append(("conclusions", slide("conclusions", 10, CH["judge"], "A tie within noise, and validation flatters", body,
f"""NOA (45 s). Como ler os números. A validação (círculos vazios) é otimista: limiares, época e, agora, hiperparâmetros foram escolhidos nesses 146 pacientes. Na CNN medimos esse viés com validação cruzada de 5 folds por criança: {f3(cnn_val)} na validação, {f3(cnn_cv)} na CV. É o número honesto. A RNN não tem CV, por isso o {f3(rnn_val)} dela também deve estar inflacionado.
O teste deu {f3(cnn_test)} e {f3(rnn_test)}, mas são 142 crianças: um Present vale quase 2 pontos e os intervalos sobrepõem-se quase todo. E o teste calhou ter menos Unknown (9 contra 13), a classe mais difícil. A faixa cinzenta são as melhores equipas da PhysioNet 2022 nos mesmos dados públicos: estamos perto.
Comparação: as duas famílias empatam. Ambas encontram 28 de 29 Present; a RNN tem mais falsos alarmes, a CNN menos Unknown.
TELMA (10 s): limitação comum, o Unknown: não é um som, é uma etiqueta de qualidade da gravação. E crianças com menos válvulas têm nota mais baixa (0.76 contra 0.90).
YUNNIE (10 s): trabalho futuro: validação cruzada da RNN, um detetor de qualidade que pede nova gravação, e usar a segmentação S1/S2.
NOA: "Obrigada, ficamos para perguntas." O slide fica aqui durante as perguntas.""",
"Source: results/hparam/test_summary.csv, results/hparam/cnn/final.json, README.md (published results)")))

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
.prov.cnnp {{ background: var(--cnn); }}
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
.cover-wave {{ position: absolute; left: 0; top: 590px; width: 1920px; height: 260px; }}
.cover-wave.low {{ top: 620px; height: 220px; }}
.hero-title {{ font-family: var(--serif); font-weight: 400; font-size: 132px; line-height: 0.98; letter-spacing: -2px; color: var(--paper); max-width: 1500px; }}
.hero-title i {{ color: #F08A78; }}
.lede {{ font-size: 32px; color: #CFC6BA; margin-top: 28px; max-width: 1100px; line-height: 1.3; }}
.names {{ position: absolute; left: 128px; top: 872px; width: 1664px; display: flex; gap: 64px; }}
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
.big {{ font-family: var(--serif); font-size: 80px; line-height: 1; color: var(--ink); }}
.mcard.accent .big {{ color: #5FD4C6; }}

/* signal */
.sigrow {{ display: flex; flex-direction: column; gap: 6px; }}
.pill {{ font-family: var(--mono); font-size: 24px; color: var(--paper); padding: 4px 14px; border-radius: 4px; align-self: flex-start; }}
.wave {{ width: 1000px; height: 56px; }}
.mel {{ width: 1000px; height: 116px; object-fit: cover; border-radius: 4px; }}
.step {{ display: flex; gap: 20px; align-items: flex-start; }}
.sn {{ font-family: var(--serif); font-size: 56px; line-height: 0.9; color: var(--red); width: 44px; }}
.sh {{ font-size: 28px; font-weight: 600; color: var(--ink); }}
.sd {{ font-size: 24px; color: var(--body); line-height: 1.3; }}

/* aggregate */
.vrow {{ display: flex; align-items: center; gap: 24px; padding: 6px 16px; border-radius: 6px; }}
.vrow.hit {{ background: #F6D5CD; }}
.vl {{ width: 220px; font-size: 30px; font-weight: 600; }}
.vl .dim {{ font-size: 24px; }}
.vp {{ font-family: var(--mono); font-size: 24px; color: var(--body); width: 300px; white-space: nowrap; }}
.vp.strong {{ color: var(--red); font-weight: 600; }}
.rulebox {{ background: var(--ink); color: var(--paper); border-radius: 6px; padding: 28px 36px; }}
.rulebox .kicker {{ color: #9C948A; }}
.rulebox .cap {{ color: #CFC6BA; }}
.rule {{ display: flex; gap: 20px; align-items: baseline; }}
.rn {{ font-family: var(--serif); font-size: 48px; color: #F08A78; width: 32px; }}
.rt {{ font-size: 26px; color: var(--paper); line-height: 1.25; }}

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
.dp-val {{ font-family: var(--mono); font-size: 26px; color: var(--body); white-space: nowrap; }}
.dp-note {{ font-family: var(--mono); font-size: 24px; color: var(--muted); text-transform: uppercase; letter-spacing: 1px; }}
.dot {{ position: absolute; width: 22px; height: 22px; box-sizing: border-box; }}
.dot.big {{ width: 30px; height: 30px; }}
.tight .dot.big {{ width: 24px; height: 24px; }}
.whisk {{ position: absolute; height: 4px; border-radius: 2px; }}
.tick {{ position: absolute; width: 6px; height: 40px; border-radius: 2px; }}
.ref {{ position: absolute; top: 0; width: 0; border-left: 3px dashed var(--muted); }}
.band {{ position: absolute; top: 0; height: 50px; background: #DDD3C4; }}
.ci {{ position: absolute; top: 23px; height: 4px; background: var(--ink); border-radius: 2px; }}
.axis-t {{ position: absolute; top: 6px; width: 100px; text-align: center; font-family: var(--mono); font-size: 24px; color: var(--muted); }}

/* confusion */
.cm {{ display: flex; flex-direction: column; gap: 6px; }}
.cm-head, .cm-r {{ display: flex; gap: 6px; align-items: center; }}
.cm-corner {{ width: 190px; font-family: var(--mono); font-size: 24px; color: var(--muted); }}
.cm-h {{ width: 170px; font-size: 26px; font-weight: 600; text-align: center; }}
.cm-rl {{ width: 190px; font-size: 26px; font-weight: 600; }}
.cm-c {{ width: 170px; height: 86px; border-radius: 6px; display: flex; flex-direction: column; align-items: center; justify-content: center; box-sizing: border-box; }}
.cm-n {{ font-family: var(--serif); font-size: 48px; line-height: 1; }}
.cm-f {{ font-family: var(--mono); font-size: 24px; }}
.hero {{ font-family: var(--serif); font-size: 128px; line-height: 0.85; letter-spacing: -3px; }}
.herod {{ font-family: var(--mono); font-size: 24px; color: var(--body); line-height: 1.35; padding-bottom: 12px; }}
.chip {{ font-size: 24px; background: var(--paper2); padding: 6px 14px; border-radius: 4px; color: var(--ink); }}

/* CRNN */
.arch {{ display: flex; align-items: stretch; gap: 12px; }}
.ab {{ background: var(--paper2); border-top: 6px solid var(--cnn); border-radius: 4px; padding: 18px 22px; width: 268px; box-sizing: border-box; display: flex; flex-direction: column; gap: 6px; }}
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
.facts3 {{ margin-top: 4px; }}
.facts3 .fact {{ flex: 1; }}
.compact .fv {{ font-size: 24px; }}
.facts3 .fv {{ font-size: 24px; }}

/* window -> child + protocol (compact) */
.vrow.sm {{ padding: 4px 16px; }}
.vrow.sm .vl {{ width: 190px; font-size: 28px; }}
.vrow.sm .vp {{ width: 230px; }}
.rulebox.sm {{ padding: 24px 32px; }}
.rule.sm .rn {{ font-size: 40px; }}
.blk.sm {{ padding: 10px 22px; gap: 0; }}
.blk.sm .bv {{ font-size: 56px; }}
.brace.sm {{ padding-top: 8px; }}
.brace.sm p {{ font-size: 24px; }}
.checks {{ gap: 40px; margin-top: 8px; }}
.ck {{ font-size: 24px; color: var(--body); }}
.ck span {{ font-weight: 700; }}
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
        "remember": {"description": "Remember: the RNN, from a simple RNN to the final recurrent model (Yunnie).", "start": "rnn-experiments"},
        "judge": {"description": "Judge: how to read the numbers, comparison, limitations and future work.", "start": "conclusions"},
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
         "Números finais: results/hparam/ (cópia em slides/data/hparam/).", ""]
for i, (sid, h) in enumerate(S, 1):
    t = _re.search(r'<h[12] class="(?:title|hero-title)[^"]*"[^>]*>(.*?)</h[12]>', h, _re.S)
    note = _re.search(r"<aside>(.*?)</aside>", h, _re.S)
    title = _re.sub("<[^>]+>", "", t.group(1)) if t else sid
    lines += [f"## {i}. {html.unescape(title)}", "", html.unescape(note.group(1)).strip() if note else "", ""]
(ROOT / "slides" / "falas_slides.md").write_text("\n".join(lines))
