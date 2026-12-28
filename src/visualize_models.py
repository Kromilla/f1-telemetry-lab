#!/usr/bin/env python3
"""
Dashboards de los modelos de Machine Learning (estética F1 TV, dark mode).

    python src/visualize_models.py

Genera en outputs/ (1920×1080):
    model_benchmark_dashboard.png   comparativa de modelos, coeficientes y real vs predicho
    tire_degradation_curves.png     degradación real vs modelada por compuesto y punto de caída
    pit_window_dashboard.png        curvas ROC, probabilidad de pit por edad de neumático y variables clave
"""
from __future__ import annotations

import hashlib
import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle
from matplotlib.text import Text
from sklearn.base import clone
from sklearn.metrics import get_scorer, roc_auc_score, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_duel import glow_line, header_bar, setup_fonts  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "f1_race_laps.csv"
MODELS = ROOT / "models"
OUT = ROOT / "outputs"

BG = "#090C12"
PANEL = "#0F141E"
CARD = "#121826"
GRID = "#232A3A"
EDGE = "#263044"
FG = "#F2F4F8"
MUTED = "#9AA3B5"
ACCENT = "#FFD166"
NEON = "#FF2D55"
CYAN = "#27F4D2"
BLUE = "#5B8DEF"
PURPLE = "#B388FF"
ORANGE = "#FF9F43"
COMPOUNDS = ["SOFT", "MEDIUM", "HARD"]
COMPOUND_COLORS = {"SOFT": "#FF3B5C", "MEDIUM": "#FFD166", "HARD": "#E8ECF4"}
COMPOUND_ES = {"SOFT": "Blando", "MEDIUM": "Medio", "HARD": "Duro"}
MODEL_COLORS = [CYAN, BLUE, PURPLE, ORANGE, "#7EE787", "#FF6EB4", "#A0A8B8"]

FEATURE_ES = {
    "tyre_life": "Edad del neumático",
    "stint": "Número de stint",
    "race_fraction": "Fracción de carrera",
    "fuel_load_est": "Combustible estimado",
    "laps_remaining": "Vueltas restantes",
    "track_temp": "Temp. de pista",
    "air_temp": "Temp. ambiente",
    "humidity": "Humedad",
    "fresh_tyre": "Neumático nuevo",
    "lap_time_delta_s": "Ritmo vs mediana",
    "pace_trend_s": "Tendencia de ritmo",
    "position": "Posición",
    "compound": "Compuesto",
    "driver": "Piloto",
    "team": "Equipo",
    "circuit": "Circuito",
}
W, H = 1920, 1080


def es(x, d=3, sign=False):
    from decimal import Decimal, ROUND_HALF_UP
    q = Decimal(str(float(x))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)
    if q == 0:
        q = abs(q)
    return (f"{q:+.{d}f}" if sign else f"{q:.{d}f}").replace(".", ",")


def num(n):
    return f"{int(n):,}".replace(",", ".")


def short(name):
    return {"Dummy (mediana)": "Dummy (mediana)", "Dummy (clase mayoritaria)": "Dummy (prior)"}.get(name, name)


def text(fig, x, y, s, size=14, color=FG, weight="normal", ha="left", va="center", **kw):
    return fig.text(x / W, 1 - y / H, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, **kw)


def box(fig, x, y, w, h, ec=EDGE, fc=PANEL, lw=1.2):
    fig.patches.append(FancyBboxPatch(
        (x / W, 1 - (y + h) / H), w / W, h / H,
        boxstyle="round,pad=0,rounding_size=0.008", mutation_aspect=W / H,
        transform=fig.transFigure, fc=fc, ec=ec, lw=lw, zorder=-10))


def axes(fig, x, y, w, h, grid="x"):
    ax = fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
    ax.set_facecolor(PANEL)
    ax.set_axisbelow(True)
    if grid:
        ax.grid(True, axis=grid, color=GRID, lw=0.8)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(labelsize=13, length=0, colors=MUTED, pad=3)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    from matplotlib.ticker import FuncFormatter
    fmt = FuncFormatter(lambda v, _: es(v, 1).replace(",0", "") if abs(v - round(v)) < 1e-8 else es(v, 1))
    ax.xaxis.set_major_formatter(fmt)
    ax.yaxis.set_major_formatter(fmt)
    return ax


def base(title, subtitle, kpis, footer):
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    fig.patch.set_facecolor(BG)
    header_bar(fig)
    text(fig, 48, 62, title, 34, FG, "bold")
    text(fig, 50, 108, subtitle, 16, MUTED)
    text(fig, 1872, 62, "F1 TELEMETRY LAB", 18, ACCENT, "bold", ha="right")
    gap = 20
    kw = (1824 - gap * (len(kpis) - 1)) / len(kpis)
    for i, (label, value, sub, color) in enumerate(kpis):
        x = 48 + i * (kw + gap)
        box(fig, x, 140, kw, 126, ec=EDGE, fc=CARD)
        fig.patches.append(Rectangle((x / W, 1 - 252 / H), 5 / W, 98 / H,
                                     transform=fig.transFigure, fc=color, ec="none"))
        text(fig, x + 24, 164, label, 13.5, MUTED, "bold", )
        size = 30
        if len(value) > 17:
            size = 24
        text(fig, x + 24, 202, value, size - 2, color, "bold")
        text(fig, x + 24, 246, sub, 13.5, FG)
    text(fig, 48, 1052, footer, 12.5, MUTED)
    text(fig, 1872, 1052, "Datos: FastF1", 12.5, MUTED, ha="right")
    return fig


def panel(fig, x, y, w, h, title, subtitle=None):
    box(fig, x, y, w, h)
    text(fig, x + 24, y + 32, title, 20, FG, "bold")
    if subtitle:
        text(fig, x + 24, y + 64, subtitle, 13.5, MUTED)


def legend(fig_or_ax, handles, **kw):
    defaults = dict(frameon=False, fontsize=13, labelcolor=FG, handlelength=2.0,
                    borderaxespad=0, columnspacing=1.6, handletextpad=0.7)
    defaults.update(kw)
    return fig_or_ax.legend(handles=handles, **defaults)


def save(fig, path):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    # Solo textos visibles: excluye etiquetas de ticks fuera del rango de los ejes.
    hidden = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                loc = tick.get_loc()
                if loc is not None and (loc < lo - 1e-9 or loc > hi + 1e-9):
                    hidden.update([id(tick.label1), id(tick.label2)])
    items = []
    for t in fig.findobj(Text):
        if id(t) in hidden or not t.get_visible() or not t.get_text().strip():
            continue
        bb = t.get_window_extent(renderer)
        if bb.width <= 0 or bb.height <= 0:
            continue
        items.append((t.get_text(), bb))
        if bb.x0 < 0 or bb.y0 < 0 or bb.x1 > W or bb.y1 > H:
            print(f"[aviso] {path.name}: texto fuera de la imagen: {t.get_text()!r}")
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = items[i][1], items[j][1]
            dx = min(a.x1, b.x1) - max(a.x0, b.x0)
            dy = min(a.y1, b.y1) - max(a.y0, b.y0)
            if dx > 2 and dy > 2:
                print(f"[aviso] {path.name}: solapamiento {items[i][0]!r} / {items[j][0]!r}")
    fig.savefig(path, dpi=100, facecolor=BG)
    plt.close(fig)
    print("Guardado", path)


def grouped_importance(pipe, X, y, feats, scoring, n_repeats=5):
    """Importancia por permutación de cada variable original (incluye sus columnas one-hot)."""
    rng = np.random.default_rng(42)
    scorer = get_scorer(scoring)
    base_score = scorer(pipe, X, y)
    out = {}
    for feat in feats:
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[feat] = rng.permutation(Xp[feat].to_numpy())
            drops.append(base_score - scorer(pipe, Xp, y))
        out[feat] = float(np.mean(drops))
    return out


def glow_barh(ax, y, v, color, height=0.5, left=0):
    ax.barh(y, v, left=left, height=height * 1.45, color=color, alpha=0.13, lw=0, zorder=2)
    ax.barh(y, v, left=left, height=height, color=color, alpha=0.96, lw=0, zorder=3)


def feature_label(pipe, full):
    kind, name = full.split("__", 1)
    if kind == "num":
        return FEATURE_ES.get(name, name)
    for cat in ["compound", "driver", "team", "circuit"]:
        if name.startswith(cat + "_"):
            value = name[len(cat) + 1:]
            if cat == "compound":
                value = value
            return f"{FEATURE_ES[cat]}: {value}"
    return name


# ------------------------------------------------------------------ dashboard 1
def plot_benchmark(df, metrics, bundle, oof, path):
    reg = metrics["regression"]
    best = reg["best_model"]
    models = reg["models"]
    b = models[best]
    dummy = next((v for k, v in models.items() if k.startswith("Dummy")), None)
    improvement = (1 - b["mae_s"] / dummy["mae_s"]) * 100 if dummy else 0
    yt, yp = oof["y_true"].to_numpy(), oof["y_pred"].to_numpy()
    mae = float(np.mean(np.abs(yt - yp)))
    within = float(np.mean(np.abs(yt - yp) <= mae) * 100)

    fig = base(
        "Benchmark de modelos de tiempo de vuelta",
        f"Delta por vuelta respecto a la mediana de carrera  ·  {num(metrics['dataset']['n_laps'])} vueltas limpias"
        f"  ·  {metrics['dataset']['n_races']} carreras  ·  validación Leave-One-Race-Out",
        [
            ("MEJOR MODELO", best, "Menor MAE out-of-fold", ACCENT),
            ("MAE", f"{es(b['mae_s'])} s", f"{es(improvement, 1)} % menos error que el Dummy", CYAN),
            ("RMSE", f"{es(b['rmse_s'])} s", "Raíz del error cuadrático medio", BLUE),
            ("R²", es(b["r2"]), "Varianza explicada en carreras no vistas", NEON),
        ],
        "Cada vuelta se predice con un modelo que no vio su carrera.  Coeficientes: modelo final ajustado con todas las carreras.",
    )

    # Ranking
    panel(fig, 48, 290, 650, 732, "Ranking de modelos", "Barras: MAE en segundos (menor es mejor)")
    names = sorted(models, key=lambda k: models[k]["mae_s"])
    ax = axes(fig, 270, 410, 255, 525, grid="x")
    max_mae = max(models[n]["mae_s"] for n in names)
    ax.set_xlim(0, max_mae)
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([])
    for i, n in enumerate(names):
        text(fig, 74, 410 + (i + 0.5) / len(names) * 525, short(n), 14.5,
             ACCENT if n == best else FG, "bold" if n == best else "normal")
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_xlabel("MAE (s)", fontsize=14, labelpad=12)
    text(fig, 590, 392, "MAE", 13.5, MUTED, "bold", ha="center")
    text(fig, 660, 392, "R²", 13.5, MUTED, "bold", ha="center")
    for i, n in enumerate(names):
        col = ACCENT if n == best else ("#596274" if n.startswith("Dummy") else BLUE)
        v = models[n]["mae_s"]
        glow_barh(ax, i, v, col, height=0.38)
        cy = 410 + (i + 0.5) / len(names) * 525
        text(fig, 590, cy, es(v), 15, ACCENT if n == best else FG, "bold" if n == best else "normal", ha="center")
        text(fig, 660, cy, es(models[n]["r2"]), 15, ACCENT if n == best else CYAN,
             "bold" if n == best else "normal", ha="center")

    # Coeficientes / importancia
    pipe = bundle["pipeline"]
    feats = bundle["features_num"] + bundle["features_cat"]
    imp = grouped_importance(pipe, df[feats], df["lap_time_delta_s"], feats, "neg_mean_absolute_error")
    model = pipe.named_steps["model"]
    if hasattr(model, "coef_"):
        panel(fig, 718, 290, 554, 732, f"Coeficientes principales · {best}",
              "Mayor efecto absoluto · numéricas por 1 desv. estándar")
        fn = pipe.named_steps["pre"].get_feature_names_out()
        coef = np.ravel(model.coef_)
        idx = np.argsort(-np.abs(coef))[:10]
        labels = [feature_label(pipe, fn[i]) for i in idx]
        vals = coef[idx]
        ax2 = axes(fig, 948, 395, 292, 470, grid="x")
        lim = float(np.max(np.abs(vals))) * 1.65
        ax2.set_xlim(-lim, lim)
        ax2.set_ylim(len(vals) - 0.5, -0.5)
        ax2.set_yticks(range(len(vals)))
        ax2.set_yticklabels(labels, fontsize=13.5, color=FG)
        for i, v in enumerate(vals):
            col = NEON if v > 0 else CYAN
            glow_barh(ax2, i, v, col, height=0.43)
            ax2.text(v + (0.04 * lim if v >= 0 else -0.04 * lim), i, es(v, 2, sign=True),
                     va="center", ha="left" if v >= 0 else "right", fontsize=12.5, color=FG)
        ax2.axvline(0, color="#657086", lw=1.1, zorder=4)
        ax2.set_xticks([-0.5, 0, 0.5])
        ax2.set_xlabel("Efecto sobre el tiempo (s)", fontsize=14, labelpad=10)
        legend(fig, [Patch(fc=NEON, label="Más lento"), Patch(fc=CYAN, label="Más rápido")],
               loc="center left", bbox_to_anchor=(742 / W, 1 - 990 / H), ncol=2)

    else:
        panel(fig, 718, 290, 554, 732, f"Importancia · {best}", "Aumento del MAE al permutar cada variable")
        items = sorted(imp.items(), key=lambda kv: -kv[1])[:10]
        ax2 = axes(fig, 948, 410, 292, 540, grid="x")
        vals = [max(v, 0) for _, v in items]
        ax2.set_ylim(len(items) - .5, -.5)
        ax2.set_yticks(range(len(items)))
        ax2.set_yticklabels([FEATURE_ES.get(k, k) for k, _ in items], color=FG)
        for i, v in enumerate(vals):
            glow_barh(ax2, i, v, PURPLE)
        ax2.set_xlabel("Aumento del MAE (s)", fontsize=14)

    # Real vs predicho
    panel(fig, 1292, 290, 580, 732, "Real vs predicho", f"Predicciones out-of-fold de {best}")
    ax3 = axes(fig, 1370, 395, 470, 470, grid="both")
    lo = float(np.floor(min(yt.min(), yp.min())))
    hi = float(np.ceil(max(yt.max(), yp.max())))
    cmap = LinearSegmentedColormap.from_list("f1", ["#17243A", "#245B78", "#20BFAE", "#27F4D2", "#E8FFF9"])
    xs = np.array([lo, hi])
    ax3.fill_between(xs, xs - mae, xs + mae, color=ACCENT, alpha=0.13, lw=0, zorder=1)
    ax3.hexbin(yt, yp, gridsize=38, extent=(lo, hi, lo, hi), cmap=cmap, mincnt=1,
               bins="log", linewidths=0, zorder=2)
    ax3.plot(xs, xs - mae, color=ACCENT, lw=1.1, ls=":", zorder=3)
    ax3.plot(xs, xs + mae, color=ACCENT, lw=1.1, ls=":", zorder=3)
    glow_line(ax3, xs, xs, NEON, lw=1.8, zorder=4, ls="--")
    ax3.set_xlim(lo, hi)
    ax3.set_ylim(lo, hi)
    ax3.set_xlabel("Delta real (s)", fontsize=14, labelpad=10)
    ax3.set_ylabel("Delta predicho (s)", fontsize=14, labelpad=10)
    legend(fig, [
        Line2D([0], [0], color=NEON, lw=2, ls="--", label="Predicción perfecta"),
        Patch(fc=ACCENT, alpha=.35, label=f"Banda ±MAE ({es(mae)} s)"),
    ], loc="center left", bbox_to_anchor=(1316 / W, 1 - 970 / H), ncol=2)
    text(fig, 1316, 1002, f"{es(within, 1)} % de las vueltas caen dentro de la banda", 13, MUTED)
    save(fig, path)
    return imp


# ------------------------------------------------------------------ dashboard 2
def degradation_analysis(df, bundle):
    """Degradación dentro de cada stint, descontando el efecto del avance de carrera."""
    pipe = bundle["pipeline"]
    feats = bundle["features_num"] + bundle["features_cat"]
    d = df.copy().reset_index(drop=True)
    ref = d[feats].copy()
    ref["race_fraction"] = 1.0
    ref["fuel_load_est"] = 0.0
    d["progress_effect"] = pipe.predict(d[feats]) - pipe.predict(ref)
    d["adjusted"] = d["lap_time_delta_s"] - d["progress_effect"]

    start, end = d[feats].copy(), d[feats].copy()
    start["race_fraction"], start["fuel_load_est"] = 0.0, 1.0
    end["race_fraction"], end["fuel_load_est"] = 1.0, 0.0
    total_gain = float(np.mean(pipe.predict(start) - pipe.predict(end)))

    rows, info = [], {}
    for c in COMPOUNDS:
        s = d[d["compound"] == c].copy().reset_index(drop=True)
        if s.empty:
            continue
        codes, _ = pd.factorize(s["race_id"].astype(str) + "|" + s["driver"].astype(str) + "|" + s["stint"].astype(str))
        age = s["tyre_life"].to_numpy(float)
        y = s["adjusted"].to_numpy(float)

        def demean(a):
            a = np.asarray(a, float)
            if a.ndim == 1:
                return a - (np.bincount(codes, weights=a) / np.bincount(codes))[codes]
            return np.column_stack([demean(a[:, j]) for j in range(a.shape[1])])

        yy = demean(y)

        def fit(k=None):
            cols = [age] if k is None else [age, np.maximum(0, age - k)]
            A = demean(np.column_stack(cols))
            beta = np.linalg.lstsq(A, yy, rcond=None)[0]
            sse = float(np.sum((yy - A @ beta) ** 2))
            return beta, sse

        lin, sse0 = fit()
        lo = int(max(2, np.floor(np.quantile(age, .02))))
        hi = int(np.floor(np.quantile(age, .97)))
        candidates = []
        for k in range(lo + 4, hi - 3):
            if np.sum(age > k) < 80 or np.sum(age <= k) < 80:
                continue
            beta, sse = fit(k)
            if beta[1] > 0:
                candidates.append((sse, k, beta))
        n = len(s)
        best_candidate = min(candidates, key=lambda t: t[0]) if candidates else None
        cliff = None
        delta_bic = None
        candidate_age = None
        if best_candidate:
            sse1, candidate_age, beta1 = best_candidate
            # BIC: el modelo segmentado añade una pendiente y la ubicación del corte.
            delta_bic = float(n * np.log(sse0 / sse1) - 2 * np.log(n))
            if delta_bic > 0:
                cliff = int(candidate_age)

        if cliff is not None:
            slope, extra = float(best_candidate[2][0]), float(best_candidate[2][1])
        else:
            slope, extra = float(lin[0]), 0.0

        def curve(t):
            t = np.asarray(t, float)
            out = slope * (t - lo)
            if cliff is not None:
                out = out + extra * (np.maximum(0, t - cliff) - max(0, lo - cliff))
            return out

        fitted = curve(age)
        observed = yy + (np.bincount(codes, weights=fitted) / np.bincount(codes))[codes]

        # Dependencia parcial del modelo ganador, con la misma corrección de avance.
        sample = s.sample(n=min(len(s), 500), random_state=42)
        grid = np.arange(lo, hi + 1)
        ml = []
        for t in grid:
            X = sample[feats].copy()
            X["tyre_life"] = float(t)
            ml.append(float(np.mean(pipe.predict(X))))
        ml = np.asarray(ml) - ml[0]

        width = 2 if hi - lo <= 24 else 3
        for a in range(lo, hi + 1, width):
            z = min(a + width - 1, hi)
            m = (age >= a) & (age < z + 1)
            if m.sum() < 15:
                continue
            rows.append({
                "compound": c, "tyre_life": float(np.mean(age[m])), "n": int(m.sum()),
                "real_mean": float(np.mean(observed[m])),
                "real_q25": float(np.quantile(observed[m], .25)),
                "real_q75": float(np.quantile(observed[m], .75)),
                "degradation_model": float(curve(np.mean(age[m]))),
                "winner_model": float(np.interp(np.mean(age[m]), grid, ml)),
            })
        info[c] = {
            "n_laps": int(n),
            "age_range": [lo, hi],
            "linear_loss_s_per_lap": round(float(lin[0]), 4),
            "loss_before_s_per_lap": round(slope, 4),
            "loss_after_s_per_lap": round(slope + extra, 4) if cliff is not None else None,
            "tire_cliff_lap": cliff,
            "candidate_breakpoint_lap": int(candidate_age) if candidate_age is not None else None,
            "delta_bic": round(delta_bic, 2) if delta_bic is not None else None,
            "winner_loss_s_per_lap": round(float((ml[-1] - ml[0]) / (grid[-1] - grid[0])), 4),
            "_grid": grid,
            "_curve": curve(grid),
            "_ml": ml,
        }
    return pd.DataFrame(rows), info, total_gain


def plot_degradation(df, bundle, path):
    deg, info, total_gain = degradation_analysis(df, bundle)
    kpis = []
    for c in COMPOUNDS:
        if c not in info:
            continue
        r = info[c]
        cliff = r["tire_cliff_lap"]
        sub = (f"Caída estimada: {cliff} vueltas" if cliff is not None else "Sin caída brusca estadísticamente clara")
        kpis.append((f"{c}  ·  {COMPOUND_ES[c].upper()}", f"{es(r['linear_loss_s_per_lap'], 3, sign=True)} s/vuelta",
                     sub, COMPOUND_COLORS[c]))
    kpis.append(("AVANCE DE CARRERA", f"{es(-total_gain, 2, sign=True)} s",
                 f"Efecto estimado por {bundle['model_name']} de inicio a fin", BLUE))
    fig = base(
        "Degradación de neumáticos: real vs modelada",
        "Pérdida de ritmo por edad del neumático, descontando el avance de carrera y las diferencias entre stints",
        kpis,
        "Análisis descriptivo con efectos fijos por stint.  Las tarjetas muestran la pendiente lineal media.  Se omite el 3 % de neumáticos más viejos de cada compuesto.",
    )

    all_lo, all_hi = [], []
    for c in info:
        q = deg[deg.compound == c]
        all_lo += [q.real_q25.min(), info[c]["_curve"].min(), info[c]["_ml"].min()]
        all_hi += [q.real_q75.max(), info[c]["_curve"].max(), info[c]["_ml"].max()]
    ymin = np.floor((min(all_lo) - .1) * 2) / 2
    ymax = np.ceil((max(all_hi) + .1) * 2) / 2

    pw = (1824 - 40) / 3
    for j, c in enumerate(COMPOUNDS):
        if c not in info:
            continue
        r = info[c]
        col = COMPOUND_COLORS[c]
        x = 48 + j * (pw + 20)
        panel(fig, x, 290, pw, 732, f"{c}  ·  {COMPOUND_ES[c]}", f"{num(r['n_laps'])} vueltas limpias")
        ax = axes(fig, x + 78, 385, pw - 108, 425, grid="both")
        q = deg[deg.compound == c]
        ax.fill_between(q.tyre_life, q.real_q25, q.real_q75, color=col, alpha=.12, lw=0, zorder=1)
        ax.scatter(q.tyre_life, q.real_mean, s=48, color=FG, edgecolor=BG, lw=1.0, zorder=5)
        glow_line(ax, r["_grid"], r["_curve"], col, lw=3.0, zorder=4)
        ax.plot(r["_grid"], r["_ml"], color=CYAN, lw=2.0, ls=(0, (5, 3)), zorder=4)
        ax.set_ylim(ymin, ymax)
        lo, hi = r["age_range"]
        ax.set_xlim(lo - .5, hi + .5)
        ax.set_xlabel("Edad del neumático (vueltas)", fontsize=14, labelpad=10)
        if j == 0:
            ax.set_ylabel("Pérdida acumulada (s)", fontsize=14, labelpad=10)

        cliff = r["tire_cliff_lap"]
        if cliff is not None:
            cy = float(np.interp(cliff, r["_grid"], r["_curve"]))
            ax.axvline(cliff, color=PURPLE, lw=1.6, ls="--", zorder=3)
            ax.scatter([cliff], [cy], s=230, facecolors="none", edgecolors=PURPLE, lw=2.4, zorder=6)
            ax.axvspan(cliff, hi + .5, color=PURPLE, alpha=.06, lw=0, zorder=0)

        legend(ax, [
            Line2D([0], [0], marker="o", color="none", markerfacecolor=FG, markeredgecolor=BG, markersize=7, label="Real (media)"),
            Patch(fc=col, alpha=.25, label="P25–P75"),
            Line2D([0], [0], color=col, lw=3, label="Degradación"),
            Line2D([0], [0], color=CYAN, lw=2, ls="--", label=bundle["model_name"]),
        ], loc="upper left", ncol=2, fontsize=12.5, borderaxespad=.6)

        # Detalle inferior
        fig.patches.append(Rectangle(((x + 24) / W, 1 - 885 / H), (pw - 48) / W, 1 / H,
                                     transform=fig.transFigure, fc=GRID, ec="none"))
        if cliff is not None:
            text(fig, x + 24, 915, f"TIRE CLIFF  ·  {cliff} VUELTAS", 17, PURPLE, "bold")
            text(fig, x + 24, 953,
                 f"Antes: {es(r['loss_before_s_per_lap'], 3, True)} s/vuelta     Después: {es(r['loss_after_s_per_lap'], 3, True)} s/vuelta",
                 14.5, FG)
        else:
            text(fig, x + 24, 915, "TIRE CLIFF  ·  NO DETECTADO", 17, MUTED, "bold")
            text(fig, x + 24, 953, "Sin evidencia suficiente de una caída brusca.", 14.5, FG)
        text(fig, x + 24, 990,
             f"{bundle['model_name']}: {es(r['winner_loss_s_per_lap'], 3, True)} s/vuelta   ·   +1 s acumulado: {es(lo + 1 / r['linear_loss_s_per_lap'], 1)} vueltas",
             14, MUTED)

    save(fig, path)
    clean = {c: {k: v for k, v in r.items() if not k.startswith("_")} for c, r in info.items()}
    return deg, clean, total_gain


# ------------------------------------------------------------------ dashboard 3
def roc_payload(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return {
        "fpr": np.round(fpr, 5).tolist(),
        "tpr": np.round(tpr, 5).tolist(),
        "auc": round(float(roc_auc_score(y, p)), 4),
    }


def get_roc_curves(df, metrics, oof):
    """Usa las curvas exactas guardadas por el entrenamiento; si faltan, genera curvas auxiliares."""
    clf = metrics["classification"]
    best = clf["best_model"]
    exact_path = MODELS / "roc_curves.json"
    if exact_path.exists():
        data = json.loads(exact_path.read_text())
        if data.get("run_id") == metrics.get("run_id") and set(data.get("curves", {})) == set(clf["models"]):
            return data["curves"], True

    cache = OUT / "roc_curves_auxiliary.json"
    signature = hashlib.sha256(DATA.read_bytes() + (MODELS / "oof_predictions.csv").read_bytes()).hexdigest()
    if cache.exists():
        data = json.loads(cache.read_text())
        if data.get("signature") == signature:
            return data["curves"], False

    from train_models import CLF_CAT, CLF_NUM, CLF_TARGET, build_pipe, classification_candidates

    d = df[df["pit_target_censored"] == 0].reset_index(drop=True)
    X, y = d[CLF_NUM + CLF_CAT], d[CLF_TARGET]
    pos_weight = float((y == 0).sum() / max((y == 1).sum(), 1))
    reduced = {
        "Random Forest": {"n_estimators": 100, "min_samples_leaf": 4, "max_features": "sqrt"},
        "Extra Trees": {"n_estimators": 100, "min_samples_leaf": 4, "max_features": "sqrt"},
        "HistGradientBoosting": {"max_iter": 100, "learning_rate": .06, "max_leaf_nodes": 15},
        "LightGBM": {"n_estimators": 150, "learning_rate": .05, "num_leaves": 15},
        "XGBoost": {"n_estimators": 150, "learning_rate": .05, "max_depth": 3},
    }
    curves = {}
    for name, (est, scale, _) in classification_candidates(pos_weight).items():
        if name == best:
            curves[name] = roc_payload(oof["y_true"].to_numpy(), oof["y_pred"].to_numpy())
            curves[name]["source"] = "nested_cv"
            continue
        print(f"[roc] curva auxiliar Leave-One-Race-Out: {name}", flush=True)
        est = clone(est)
        if name in reduced:
            est.set_params(**reduced[name])
        pred = np.zeros(len(d))
        for race in sorted(d["race_id"].unique()):
            te = (d["race_id"] == race).to_numpy()
            pipe = build_pipe(clone(est), CLF_NUM, CLF_CAT, scale)
            pipe.fit(X.loc[~te], y.loc[~te])
            pred[te] = pipe.predict_proba(X.loc[te])[:, 1]
        curves[name] = roc_payload(y.to_numpy(), pred)
        curves[name]["source"] = "auxiliary_cv"
    cache.write_text(json.dumps({
        "signature": signature,
        "description": "Ganador: predicciones exactas de la CV anidada. Resto: Leave-One-Race-Out auxiliar con hiperparámetros fijos, solo para dibujar las curvas ROC.",
        "curves": curves,
    }, ensure_ascii=False, separators=(",", ":")))
    return curves, False


def plot_pit(df, metrics, bundle, oof, path):
    clf = metrics["classification"]
    best = clf["best_model"]
    models = clf["models"]
    b = models[best]
    curves, exact = get_roc_curves(df, metrics, oof)
    prevalence = metrics["dataset"]["positive_rate_pit_next_3"]

    fig = base(
        "Ventana de pit stop: ¿cuándo entra el piloto a boxes?",
        f"Probabilidad de parar en las próximas 3 vueltas  ·  {num(metrics['dataset']['n_laps_classifier'])} vueltas evaluadas"
        f"  ·  {es(prevalence * 100, 1)} % de casos positivos  ·  validación por carrera",
        [
            ("MEJOR CLASIFICADOR", best, "Mayor ROC-AUC out-of-fold", ACCENT),
            ("ROC-AUC", es(b["roc_auc"]), f"PR-AUC: {es(b['pr_auc'])}  ·  tasa base: {es(prevalence)}", CYAN),
            ("F1  ·  UMBRAL 0,5", es(b["f1_at_0.5"]), f"Umbral del modelo final: {es(clf['final_threshold'], 2)}", BLUE),
            ("PRECISIÓN / RECALL", f"{es(b['precision_at_0.5'], 2)} / {es(b['recall_at_0.5'], 2)}",
             "Evaluación out-of-fold con umbral 0,5", NEON),
        ],
        "Los clasificadores usan pesos por clase: sus probabilidades priorizan detectar paradas y no están calibradas.  Importancia calculada sobre el modelo final.",
    )

    # ROC
    subtitle = "Predicciones out-of-fold de todos los clasificadores" if exact else "Ganador: CV anidada · resto: CV auxiliar*"
    panel(fig, 48, 290, 600, 732, "Curvas ROC", subtitle)
    ax = axes(fig, 124, 385, 496, 350, grid="both")
    order = sorted(models, key=lambda k: -models[k]["roc_auc"])
    handles = []
    palette = [BLUE, PURPLE, ORANGE, "#7EE787", "#FF6EB4", "#6ED6FF"]
    pi = 0
    for name in order:
        if name not in curves:
            continue
        c = curves[name]
        if name == best:
            col = ACCENT
        elif name.startswith("Dummy"):
            col = "#7D8698"
        else:
            col = palette[pi % len(palette)]
            pi += 1
        if name == best:
            glow_line(ax, c["fpr"], c["tpr"], col, lw=3, zorder=5)
        else:
            ax.plot(c["fpr"], c["tpr"], color=col, lw=1.7, alpha=.9,
                    ls=":" if name.startswith("Dummy") else "-", zorder=3)
        handles.append(Line2D([0], [0], color=col, lw=3 if name == best else 2,
                              ls=":" if name.startswith("Dummy") else "-",
                              label=f"{short(name)}   {es(c['auc'])}"))
    ax.plot([0, 1], [0, 1], color="#657086", lw=1.1, ls="--", zorder=1)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("Tasa de falsos positivos", fontsize=14, labelpad=8)
    ax.set_ylabel("Tasa de verdaderos positivos", fontsize=14, labelpad=8)
    legend(fig, handles, loc="upper left", bbox_to_anchor=(72 / W, 1 - 823 / H), ncol=2,
           fontsize=12.5, columnspacing=1.3, labelspacing=.65)
    if not exact:
        text(fig, 72, 998, "* CV auxiliar con parámetros fijos; tabla oficial en README.", 12, MUTED)

    # Probabilidad por edad
    panel(fig, 668, 290, 600, 732, "Probabilidad de pit por compuesto",
          "Línea: predicción out-of-fold  ·  puntos: frecuencia real")
    ax2 = axes(fig, 744, 390, 496, 465, grid="both")
    oo = oof.copy()
    edges = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 35, 40]
    oo["bin"] = pd.cut(oo["tyre_life"], edges, right=True)
    for c in COMPOUNDS:
        s = oo[oo.compound == c]
        g = s.groupby("bin", observed=True).agg(
            age=("tyre_life", "mean"), pred=("y_pred", "mean"), real=("y_true", "mean"), n=("y_true", "size"))
        g = g[g.n >= 20]
        col = COMPOUND_COLORS[c]
        glow_line(ax2, g.age.to_numpy(), g.pred.to_numpy() * 100, col, lw=2.8, zorder=4)
        ax2.scatter(g.age, g.real * 100, s=42, facecolor=PANEL, edgecolor=col, lw=1.8, zorder=5)
    ax2.axhline(50, color=MUTED, lw=1.2, ls="--", zorder=2)
    ax2.text(39.5, 52, "Umbral 50 %", color=MUTED, fontsize=12.5, ha="right", va="bottom")
    ax2.set_xlim(0, 40)
    ax2.set_ylim(0, 100)
    ax2.set_xticks([0, 5, 10, 15, 20, 25, 30, 35, 40])
    ax2.set_xlabel("Edad del neumático (vueltas)", fontsize=14, labelpad=10)
    ax2.set_ylabel("Probabilidad de parada (%)", fontsize=14, labelpad=8)
    legend(fig, [Line2D([0], [0], color=COMPOUND_COLORS[c], lw=3, label=c) for c in COMPOUNDS],
           loc="center", bbox_to_anchor=(968 / W, 1 - 958 / H), ncol=3)
    text(fig, 968, 994, "Grupos con al menos 20 vueltas", 12.5, MUTED, ha="center")

    # Importancia
    pipe = bundle["pipeline"]
    feats = bundle["features_num"] + bundle["features_cat"]
    dfc = df[df["pit_target_censored"] == 0]
    imp = grouped_importance(pipe, dfc[feats], dfc["pit_next_3"], feats, "roc_auc", n_repeats=3)
    panel(fig, 1288, 290, 584, 462, "Variables clave", "Caída de ROC-AUC al permutar cada variable")
    items = sorted(imp.items(), key=lambda kv: -kv[1])[:7]
    ax3 = axes(fig, 1490, 382, 300, 340, grid="x")
    vmax = max(max(v for _, v in items), 1e-6)
    ax3.set_xlim(0, vmax * 1.32)
    ax3.set_ylim(len(items) - .5, -.5)
    ax3.set_yticks(range(len(items)))
    ax3.set_yticklabels([FEATURE_ES.get(k, k) for k, _ in items], fontsize=13.5, color=FG)
    for i, (_, v) in enumerate(items):
        glow_barh(ax3, i, max(v, 0), PURPLE if i else ACCENT, height=.46)
        ax3.text(max(v, 0) + vmax * .035, i, es(v, 3), va="center", fontsize=12.5, color=FG)
    ax3.set_xticks([])

    # Matriz de confusión
    panel(fig, 1288, 772, 584, 250, "Matriz de confusión", "Ganador out-of-fold  ·  umbral 0,5")
    cm = b["confusion_matrix_at_0.5"]
    cells = [
        (0, 0, "Sin pit · correcto", cm["tn"], CYAN),
        (1, 0, "Falsa alarma", cm["fp"], ORANGE),
        (0, 1, "Pit no detectado", cm["fn"], NEON),
        (1, 1, "Pit · detectado", cm["tp"], CYAN),
    ]
    for cx, cy, label, value, col in cells:
        x = 1312 + cx * 274
        y = 858 + cy * 76
        box(fig, x, y, 262, 66, ec=EDGE, fc=CARD)
        text(fig, x + 16, y + 33, label, 13.5, FG)
        text(fig, x + 246, y + 33, num(value), 19, col, "bold", ha="right")

    save(fig, path)
    return imp


def main():
    warnings.filterwarnings("ignore")
    setup_fonts()
    plt.rcParams.update({"figure.facecolor": BG, "savefig.facecolor": BG})
    df = pd.read_csv(DATA)
    df["fresh_tyre"] = df["fresh_tyre"].astype(int)
    metrics = json.loads((MODELS / "metrics.json").read_text())
    reg_bundle = joblib.load(MODELS / "lap_time_model.joblib")
    clf_bundle = joblib.load(MODELS / "pit_window_model.joblib")
    oof = pd.read_csv(MODELS / "oof_predictions.csv")
    OUT.mkdir(exist_ok=True)

    imp_reg = plot_benchmark(df, metrics, reg_bundle, oof[oof.task == "regression"],
                             OUT / "model_benchmark_dashboard.png")
    deg, cliffs, total_gain = plot_degradation(df, reg_bundle, OUT / "tire_degradation_curves.png")
    imp_clf = plot_pit(df, metrics, clf_bundle, oof[oof.task == "classification"],
                       OUT / "pit_window_dashboard.png")

    extra = {
        "regression_permutation_importance": {k: round(v, 4) for k, v in imp_reg.items()},
        "classification_permutation_importance": {k: round(v, 4) for k, v in imp_clf.items()},
        "tire_degradation": cliffs,
        "race_progress_effect_s": round(-total_gain, 4),
    }
    (OUT / "model_insights.json").write_text(json.dumps(extra, indent=2, ensure_ascii=False))
    deg.to_csv(OUT / "tire_degradation_curves.csv", index=False, float_format="%.4f")
    print("Dashboards generados en", OUT)
    print(json.dumps(extra, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
