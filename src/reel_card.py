"""Tarjeta vertical 1080x1920 (9:16) con la pregunta, el dominio en pista y 3 claves."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle

from analyze_duel import (
    ACCENT,
    BG,
    BRAKE_ZONE,
    NEON,
    brake_zones,
    glow_line,
    header_bar,
    FG,
    GRID,
    MUTED,
    PANEL,
    _overlap,
    _text_bbox_data,
    fmt_n,
    fmt_s,
    rotate,
)

W, H = 1080, 1920


def _box(fig, x, y, w, h, fc=PANEL, ec=GRID, lw=1.5, r=0.012):
    fig.patches.append(
        FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.004,rounding_size={r}", transform=fig.transFigure, fc=fc, ec=ec, lw=lw)
    )


def _wrap(text: str, width: int) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + (1 if cur else 0) <= width:
            cur = (cur + " " + w).strip()
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def build_takeaways(d1, d2, A) -> list[tuple[str, str]]:
    """Tres conclusiones con cifras calculadas a partir de los datos."""
    c1, c2 = d1["code"], d2["code"]
    F, S = A["findings"], A["drivers"]
    diff = F["lap_time_difference_s"]
    faster = F["faster_lap"]
    slower = c2 if faster == c1 else c1
    g0, gf = F["gap_at_lap_start_s"], F["gap_at_finish_s"]

    # 1) adelantamiento / cambio de liderato

    fp = F.get("first_lead_change_to_" + c1) if faster == c1 else None
    if fp is None:
        fp = next((c for c in F["lead_changes_aligned_gap"] if c["new_leader"] == faster), None)
    t1_title = "El adelantamiento"
    passed = fp is not None and ((g0 > 0 and faster == c1) or (g0 < 0 and faster == c2))
    if passed:
        leader0 = c2 if g0 > 0 else c1
        t1 = (
            f"{leader0} empezó la vuelta {fmt_n(abs(g0), 3)} s por delante. "
            f"{faster} pasó a liderar a los {fmt_n(fp['distance_m'])} m, en la salida de la {fp['near']}."
        )
    else:
        t1_title = "La diferencia en pista"
        lead0 = c2 if g0 > 0 else c1
        leadf = c2 if gf > 0 else c1
        t1 = (
            f"Al inicio de la vuelta {lead0} iba delante por {fmt_n(abs(g0), 3)} s; "
            f"en meta {leadf} seguía delante por {fmt_n(abs(gf), 3)} s."
        )

    # 2) mayor tramo a favor del rival del ganador (defensa / recuperación)
    sw_other = F["biggest_gain_swing"].get(slower)
    t2_title = f"Donde más ganó {slower}"
    if sw_other:
        t2 = (
            f"{slower} recuperó {fmt_n(abs(sw_other['change_s']), 3)} s entre los {fmt_n(sw_other['from_m'])} m "
            f"y los {fmt_n(sw_other['to_m'])} m"
        )
        if F["gap_at_sector2_end_s"] is not None and abs(F["gap_at_sector2_end_s"]) < 0.05:
            t2 += f", hasta llegar igualados al final del sector 2 ({fmt_n(abs(F['gap_at_sector2_end_s']), 3)} s)."
        else:
            t2 += "."
    else:
        t2 = ""

    # 3) sector decisivo
    sd = F["sector_differences_s"]
    k = int(np.argmin(sd)) if faster == c1 else int(np.argmax(sd))
    share = abs(sd[k]) / abs(diff) * 100 if diff else 0
    t3_title = f"El sector {k + 1} decidió la vuelta"
    if share <= 100:
        t3 = (
            f"{faster} ganó {fmt_n(abs(sd[k]), 3)} s en el sector {k + 1}: el {fmt_n(share, 1)} % de los "
            f"{fmt_n(abs(diff), 3)} s de diferencia total."
        )
    else:
        t3 = (
            f"{faster} ganó {fmt_n(abs(sd[k]), 3)} s en el sector {k + 1}, más que los "
            f"{fmt_n(abs(diff), 3)} s de diferencia total de la vuelta."
        )
    leadf = c2 if gf > 0 else c1
    t3 += f" En meta {leadf} iba delante por {fmt_n(abs(gf), 3)} s."
    return [(t1_title, t1), (t2_title, t2), (t3_title, t3)]


def plot_reel(path, meta, d1, d2, df, A, session):
    c1, c2 = d1["code"], d2["code"]
    col1, col2 = d1["color"], d2["color"]
    F, S = A["findings"], A["drivers"]
    faster = F["faster_lap"]
    slower = c2 if faster == c1 else c1
    year = meta["json"]["year"]
    lap = meta["json"]["lap"]
    gp_title = meta["title"].split(" · ")[0]

    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    fig.patch.set_facecolor(BG)
    header_bar(fig)

    # ---------- cabecera ----------
    fig.text(0.07, 0.966, "F1 TELEMETRY LAB", fontsize=20, color=ACCENT, fontweight="bold", va="center")
    fig.text(0.93, 0.966, "Telemetría oficial F1 · FastF1", fontsize=17, color=MUTED, va="center", ha="right")
    fig.lines.append(Line2D([0.07, 0.93], [0.951, 0.951], transform=fig.transFigure, color=GRID, lw=1.5))

    n1 = d1["full_name"].split()[-1]
    n2 = d2["full_name"].split()[-1]
    fig.text(0.07, 0.915, "¿Dónde exactamente ganó", fontsize=50, color=FG, fontweight="bold", va="center")
    lap_word = "la última" if meta.get("is_last_lap") else f"la vuelta {lap}"
    fig.text(0.07, 0.878, f"{d1['full_name'].split()[0]} {n1} {lap_word}", fontsize=50, color=col1, fontweight="bold", va="center")
    fig.text(0.07, 0.841, f"vuelta frente a {n2}?", fontsize=50, color=FG, fontweight="bold", va="center")
    fig.text(0.07, 0.812, f"{gp_title} · {meta['subtitle'].split(' · ')[0]} · Vuelta {lap}", fontsize=24, color=MUTED, va="center")

    # ---------- tarjetas de tiempo ----------
    y_card, h_card = 0.716, 0.072
    for i, (d, c) in enumerate(((d1, c1), (d2, c2))):
        x = 0.07 + i * 0.445
        _box(fig, x - 0.004, y_card - 0.004, 0.423, h_card + 0.008, fc=BG, ec=d["color"], lw=1.0)
        _box(fig, x, y_card, 0.415, h_card, ec=d["color"], lw=2.4)
        fig.patches.append(Rectangle((x + 0.012, y_card + 0.012), 0.008, h_card - 0.024, transform=fig.transFigure, fc=d["color"], ec="none"))
        fig.text(x + 0.035, y_card + h_card - 0.022, f"{c} · {d['full_name']}", fontsize=19, color=d["color"], fontweight="bold", va="center")
        fig.text(x + 0.035, y_card + 0.024, S[c]["lap_time"], fontsize=34, color=FG, fontweight="bold", va="center")
        fig.text(x + 0.40, y_card + 0.024, f"{S[c]['compound_es']}\n{S[c]['tyre_life_laps']} vueltas", fontsize=17, color=MUTED, va="center", ha="right", linespacing=1.1)
    diff = F["lap_time_difference_s"]
    fig.text(0.5, 0.700, f"Diferencia: {fmt_n(abs(diff), 3)} s a favor de {faster}", fontsize=22, color=ACCENT, fontweight="bold", va="center", ha="center")

    # ---------- mapa de dominio ----------
    try:
        rot = float(session.get_circuit_info().rotation)
    except Exception:
        rot = 0.0
    xy = np.c_[df["x_d1"].to_numpy(), df["y_d1"].to_numpy()] / 10.0
    xy = rotate(xy, rot)
    ax = fig.add_axes([0.03, 0.412, 0.94, 0.278])
    ax.set_facecolor(BG)
    ax.set_aspect("equal")
    ax.axis("off")
    xmin, xmax = xy[:, 0].min(), xy[:, 0].max()
    ymin, ymax = xy[:, 1].min(), xy[:, 1].max()
    ax.set_xlim(xmin - (xmax - xmin) * 0.10, xmax + (xmax - xmin) * 0.10)
    ax.set_ylim(ymin - (ymax - ymin) * 0.22, ymax + (ymax - ymin) * 0.22)
    fig.canvas.draw()
    ax.plot(xy[:, 0], xy[:, 1], color="#3A4666", lw=36, alpha=0.18, solid_capstyle="round", zorder=0.6)
    ax.plot(xy[:, 0], xy[:, 1], color="#222A3C", lw=22, solid_capstyle="round", zorder=1)
    rg = df["rd"].to_numpy()
    for m in A["mini_sectors"]:
        sel = (rg >= m["rd_start"]) & (rg <= m["rd_end"])
        pts = xy[sel]
        if len(pts) < 2:
            continue
        segs = np.stack([pts[:-1], pts[1:]], axis=1)
        col = col1 if m["faster"] == c1 else (col2 if m["faster"] == c2 else "#888888")
        ax.add_collection(LineCollection(segs, colors=col, linewidths=24, capstyle="round", alpha=0.10, zorder=1.7))
        ax.add_collection(LineCollection(segs, colors=col, linewidths=15, capstyle="round", alpha=0.18, zorder=1.8))
        ax.add_collection(LineCollection(segs, colors=col, linewidths=8, capstyle="round", zorder=2))
        ax.add_collection(LineCollection(segs, colors="#FFFFFF", linewidths=1.4, capstyle="round", alpha=0.35, zorder=2.2))

    center = xy.mean(axis=0)
    occupied = []
    track_pts = xy[:: max(1, len(xy) // 600)]

    def hits_track(box, clearance):
        inside = (
            (track_pts[:, 0] > box[0] - clearance)
            & (track_pts[:, 0] < box[2] + clearance)
            & (track_pts[:, 1] > box[1] - clearance)
            & (track_pts[:, 1] < box[3] + clearance)
        )
        return bool(inside.any())

    def place(anchor, text, fontsize, distances, prefer=None, clearance=4):
        best = None
        dirs = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        for ds in distances:
            for ang in dirs:
                v = np.array([np.cos(ang), np.sin(ang)])
                q = anchor + v * ds
                box = _text_bbox_data(ax, q[0], q[1], text, fontsize)
                pen = sum(100 for ob in occupied if _overlap(box, ob, margin=4))
                if hits_track(box, clearance):
                    pen += 50
                xl, xr = ax.get_xlim()
                yb, yt = ax.get_ylim()
                if box[0] < xl or box[2] > xr or box[1] < yb or box[3] > yt:
                    pen += 200
                if prefer is not None:
                    pen += 0.5 * (1 - float(np.dot(v, prefer)))
                pen += 0.002 * ds
                if best is None or pen < best[0]:
                    best = (pen, q, box)
            if best[0] < 1:
                break
        occupied.append(best[2])
        return best[1]

    # salida / meta
    p0 = xy[0]
    t = xy[6] - xy[0]
    t = t / (np.linalg.norm(t) + 1e-9)
    n = np.array([-t[1], t[0]])
    ax.plot([p0[0] - n[0] * 24, p0[0] + n[0] * 24], [p0[1] - n[1] * 24, p0[1] + n[1] * 24], color="white", lw=4, zorder=5)
    # lado con más espacio libre: se prueban las dos normales a la trazada
    span = ax.get_xlim()[1] - ax.get_xlim()[0]
    cands = []
    for sgn in (1, -1):
        q_try = p0 + n * sgn * span * 0.11
        box = _text_bbox_data(ax, q_try[0], q_try[1], "Salida / meta", 15)
        hits = (
            (track_pts[:, 0] > box[0] - 12) & (track_pts[:, 0] < box[2] + 12)
            & (track_pts[:, 1] > box[1] - 12) & (track_pts[:, 1] < box[3] + 12)
        ).sum()
        cands.append((int(hits), q_try, box))
    cands.sort(key=lambda c: c[0])
    q = cands[0][1]
    occupied.append(cands[0][2])
    ax.annotate("Salida / meta", xy=p0, xytext=(q[0], q[1]), color="white", fontsize=15, ha="center", va="center",
                arrowprops=dict(arrowstyle="-", color="white", lw=1.0), zorder=6)


    fp = F.get("first_lead_change_to_" + c1) if faster == c1 else None
    if fp is None:
        fp = next((c for c in F["lead_changes_aligned_gap"] if c["new_leader"] == faster), None)
    if fp is not None:
        k = int(np.argmin(np.abs(df["distance"].to_numpy() - fp["distance_m"])))
        p = xy[k]
        ax.scatter([p[0]], [p[1]], s=380, facecolor="none", edgecolor=ACCENT, lw=3, zorder=6)
        v = p - center
        v = v / (np.linalg.norm(v) + 1e-9)
        txt = f"{faster} pasa a liderar · {fp['near']}"
        q = place(p, txt, 17, [130, 170, 210, 250], prefer=v)
        ax.annotate(txt, xy=p, xytext=(q[0], q[1]), fontsize=17, color=FG, fontweight="bold", ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.35", fc="#121826", ec=ACCENT, lw=1.4),
                    arrowprops=dict(arrowstyle="->", color=ACCENT, lw=1.5), zorder=7)

    # curvas clave: la del adelantamiento y las de los sectores
    key = set()
    if fp is not None and fp["near"].startswith("curva "):
        try:
            key.add(int(fp["near"].split()[1]))
        except ValueError:
            pass
    for c in A["corners"]:
        if c["number"] not in key and c["number"] not in (1, 6, 9):
            continue
        p = rotate(np.array([[c["x"], c["y"]]]) / 10.0, rot)[0]
        near = xy[np.argmin(np.hypot(xy[:, 0] - p[0], xy[:, 1] - p[1]))]
        v = near - center
        v = v / (np.linalg.norm(v) + 1e-9)
        q = place(near, "88", 15, [45, 60, 78, 98], prefer=v)
        ax.plot([near[0], q[0]], [near[1], q[1]], color="#555C6E", lw=1.0, zorder=3)
        ax.text(q[0], q[1], str(c["number"]), color=FG, fontsize=15, ha="center", va="center", zorder=4,
                bbox=dict(boxstyle="circle,pad=0.25", fc="#121826", ec="#555C6E", lw=1.0))

    # leyenda del mapa
    fig.text(0.07, 0.398, "Dominio por mini-sectores:", fontsize=17, color=MUTED, va="center")
    fig.lines.append(Line2D([0.40, 0.445], [0.398, 0.398], transform=fig.transFigure, color=col1, lw=7))
    fig.text(0.455, 0.398, f"{c1} gana tiempo", fontsize=17, color=FG, va="center")
    fig.lines.append(Line2D([0.665, 0.71], [0.398, 0.398], transform=fig.transFigure, color=col2, lw=7))
    fig.text(0.72, 0.398, f"{c2} gana tiempo", fontsize=17, color=FG, va="center")

    # ---------- velocidad ----------
    axs = fig.add_axes([0.10, 0.282, 0.83, 0.078])
    axs.set_facecolor(PANEL)
    dist = df["distance"].to_numpy()
    for z0, z1 in brake_zones(dist, np.maximum(df["brake_d1"].to_numpy(), df["brake_d2"].to_numpy())):
        axs.axvspan(z0, z1, color=BRAKE_ZONE, alpha=0.10, lw=0, zorder=0.5)
    glow_line(axs, dist, df["speed_d1"], col1, lw=2.2)
    glow_line(axs, dist, df["speed_d2"], col2, lw=2.2)
    axs.set_xlim(0, dist[-1])
    axs.set_ylim(0, max(df["speed_d1"].max(), df["speed_d2"].max()) * 1.15)
    axs.grid(True, color=GRID, lw=0.7)
    for sp in axs.spines.values():
        sp.set_color(GRID)
    axs.tick_params(labelsize=13, length=0)
    axs.set_ylabel("km/h", fontsize=14)
    axs.set_xlabel("Distancia (m)", fontsize=14, labelpad=2)
    if fp is not None:
        axs.axvline(fp["distance_m"], color=ACCENT, lw=1.3, ls="--")
    for sb in F["sector_boundaries_m"]:
        axs.axvline(sb, color=ACCENT, lw=0.9, alpha=0.45)
    fig.text(0.10, 0.371, "Velocidad en la vuelta", fontsize=17, color=MUTED, va="center")

    # ---------- tres claves ----------
    takes = build_takeaways(d1, d2, A)
    y_top = 0.262
    box_h = 0.071
    gap = 0.010
    for i, (title, text) in enumerate(takes):
        y = y_top - (i + 1) * box_h - i * gap
        _box(fig, 0.07, y, 0.86, box_h, ec="#2B4C8C", lw=1.4)
        fig.patches.append(plt.Circle((0.115, y + box_h / 2), 0.022, transform=fig.transFigure, fc=ACCENT, ec="none"))
        fig.text(0.115, y + box_h / 2, str(i + 1), fontsize=22, color=BG, fontweight="bold", ha="center", va="center")
        fig.text(0.155, y + box_h - 0.020, title, fontsize=21, color=ACCENT, fontweight="bold", va="center")
        lines = _wrap(text, 62)
        for j, ln in enumerate(lines[:3]):
            fig.text(0.155, y + box_h - 0.040 - j * 0.0155, ln, fontsize=17.5, color=FG, va="center")

    fig.text(0.5, 0.018, "@boxboxcuriosos  ·  Datos: Fórmula 1 vía FastF1", fontsize=17, color=MUTED, ha="center", va="center")
    fig.savefig(path, dpi=100)
    plt.close(fig)
