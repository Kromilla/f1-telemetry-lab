#!/usr/bin/env python3
"""
F1 Telemetry Lab — análisis de un duelo vuelta a vuelta con telemetría oficial (FastF1).

Ejemplo:
    python src/analyze_duel.py --year 2021 --gp "Abu Dhabi" --session R --lap 58 --driver1 VER --driver2 HAM

Convención de signos
--------------------
delta = t_driver1 - t_driver2  (tiempo de vuelta transcurrido al mismo punto del trazado).
    delta < 0  ->  driver1 ha sido más rápido hasta ese punto.
gap   = reloj_driver1 - reloj_driver2 en el mismo punto (diferencia real en pista).
    gap > 0   ->  driver1 va detrás de driver2;  gap < 0 -> driver1 va delante.

Alineación
----------
Los dos pilotos se alinean por RelativeDistance (fracción de vuelta recorrida, 0-1),
que FastF1 calcula a partir de la distancia integrada. Así el delta final coincide
exactamente con la diferencia oficial de tiempos de vuelta. El eje en metros usa la
distancia de driver1.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import unicodedata
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle

import fastf1

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "fastf1_cache"
OUTPUT_DIR = ROOT / "outputs"

# ---------------------------------------------------------------- estilo ----
BG = "#090C12"
PANEL = "#0F141E"
CARD = "#121826"
NEON = "#FF2D55"
BRAKE_ZONE = "#FF3B5C"
GRID = "#262B38"
FG = "#F2F4F8"
MUTED = "#9AA3B5"
ACCENT = "#FFD166"
FIXED_COLORS = {"VER": "#3671C6", "HAM": "#27F4D2"}

COMPOUND_ES = {
    "SOFT": "Blando",
    "MEDIUM": "Medio",
    "HARD": "Duro",
    "INTERMEDIATE": "Intermedio",
    "WET": "Lluvia",
}
SESSION_ES = {
    "R": "Carrera",
    "Q": "Clasificación",
    "S": "Sprint",
    "SQ": "Clasificación sprint",
    "FP1": "Libres 1",
    "FP2": "Libres 2",
    "FP3": "Libres 3",
}
GP_ES = {
    "Abu Dhabi": "Abu Dabi",
    "Bahrain": "Baréin",
    "Saudi Arabia": "Arabia Saudí",
    "Azerbaijan": "Azerbaiyán",
    "Spain": "España",
    "Monaco": "Mónaco",
    "Canada": "Canadá",
    "Great Britain": "Gran Bretaña",
    "Hungary": "Hungría",
    "Belgium": "Bélgica",
    "Netherlands": "Países Bajos",
    "Italy": "Italia",
    "Singapore": "Singapur",
    "Japan": "Japón",
    "United States": "Estados Unidos",
    "Mexico City": "México",
    "Mexico": "México",
    "Brazil": "Brasil",
    "São Paulo": "São Paulo",
    "Qatar": "Catar",
    "Las Vegas": "Las Vegas",
    "Emilia Romagna": "Emilia-Romaña",
    "Austria": "Austria",
    "France": "Francia",
    "Germany": "Alemania",
    "Turkey": "Turquía",
    "Russia": "Rusia",
    "Australia": "Australia",
    "China": "China",
    "Miami": "Miami",
}


def setup_fonts() -> str:
    base = Path("/usr/share/fonts/truetype/sand-box/google/Titillium Web")
    for f in base.glob("TitilliumWeb-*.ttf"):
        try:
            font_manager.fontManager.addfont(str(f))
        except Exception:
            pass
    names = {f.name for f in font_manager.fontManager.ttflist}
    family = "Titillium Web" if "Titillium Web" in names else "DejaVu Sans"
    plt.rcParams.update(
        {
            "font.family": family,
            "text.color": FG,
            "axes.labelcolor": FG,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.edgecolor": GRID,
            "figure.facecolor": BG,
            "savefig.facecolor": BG,
            "axes.unicode_minus": False,
        }
    )
    return family


def glow_line(ax, x, y, color, lw=2.2, glow=3.2, alpha=0.07, zorder=3, **kw):
    """Línea con halo: varias copias anchas y translúcidas debajo de la línea principal."""
    for mult, a in ((glow * 2.2, alpha * 0.45), (glow * 1.4, alpha * 0.8), (glow, alpha * 1.3)):
        ax.plot(x, y, color=color, lw=lw * mult, alpha=min(a, 0.5), solid_capstyle="round", zorder=zorder - 0.1)
    return ax.plot(x, y, color=color, lw=lw, zorder=zorder, **kw)[0]


def glow_step(ax, x, y, color, lw=1.8, zorder=3):
    for mult, a in ((5.0, 0.05), (3.0, 0.10), (1.8, 0.16)):
        ax.step(x, y, where="post", color=color, lw=lw * mult, alpha=a, zorder=zorder - 0.1)
    ax.step(x, y, where="post", color=color, lw=lw, zorder=zorder)


def gradient_fill(ax, x, y0, y1, color, where=None, alpha_top=0.45, n=80, zorder=2):
    """Relleno degradado entre y0 e y1 simulando un degradado vertical."""
    x = np.asarray(x, dtype=float)
    y0 = np.broadcast_to(np.asarray(y0, dtype=float), x.shape)
    y1 = np.broadcast_to(np.asarray(y1, dtype=float), x.shape)
    if where is None:
        where = np.ones_like(x, dtype=bool)
    where = np.asarray(where, dtype=bool)
    for i in range(n):
        f0, f1 = i / n, (i + 1) / n
        a = alpha_top * (1 - f0) ** 1.4
        ax.fill_between(x, y0 + (y1 - y0) * f0, y0 + (y1 - y0) * f1, where=where, color=color,
                        alpha=a, lw=0, interpolate=True, zorder=zorder)


def brake_zones(dist, brake, min_len_m=25.0):
    """Intervalos (inicio, fin) en metros donde el freno está activo."""
    b = np.asarray(brake) > 0.5
    zones, start = [], None
    for i, v in enumerate(b):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if dist[i - 1] - dist[start] >= min_len_m:
                zones.append((float(dist[start]), float(dist[i - 1])))
            start = None
    if start is not None:
        zones.append((float(dist[start]), float(dist[-1])))
    return zones


def header_bar(fig, color=NEON):
    """Franja superior estilo retransmisión."""
    fig.patches.append(Rectangle((0, 0.988), 1, 0.012, transform=fig.transFigure, fc=color, ec="none", zorder=10))
    fig.patches.append(Rectangle((0.0, 0.988), 0.18, 0.012, transform=fig.transFigure, fc="#FFFFFF", ec="none", zorder=11))


# ------------------------------------------------------------- utilidades ---
def slugify(text: str) -> str:
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_").lower()


def secs(td) -> float | None:
    if td is None or pd.isna(td):
        return None
    return float(pd.Timedelta(td).total_seconds())


def fmt_lap(t: float | None) -> str:
    if t is None:
        return "—"
    m = int(t // 60)
    s = t - 60 * m
    return f"{m}:{s:06.3f}" if m else f"{s:.3f}"


def fmt_s(x: float | None, digits: int = 3, sign: bool = True) -> str:
    if x is None:
        return "—"
    txt = f"{abs(x):.{digits}f}".replace(".", ",")
    if sign:
        return ("−" if x < 0 else "+") + txt
    return ("−" if x < 0 else "") + txt


def fmt_n(x: float | None, digits: int = 0) -> str:
    if x is None:
        return "—"
    return f"{x:,.{digits}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def r3(x):
    return None if x is None else round(float(x), 3)


def compound_es(c) -> str:
    if c is None or (isinstance(c, float) and math.isnan(c)):
        return "—"
    return COMPOUND_ES.get(str(c).upper(), str(c))


def driver_color(session, code: str) -> str:
    if code in FIXED_COLORS:
        return FIXED_COLORS[code]
    try:
        from fastf1 import plotting

        c = plotting.get_driver_color(code, session=session)
        if c:
            return c
    except Exception:
        pass
    return "#BBBBBB"


def _seconds(series: pd.Series) -> np.ndarray:
    if pd.api.types.is_timedelta64_dtype(series):
        return series.dt.total_seconds().to_numpy(dtype=float)
    return series.astype(float).to_numpy()


def interp_on_rd(rd_src, values, grid) -> np.ndarray:
    rd_src = np.asarray(rd_src, dtype=float)
    values = np.asarray(values, dtype=float)
    ok = np.isfinite(rd_src) & np.isfinite(values)
    rd_src, values = rd_src[ok], values[ok]
    order = np.argsort(rd_src, kind="stable")
    rd_src, values = rd_src[order], values[order]
    keep = np.concatenate([[True], np.diff(rd_src) > 0])
    return np.interp(grid, rd_src[keep], values[keep])


def rotate(xy: np.ndarray, deg: float) -> np.ndarray:
    a = np.deg2rad(deg)
    m = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    return xy @ m


# ------------------------------------------------------------ carga datos ---
def enable_cache() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        fastf1.Cache.enable_cache(str(CACHE_DIR))
    fastf1.set_log_level("ERROR")


def load_driver_lap(session, code: str, lap_number: int) -> dict:
    laps = session.laps.pick_drivers(code)
    if laps.empty:
        raise SystemExit(f"No hay vueltas para el piloto {code}.")
    sel = laps[laps["LapNumber"] == lap_number]
    if sel.empty:
        raise SystemExit(f"{code} no tiene la vuelta {lap_number} en esta sesión.")
    lap = sel.iloc[0]
    tel = lap.get_telemetry()
    car = lap.get_car_data().add_distance()
    if tel.empty or car.empty:
        raise SystemExit(f"Sin telemetría para {code} en la vuelta {lap_number}.")
    res = session.results
    row = res[res["Abbreviation"] == code]
    full_name = str(row.iloc[0]["FullName"]) if not row.empty else code
    team = str(lap["Team"])
    return {
        "code": code,
        "lap": lap,
        "tel": tel,
        "car": car,
        "full_name": full_name,
        "team": team,
        "color": driver_color(session, code),
    }


def build_aligned(d1: dict, d2: dict, n: int = 4001) -> pd.DataFrame:
    grid = np.linspace(0.0, 1.0, n)
    df = pd.DataFrame({"rd": grid})
    for tag, d in (("d1", d1), ("d2", d2)):
        tel, car = d["tel"], d["car"]
        rd_tel = tel["RelativeDistance"].to_numpy(dtype=float)
        df[f"laptime_{tag}"] = interp_on_rd(rd_tel, _seconds(tel["Time"]), grid)
        df[f"session_{tag}"] = interp_on_rd(rd_tel, _seconds(tel["SessionTime"]), grid)
        df[f"dist_{tag}"] = interp_on_rd(rd_tel, tel["Distance"].to_numpy(dtype=float), grid)
        for col in ("X", "Y"):
            df[f"{col.lower()}_{tag}"] = interp_on_rd(rd_tel, tel[col].to_numpy(dtype=float), grid)
        # canales del coche: se llevan a RelativeDistance vía el tiempo de sesión
        car_st = _seconds(car["SessionTime"])
        tel_st = _seconds(tel["SessionTime"])
        rd_car = np.interp(car_st, tel_st, rd_tel)
        for col in ("Speed", "Throttle", "Brake", "nGear", "DRS", "RPM"):
            df[f"{col.lower()}_{tag}"] = interp_on_rd(rd_car, car[col].astype(float).to_numpy(), grid)
    df["distance"] = df["dist_d1"]
    df["delta"] = df["laptime_d1"] - df["laptime_d2"]
    df["gap"] = df["session_d1"] - df["session_d2"]
    # forzamos delta(0) = 0 (inicio de vuelta de cada piloto)
    df["delta"] = df["delta"] - df["delta"].iloc[0]
    return df


# --------------------------------------------------------------- análisis ---
def lap_summary(d: dict) -> dict:
    lap = d["lap"]
    life = lap["TyreLife"]
    return {
        "code": d["code"],
        "name": d["full_name"],
        "team": d["team"],
        "lap_number": int(lap["LapNumber"]),
        "lap_time_s": r3(secs(lap["LapTime"])),
        "lap_time": fmt_lap(secs(lap["LapTime"])),
        "sector_times_s": [r3(secs(lap[f"Sector{i}Time"])) for i in (1, 2, 3)],
        "compound": None if pd.isna(lap["Compound"]) else str(lap["Compound"]),
        "compound_es": compound_es(lap["Compound"]),
        "tyre_life_laps": None if pd.isna(life) else int(life),
        "fresh_tyre": None if pd.isna(lap["FreshTyre"]) else bool(lap["FreshTyre"]),
        "stint": None if pd.isna(lap["Stint"]) else int(lap["Stint"]),
        "speed_traps_kmh": {
            "speed_i1": None if pd.isna(lap["SpeedI1"]) else float(lap["SpeedI1"]),
            "speed_i2": None if pd.isna(lap["SpeedI2"]) else float(lap["SpeedI2"]),
            "speed_fl": None if pd.isna(lap["SpeedFL"]) else float(lap["SpeedFL"]),
            "speed_st": None if pd.isna(lap["SpeedST"]) else float(lap["SpeedST"]),
        },
        "position_after_lap": None if pd.isna(lap["Position"]) else int(lap["Position"]),
        "lap_start_session_s": r3(secs(lap["LapStartTime"])),
        "lap_end_session_s": r3(secs(lap["Time"])),
    }


def corner_table(session, d1: dict, df: pd.DataFrame) -> list[dict]:
    try:
        ci = session.get_circuit_info()
    except Exception:
        return []
    tel = d1["tel"]
    corners = []
    for _, c in ci.corners.iterrows():
        i = np.hypot(tel["X"] - c["X"], tel["Y"] - c["Y"]).idxmin()
        corners.append(
            {
                "number": int(c["Number"]),
                "letter": str(c["Letter"]).strip(),
                "rd": float(tel.loc[i, "RelativeDistance"]),
                "x": float(c["X"]),
                "y": float(c["Y"]),
                "angle": float(c["Angle"]),
            }
        )
    corners.sort(key=lambda c: c["rd"])
    rg = df["rd"].to_numpy()
    dist = df["distance"].to_numpy()
    out = []
    for k, c in enumerate(corners):
        lo = (corners[k - 1]["rd"] + c["rd"]) / 2 if k > 0 else max(0.0, c["rd"] - 0.03)
        hi = (c["rd"] + corners[k + 1]["rd"]) / 2 if k < len(corners) - 1 else min(1.0, c["rd"] + 0.03)
        win = (rg >= lo) & (rg <= hi)
        item = dict(c)
        item["distance_m"] = float(np.interp(c["rd"], rg, dist))
        for tag in ("d1", "d2"):
            sp = df[f"speed_{tag}"].to_numpy()
            j = int(np.argmin(np.where(win, sp, np.inf)))
            item[f"min_speed_{tag}"] = float(sp[j])
            item[f"min_speed_dist_{tag}"] = float(dist[j])
        item["delta_at_corner"] = float(np.interp(c["rd"], rg, df["delta"]))
        item["gap_at_corner"] = float(np.interp(c["rd"], rg, df["gap"]))
        out.append(item)
    return out


def nearest_corner(corners: list[dict], dist_m: float, max_ahead: float = 450.0) -> dict | None:
    """Curva asociada a un punto: la siguiente curva si está cerca, si no la más cercana."""
    if not corners:
        return None
    ahead = [c for c in corners if c["distance_m"] >= dist_m - 30]
    if ahead and ahead[0]["distance_m"] - dist_m <= max_ahead:
        return ahead[0]
    return min(corners, key=lambda c: abs(c["distance_m"] - dist_m))


def corner_label(c: dict | None) -> str:
    if c is None:
        return ""
    return f"curva {c['number']}{c['letter']}"


def delta_swings(df: pd.DataFrame, corners: list[dict], prominence: float = 0.04) -> list[dict]:
    from scipy.signal import find_peaks

    delta = df["delta"].to_numpy()
    dist = df["distance"].to_numpy()
    pk, _ = find_peaks(delta, prominence=prominence)
    tr, _ = find_peaks(-delta, prominence=prominence)
    idx = sorted([0] + pk.tolist() + tr.tolist() + [len(delta) - 1])
    swings = []
    for a, b in zip(idx[:-1], idx[1:]):
        change = float(delta[b] - delta[a])
        if abs(change) < 1e-4:
            continue
        seg_corners = [c["number"] for c in corners if dist[a] - 40 <= c["distance_m"] <= dist[b] + 40]
        swings.append(
            {
                "from_m": round(float(dist[a]), 1),
                "to_m": round(float(dist[b]), 1),
                "delta_from_s": r3(delta[a]),
                "delta_to_s": r3(delta[b]),
                "change_s": r3(change),
                "gained_by": "d1" if change < 0 else "d2",
                "corners": seg_corners,
            }
        )
    return swings


def gap_crossings(df: pd.DataFrame, corners: list[dict]) -> list[dict]:
    gap = df["gap"].to_numpy()
    dist = df["distance"].to_numpy()
    sgn = np.sign(gap)
    out = []
    for i in np.where(np.diff(sgn) != 0)[0]:
        # interpolación lineal del cruce por cero
        g0, g1 = gap[i], gap[i + 1]
        frac = 0.0 if g1 == g0 else g0 / (g0 - g1)
        x = float(dist[i] + frac * (dist[i + 1] - dist[i]))
        # ¿quién pasa a estar delante después del cruce?
        after = gap[min(i + 3, len(gap) - 1)]
        leader = "d1" if after < 0 else "d2"
        c = nearest_corner(corners, x, max_ahead=120)
        # si el cruce es justo después de una curva (salida), asociarlo a esa curva
        prev = [cc for cc in corners if cc["distance_m"] <= x + 10]
        if prev and x - prev[-1]["distance_m"] <= 120:
            c = prev[-1]
        out.append({"distance_m": round(x, 1), "new_leader": leader, "near": corner_label(c)})
    return out


def mini_sectors(df: pd.DataFrame, n: int = 30) -> list[dict]:
    edges = np.linspace(0.0, 1.0, n + 1)
    rg = df["rd"].to_numpy()
    delta = df["delta"].to_numpy()
    dist = df["distance"].to_numpy()
    dv = np.interp(edges, rg, delta)
    dd = np.interp(edges, rg, dist)
    out = []
    for k in range(n):
        change = float(dv[k + 1] - dv[k])
        out.append(
            {
                "index": k + 1,
                "rd_start": round(float(edges[k]), 4),
                "rd_end": round(float(edges[k + 1]), 4),
                "from_m": round(float(dd[k]), 1),
                "to_m": round(float(dd[k + 1]), 1),
                "delta_change_s": r3(change),
                "faster": "d1" if change < -0.002 else ("d2" if change > 0.002 else "igual"),
            }
        )
    return out


def brake_points(df: pd.DataFrame, tag: str) -> list[float]:
    b = (df[f"brake_{tag}"].to_numpy() > 0.5).astype(int)
    dist = df["distance"].to_numpy()
    on = np.where((b[1:] == 1) & (b[:-1] == 0))[0] + 1
    return [round(float(dist[i]), 1) for i in on]


def drs_usage(df: pd.DataFrame, tag: str) -> dict:
    v = np.rint(df[f"drs_{tag}"].to_numpy()).astype(int)
    on = np.isin(v, [10, 12, 14])
    vals, counts = np.unique(v, return_counts=True)
    return {
        "open_share": round(float(on.mean()), 4),
        "values": {str(int(a)): int(b) for a, b in zip(vals, counts)},
    }


def along_track_advantage(d1: dict, d2: dict, step_s: float = 0.1) -> dict:
    """Para cada instante común, proyecta ambos coches sobre la trazada de d1 y
    mide quién va más adelante sobre el trazado (en metros)."""
    from scipy.spatial import cKDTree

    ref = d1["tel"]
    u = np.arange(0.0, float(ref["Distance"].iloc[-1]), 1.0)
    rx = np.interp(u, ref["Distance"], ref["X"] / 10.0)
    ry = np.interp(u, ref["Distance"], ref["Y"] / 10.0)
    tree = cKDTree(np.c_[rx, ry])
    t1, t2 = d1["tel"], d2["tel"]
    st1, st2 = _seconds(t1["SessionTime"]), _seconds(t2["SessionTime"])
    ts = np.arange(max(st1[0], st2[0]), min(st1[-1], st2[-1]), step_s)
    prog = {}
    for tag, t, st in (("d1", t1, st1), ("d2", t2, st2)):
        x = np.interp(ts, st, t["X"].to_numpy() / 10.0)
        y = np.interp(ts, st, t["Y"].to_numpy() / 10.0)
        _, idx = tree.query(np.c_[x, y])
        prog[tag] = u[idx]
    adv = prog["d1"] - prog["d2"]  # > 0 => d1 va delante
    return {"t": ts - ts[0], "p1": prog["d1"], "adv": adv}


def analyze(session, d1: dict, d2: dict, df: pd.DataFrame) -> dict:
    s1, s2 = lap_summary(d1), lap_summary(d2)
    corners = corner_table(session, d1, df)
    c1, c2 = d1["code"], d2["code"]

    lap_diff = s1["lap_time_s"] - s2["lap_time_s"]  # negativo => d1 más rápido
    sector_diff = [r3(a - b) for a, b in zip(s1["sector_times_s"], s2["sector_times_s"])]

    # límites de sector (en metros de d1) a partir de los tiempos oficiales de sector
    sector_bounds = []
    tel = d1["tel"]
    for sec in ("Sector1SessionTime", "Sector2SessionTime"):
        ts = secs(d1["lap"][sec])
        if ts is not None:
            sector_bounds.append(round(float(np.interp(ts, _seconds(tel["SessionTime"]), tel["Distance"])), 1))

    start_gap = s1["lap_start_session_s"] - s2["lap_start_session_s"]  # >0 => d1 empezó detrás
    finish_gap = s1["lap_end_session_s"] - s2["lap_end_session_s"]  # <0 => d1 terminó delante
    sector_cross = []
    for sec in ("Sector1SessionTime", "Sector2SessionTime"):
        a, b = secs(d1["lap"][sec]), secs(d2["lap"][sec])
        sector_cross.append(None if a is None or b is None else r3(a - b))

    dist = df["distance"].to_numpy()
    speed = {}
    for tag in ("d1", "d2"):
        sp = df[f"speed_{tag}"].to_numpy()
        j = int(np.argmax(sp))
        speed[tag] = {"max_kmh": float(sp[j]), "max_at_m": round(float(dist[j]), 1), "min_kmh": float(sp.min())}

    swings = delta_swings(df, corners)
    crossings = gap_crossings(df, corners)
    minis = mini_sectors(df)

    # ventaja física sobre el trazado (proyección XY)
    at = along_track_advantage(d1, d2)
    adv = at["adv"]
    sgn = np.sign(adv)
    phys_cross = []
    for i in np.where(np.diff(sgn) != 0)[0]:
        phys_cross.append(
            {
                "t_since_lap_start_d2_s": round(float(at["t"][i]), 2),
                "track_m": round(float(at["p1"][i]), 1),
                "adv_before_m": round(float(adv[i]), 1),
                "adv_after_m": round(float(adv[i + 1]), 1),
            }
        )

    def who(code_key):
        return c1 if code_key == "d1" else c2

    for sw in swings:
        sw["gained_by"] = who(sw["gained_by"])
    for cr in crossings:
        cr["new_leader"] = who(cr["new_leader"])
    for m in minis:
        if m["faster"] in ("d1", "d2"):
            m["faster"] = who(m["faster"])

    # mayor ganancia de cada piloto en un mini-sector
    best_d1 = min(minis, key=lambda m: m["delta_change_s"])
    best_d2 = max(minis, key=lambda m: m["delta_change_s"])

    # tramo de mayor ganancia acumulada de d1 (desde el mínimo local previo hasta el final)
    biggest_d1 = min([s for s in swings if s["gained_by"] == c1], key=lambda s: s["change_s"], default=None)
    biggest_d2 = max([s for s in swings if s["gained_by"] == c2], key=lambda s: s["change_s"], default=None)

    # primer cambio de líder según el gap alineado
    first_pass = next((c for c in crossings if c["new_leader"] == c1), None)

    findings = {
        "lap_time_difference_s": r3(lap_diff),
        "faster_lap": c1 if lap_diff < 0 else c2,
        "sector_differences_s": sector_diff,
        "sector_boundaries_m": sector_bounds,
        "gap_at_lap_start_s": r3(start_gap),
        "gap_at_sector1_end_s": sector_cross[0],
        "gap_at_sector2_end_s": sector_cross[1],
        "gap_at_finish_s": r3(finish_gap),
        "gap_sign_note": "positivo = driver1 detrás de driver2; negativo = driver1 delante",
        "tyre_life_difference_laps": None
        if s1["tyre_life_laps"] is None or s2["tyre_life_laps"] is None
        else s1["tyre_life_laps"] - s2["tyre_life_laps"],
        "max_speed": {c1: speed["d1"], c2: speed["d2"]},
        "corner_min_speeds": [
            {
                "corner": c["number"],
                "distance_m": round(c["distance_m"], 1),
                c1: c["min_speed_d1"],
                c2: c["min_speed_d2"],
                "delta_at_corner_s": r3(c["delta_at_corner"]),
                "gap_at_corner_s": r3(c["gap_at_corner"]),
            }
            for c in corners
        ],
        "delta_swings": swings,
        "biggest_gain_swing": {c1: biggest_d1, c2: biggest_d2},
        "best_mini_sector": {c1: best_d1, c2: best_d2},
        "lead_changes_aligned_gap": crossings,
        "first_lead_change_to_" + c1: first_pass,
        "along_track_advantage_crossings": phys_cross,
        "brake_points_m": {c1: brake_points(df, "d1"), c2: brake_points(df, "d2")},
        "drs": {c1: drs_usage(df, "d1"), c2: drs_usage(df, "d2")},
        "mini_sector_dominance_count": {
            c1: sum(1 for m in minis if m["faster"] == c1),
            c2: sum(1 for m in minis if m["faster"] == c2),
            "igual": sum(1 for m in minis if m["faster"] == "igual"),
        },
    }
    return {
        "drivers": {c1: s1, c2: s2},
        "corners": corners,
        "mini_sectors": minis,
        "findings": findings,
        "along_track": at,
    }


# ------------------------------------------------------------- gráficos -----
def _style_axis(ax):
    ax.set_facecolor(PANEL)
    ax.grid(True, color=GRID, linewidth=0.8, alpha=0.9)
    for sp in ax.spines.values():
        sp.set_color(GRID)
    ax.tick_params(labelsize=13, length=0)


def _corner_lines(axes, corners, label_ax=None, ymax_frac=0.97):
    for c in corners:
        for ax in axes:
            ax.axvline(c["distance_m"], color="#3A4152", linewidth=0.7, linestyle=(0, (2, 3)), zorder=0)
    if label_ax is not None:
        for c in corners:
            label_ax.text(
                c["distance_m"],
                ymax_frac,
                f"{c['number']}",
                transform=label_ax.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=11,
                color=MUTED,
                bbox=dict(boxstyle="round,pad=0.15", fc=PANEL, ec="none", alpha=0.85),
            )


def plot_telemetry(path, session_meta, d1, d2, df, A, corners):
    c1, c2 = d1["code"], d2["code"]
    col1, col2 = d1["color"], d2["color"]
    F = A["findings"]
    S = A["drivers"]
    dist = df["distance"].to_numpy()

    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
    gs = fig.add_gridspec(
        5, 1, height_ratios=[3.0, 2.6, 1.5, 1.0, 1.2], left=0.06, right=0.975, top=0.845, bottom=0.075, hspace=0.16
    )
    axes = [fig.add_subplot(gs[i]) for i in range(5)]
    for ax in axes:
        _style_axis(ax)
        ax.set_xlim(0, float(dist[-1]))
    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)

    header_bar(fig)
    # cabecera
    fig.text(0.06, 0.945, session_meta["title"], fontsize=30, fontweight="bold", ha="left", va="center")
    fig.text(0.06, 0.905, session_meta["subtitle"], fontsize=17, color=MUTED, ha="left", va="center")
    # leyenda pilotos
    lx = 0.975
    for code, name, col in ((c2, d2["full_name"], col2), (c1, d1["full_name"], col1)):
        txt = f"{code} · {name}"
        fig.text(lx, 0.935, txt, fontsize=17, ha="right", va="center", color=FG, fontweight="bold")
        fig.patches.append(
            Rectangle((lx - 0.012 - 0.0072 * len(txt) - 0.012, 0.928), 0.012, 0.014, transform=fig.transFigure, fc=col, ec="none")
        )
        lx -= 0.012 + 0.0072 * len(txt) + 0.04

    # 1) velocidad
    ax = axes[0]
    # zonas de frenado (unión de las frenadas de ambos pilotos) sombreadas al fondo
    zones = brake_zones(dist, np.maximum(df["brake_d1"].to_numpy(), df["brake_d2"].to_numpy()))
    for z0, z1 in zones:
        for a_ in axes[:2]:
            a_.axvspan(z0, z1, color=BRAKE_ZONE, alpha=0.07, lw=0, zorder=0.5)
    glow_line(ax, dist, df["speed_d1"], col1, lw=2.4, label=c1)
    glow_line(ax, dist, df["speed_d2"], col2, lw=2.4, label=c2)
    if zones:
        ax.text(0.994, 0.06, "Franjas rojas: zonas de frenado", transform=ax.transAxes, fontsize=12.5,
                color="#FF7A90", ha="right", va="bottom")
    ax.set_ylabel("Velocidad\n(km/h)", fontsize=15)
    ax.set_ylim(0, max(df["speed_d1"].max(), df["speed_d2"].max()) * 1.22)
    _corner_lines(axes, corners, label_ax=ax)

    # 2) delta
    ax = axes[1]
    delta = df["delta"].to_numpy()
    ax.axhline(0, color=MUTED, lw=1.0)
    gradient_fill(ax, dist, delta, 0, col1, where=delta <= 0, alpha_top=0.55)
    gradient_fill(ax, dist, 0, delta, col2, where=delta > 0, alpha_top=0.55)
    glow_line(ax, dist, delta, FG, lw=2.4, glow=2.6, alpha=0.06)
    ax.set_ylabel(f"Delta {c1} − {c2}\n(s)", fontsize=15)
    lo, hi = float(delta.min()), float(delta.max())
    rng = max(hi - lo, 0.2)
    ax.set_ylim(lo - rng * 0.22, hi + rng * 0.30)
    ax.text(0.006, 0.06, f"{c1} más rápido en la vuelta hasta ese punto", transform=ax.transAxes, fontsize=12.5, color=col1, va="bottom")
    ax.text(0.006, 0.94, f"{c2} más rápido en la vuelta hasta ese punto", transform=ax.transAxes, fontsize=12.5, color=col2, va="top")

    # 3) acelerador
    ax = axes[2]
    glow_line(ax, dist, df["throttle_d1"], col1, lw=1.9)
    glow_line(ax, dist, df["throttle_d2"], col2, lw=1.9)
    ax.set_ylabel("Acelerador\n(%)", fontsize=15)
    ax.set_ylim(-5, 118)
    ax.set_yticks([0, 50, 100])

    # 4) freno
    ax = axes[3]
    b1 = (df["brake_d1"].to_numpy() > 0.5).astype(float)
    b2 = (df["brake_d2"].to_numpy() > 0.5).astype(float)
    ax.fill_between(dist, 1.05, 1.95, where=b1 > 0, color=col1, step="mid", alpha=0.22)
    ax.fill_between(dist, 0.05, 0.95, where=b2 > 0, color=col2, step="mid", alpha=0.22)
    ax.fill_between(dist, 1.15, 1.85, where=b1 > 0, color=col1, step="mid")
    ax.fill_between(dist, 0.15, 0.85, where=b2 > 0, color=col2, step="mid")
    ax.set_ylim(0, 2)
    ax.set_yticks([0.5, 1.5])
    ax.set_yticklabels([c2, c1])
    ax.set_ylabel("Freno", fontsize=15)

    # 5) marcha
    ax = axes[4]
    glow_step(ax, dist, np.rint(df["ngear_d1"]), col1, lw=1.9)
    glow_step(ax, dist, np.rint(df["ngear_d2"]), col2, lw=1.9)
    ax.set_ylabel("Marcha", fontsize=15)
    ax.set_xlabel(f"Distancia en la vuelta (m) — referencia {c1}", fontsize=15)
    gmin = int(min(df["ngear_d1"].min(), df["ngear_d2"].min()))
    gmax = int(max(df["ngear_d1"].max(), df["ngear_d2"].max()))
    ax.set_ylim(gmin - 0.5, gmax + 0.6)
    ax.set_yticks(list(range(max(1, gmin), gmax + 1, 2)))

    # límites de sector
    for i, sb in enumerate(F["sector_boundaries_m"]):
        for a in axes:
            a.axvline(sb, color=ACCENT, lw=1.0, alpha=0.55, zorder=1)
        axes[4].text(sb, 0.04, f" Fin S{i + 1} ", transform=axes[4].get_xaxis_transform(), color=ACCENT, fontsize=11.5, ha="center", va="bottom",
                     bbox=dict(boxstyle="round,pad=0.15", fc=PANEL, ec="none", alpha=0.9))

    annotate_telemetry(axes, d1, d2, df, A, corners)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def annotate_telemetry(axes, d1, d2, df, A, corners):
    """Anotaciones de los momentos clave, colocadas a partir de los datos."""
    c1, c2 = d1["code"], d2["code"]
    F = A["findings"]
    dist = df["distance"].to_numpy()
    ax_sp, ax_dl = axes[0], axes[1]

    # velocidad máxima de cada piloto
    top_speed = max(F["max_speed"][c1]["max_kmh"], F["max_speed"][c2]["max_kmh"])
    x_end = float(dist[-1])
    peaks_close = abs(F["max_speed"][c1]["max_at_m"] - F["max_speed"][c2]["max_at_m"]) < 0.25 * x_end
    for tag, code, col in (("d1", c1, d1["color"]), ("d2", c2, d2["color"])):
        m = F["max_speed"][code]
        x, y = m["max_at_m"], m["max_kmh"]
        # etiqueta por encima del pico, dentro del margen superior del panel
        y_lab = min(y + 0.10 * top_speed, top_speed * 1.15)
        if peaks_close and tag == "d2":
            # picos cercanos: la segunda etiqueta va más arriba para no chocar
            y_lab = min(y_lab + 0.075 * top_speed, top_speed * 1.19)
        if x < 0.15 * x_end:
            xt, ha = x + 40, "left"
        elif x > 0.85 * x_end:
            xt, ha = x - 40, "right"
        elif tag == "d1":
            xt, ha = x - 40, "right"
        else:
            xt, ha = x + 60, "left"
        ax_sp.annotate(
            f"V. máx {code}: {fmt_n(y)} km/h",
            xy=(x, y),
            xytext=(xt, y_lab),
            ha=ha,
            fontsize=13,
            color=col,
            fontweight="bold",
            arrowprops=dict(arrowstyle="-", color=col, lw=1.0),
        )

    # primer cambio de líder hacia el piloto que ganó la vuelta (adelantamiento)
    winner = F["faster_lap"]
    fp = F.get("first_lead_change_to_" + c1) if winner == c1 else None
    if fp is None:
        fp = next((c for c in F["lead_changes_aligned_gap"] if c["new_leader"] == winner), None)
    if fp is not None:
        x = fp["distance_m"]
        y = float(np.interp(x, dist, df["speed_d1"]))
        ax_sp.annotate(
            f"{winner} pasa a liderar\n{fmt_n(x)} m · salida de la {fp['near']}",
            xy=(x, y),
            xytext=(x + 60, 0.17 * top_speed),
            fontsize=13.5,
            color=FG,
            fontweight="bold",
            ha="left",
            va="center",
            bbox=dict(boxstyle="round,pad=0.35", fc=CARD, ec=ACCENT, lw=1.2),
            arrowprops=dict(arrowstyle="->", color=ACCENT, lw=1.4),
        )
        ax_dl.axvline(x, color=ACCENT, lw=1.3, ls="--", alpha=0.9)

    # delta final
    dend = F["lap_time_difference_s"]
    ax_dl.annotate(
        f"Final: {fmt_s(dend)} s",
        xy=(dist[-1], float(df["delta"].iloc[-1])),
        xytext=(dist[-1] - 0.035 * dist[-1], float(df["delta"].iloc[-1]) + (float(df["delta"].max()) - float(df["delta"].min())) * 0.36),
        fontsize=14,
        color=FG,
        fontweight="bold",
        ha="right",
        arrowprops=dict(arrowstyle="->", color=FG, lw=1.2),
    )

    # mayores swings: el mayor a favor de cada piloto
    span = float(df["delta"].max()) - float(df["delta"].min())
    for code, col, sign in ((c1, d1["color"], -1), (c2, d2["color"], 1)):
        sw = F["biggest_gain_swing"].get(code)
        if not sw:
            continue
        xm = (sw["from_m"] + sw["to_m"]) / 2
        ym = float(np.interp(xm, dist, df["delta"]))
        label = f"{code} gana {fmt_n(abs(sw['change_s']), 3)} s\n{fmt_n(sw['from_m'])} a {fmt_n(sw['to_m'])} m"
        # colocar el texto en el lado libre
        if sign < 0:
            xt, yt, ha = xm - 0.06 * dist[-1], ym - span * 0.02, "right"
            if xm > 0.8 * dist[-1]:
                xt = sw["from_m"] - 0.02 * dist[-1]
        else:
            xt, yt, ha = xm, ym + span * 0.20, "center"
        ax_dl.annotate(
            label,
            xy=(xm, ym),
            xytext=(xt, yt),
            fontsize=13,
            color=col,
            fontweight="bold",
            ha=ha,
            va="center",
            bbox=dict(boxstyle="round,pad=0.3", fc=CARD, ec=col, lw=1.0),
            arrowprops=dict(arrowstyle="->", color=col, lw=1.2),
        )


def _text_bbox_data(ax, x, y, text, fontsize, pad_px=6):
    """Caja aproximada (en coords de datos) de un texto centrado en (x, y)."""
    fig = ax.figure
    px_per_pt = fig.dpi / 72.0
    w = (0.62 * fontsize * max(len(text), 1) + 2 * pad_px) * px_per_pt
    h = (1.25 * fontsize + 2 * pad_px) * px_per_pt
    inv = ax.transData.inverted()
    (x0, y0) = inv.transform((0, 0))
    (x1, y1) = inv.transform((w, h))
    return (x - (x1 - x0) / 2, y - (y1 - y0) / 2, x + (x1 - x0) / 2, y + (y1 - y0) / 2)


def _overlap(a, b, margin=0.0):
    return not (a[2] + margin < b[0] or b[2] + margin < a[0] or a[3] + margin < b[1] or b[3] + margin < a[1])


def plot_track(path, session_meta, d1, d2, df, A, session):
    c1, c2 = d1["code"], d2["code"]
    col1, col2 = d1["color"], d2["color"]
    F = A["findings"]
    corners = A["corners"]

    try:
        rot = float(session.get_circuit_info().rotation)
    except Exception:
        rot = 0.0
    xy = np.c_[df["x_d1"].to_numpy(), df["y_d1"].to_numpy()] / 10.0
    xy = rotate(xy, rot)

    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
    header_bar(fig)
    fig.text(0.04, 0.94, session_meta["track_title"], fontsize=30, fontweight="bold", ha="left", va="center")
    fig.text(0.04, 0.895, "Mini-sectores coloreados según quién ganó tiempo en cada tramo (cambio del delta)", fontsize=17, color=MUTED, ha="left", va="center")

    ax = fig.add_axes([0.015, 0.03, 0.63, 0.84])
    ax.set_facecolor(BG)
    ax.set_aspect("equal")
    ax.axis("off")

    xmin, xmax = xy[:, 0].min(), xy[:, 0].max()
    ymin, ymax = xy[:, 1].min(), xy[:, 1].max()
    padx = (xmax - xmin) * 0.14
    pady = (ymax - ymin) * 0.20
    ax.set_xlim(xmin - padx, xmax + padx)
    ax.set_ylim(ymin - pady * 1.25, ymax + pady)
    fig.canvas.draw()

    # contorno con halo exterior
    ax.plot(xy[:, 0], xy[:, 1], color="#3A4666", lw=40, alpha=0.18, solid_capstyle="round", zorder=0.6)
    ax.plot(xy[:, 0], xy[:, 1], color="#222A3C", lw=24, solid_capstyle="round", zorder=1)

    rg = df["rd"].to_numpy()
    for m in A["mini_sectors"]:
        sel = (rg >= m["rd_start"]) & (rg <= m["rd_end"])
        pts = xy[sel]
        if len(pts) < 2:
            continue
        segs = np.stack([pts[:-1], pts[1:]], axis=1)
        col = col1 if m["faster"] == c1 else (col2 if m["faster"] == c2 else "#888888")
        ax.add_collection(LineCollection(segs, colors=col, linewidths=26, capstyle="round", alpha=0.10, zorder=1.7))
        ax.add_collection(LineCollection(segs, colors=col, linewidths=17, capstyle="round", alpha=0.18, zorder=1.8))
        ax.add_collection(LineCollection(segs, colors=col, linewidths=9, capstyle="round", zorder=2))
        ax.add_collection(LineCollection(segs, colors="#FFFFFF", linewidths=1.6, capstyle="round", alpha=0.35, zorder=2.2))

    center = xy.mean(axis=0)
    occupied: list[tuple] = []
    track_step = max(1, len(xy) // 600)
    track_pts = xy[::track_step]

    def hits_track(box, clearance):
        inside = (
            (track_pts[:, 0] > box[0] - clearance)
            & (track_pts[:, 0] < box[2] + clearance)
            & (track_pts[:, 1] > box[1] - clearance)
            & (track_pts[:, 1] < box[3] + clearance)
        )
        return bool(inside.any())

    def place_label(anchor, text, fontsize, directions, distances, avoid_track=True, prefer=None, clearance=4):
        best = None
        for dscale in distances:
            for ang in directions:
                v = np.array([np.cos(ang), np.sin(ang)])
                q = anchor + v * dscale
                box = _text_bbox_data(ax, q[0], q[1], text, fontsize)
                pen = 0.0
                for ob in occupied:
                    if _overlap(box, ob, margin=4):
                        pen += 100
                if avoid_track and hits_track(box, clearance):
                    pen += 50
                xl, xr = ax.get_xlim()
                yb, yt = ax.get_ylim()
                if box[0] < xl or box[2] > xr or box[1] < yb or box[3] > yt:
                    pen += 200
                if prefer is not None:
                    pen += 0.5 * (1 - float(np.dot(v, prefer)))
                pen += 0.002 * dscale
                if best is None or pen < best[0]:
                    best = (pen, q, box)
                if pen < 1:
                    break
            if best is not None and best[0] < 1:
                break
        occupied.append(best[2])
        return best[1]

    # punto del primer cambio de liderato hacia el ganador de la vuelta
    winner = F["faster_lap"]
    fp = F.get("first_lead_change_to_" + c1) if winner == c1 else None
    if fp is None:
        fp = next((c for c in F["lead_changes_aligned_gap"] if c["new_leader"] == winner), None)
    callout_anchor = None
    if fp is not None:
        k = int(np.argmin(np.abs(df["distance"].to_numpy() - fp["distance_m"])))
        callout_anchor = xy[k]
        ax.scatter([callout_anchor[0]], [callout_anchor[1]], s=420, facecolor="none", edgecolor=ACCENT, lw=3, zorder=6)

    # zonas de frenado de driver1: trazo rojo fino sobre la pista
    dist_arr = df["distance"].to_numpy()
    for z0, z1 in brake_zones(dist_arr, df["brake_d1"].to_numpy(), min_len_m=40.0):
        sel = (dist_arr >= z0) & (dist_arr <= z1)
        pts = xy[sel]
        if len(pts) >= 2:
            segs = np.stack([pts[:-1], pts[1:]], axis=1)
            ax.add_collection(LineCollection(segs, colors=BRAKE_ZONE, linewidths=3.0, alpha=0.95, zorder=3))

    # salida/meta
    p0, p1 = xy[0], xy[6]
    t = p1 - p0
    t = t / (np.linalg.norm(t) + 1e-9)
    n = np.array([-t[1], t[0]])
    ax.plot([p0[0] - n[0] * 26, p0[0] + n[0] * 26], [p0[1] - n[1] * 26, p0[1] + n[1] * 26], color="white", lw=4, zorder=5)
    sf_dirs = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    q = place_label(p0, "Salida / meta", 14, sf_dirs, [95, 120, 150, 180], clearance=16)
    ax.annotate("Salida / meta", xy=p0, xytext=(q[0], q[1]), color="white", fontsize=14, ha="center", va="center",
                arrowprops=dict(arrowstyle="-", color="white", lw=1.0), zorder=6)

    # llamada del adelantamiento (antes que los números de curva para reservar su espacio)
    if callout_anchor is not None:
        txt = f"{winner} pasa a liderar\n{fmt_n(fp['distance_m'])} m · {fp['near']}"
        v = callout_anchor - center
        v = v / (np.linalg.norm(v) + 1e-9)
        dirs = np.linspace(0, 2 * np.pi, 36, endpoint=False)
        q = place_label(callout_anchor, txt.replace("\n", "  "), 15, dirs, [150, 190, 230, 270, 120], prefer=v)
        ax.annotate(
            txt,
            xy=callout_anchor,
            xytext=(q[0], q[1]),
            fontsize=15,
            color=FG,
            fontweight="bold",
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.4", fc=CARD, ec=ACCENT, lw=1.4),
            arrowprops=dict(arrowstyle="->", color=ACCENT, lw=1.6),
            zorder=7,
        )

    # números de curva
    cx = rotate(np.array([[c["x"], c["y"]] for c in corners]) / 10.0, rot) if corners else np.zeros((0, 2))
    dirs = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    for c, p in zip(corners, cx):
        near = xy[np.argmin(np.hypot(xy[:, 0] - p[0], xy[:, 1] - p[1]))]
        v = near - center
        v = v / (np.linalg.norm(v) + 1e-9)
        q = place_label(near, "88", 14, dirs, [48, 62, 80, 100, 125], prefer=v)
        ax.plot([near[0], q[0]], [near[1], q[1]], color="#555C6E", lw=1.0, zorder=3)
        ax.text(q[0], q[1], str(c["number"]), color=FG, fontsize=14, ha="center", va="center", zorder=4,
                bbox=dict(boxstyle="circle,pad=0.25", fc=CARD, ec="#555C6E", lw=1.0))

    # leyenda
    handles = [
        Line2D([0], [0], color=col1, lw=8, label=f"{c1} ganó tiempo en el mini-sector"),
        Line2D([0], [0], color=col2, lw=8, label=f"{c2} ganó tiempo en el mini-sector"),
        Line2D([0], [0], color=BRAKE_ZONE, lw=3, label=f"Zona de frenado ({c1})"),
    ]
    leg = ax.legend(handles=handles, loc="upper left", frameon=True, fontsize=14, facecolor=PANEL, edgecolor=GRID, labelcolor=FG)
    leg.set_zorder(8)

    draw_stats_panel(fig, d1, d2, A)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def draw_stats_panel(fig, d1, d2, A):
    c1, c2 = d1["code"], d2["code"]
    F = A["findings"]
    S = A["drivers"]
    x0, y0, w, h = 0.655, 0.05, 0.325, 0.80
    fig.patches.append(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.008,rounding_size=0.012", transform=fig.transFigure, fc=PANEL, ec="#2B4C8C", lw=1.4, alpha=0.98))
    fig.patches.append(Rectangle((x0 + 0.012, y0 + h - 0.002), 0.06, 0.005, transform=fig.transFigure, fc=NEON, ec="none"))
    tx = x0 + 0.018
    y = y0 + h - 0.045
    fig.text(tx, y, "Resumen del duelo", fontsize=22, fontweight="bold", va="center")
    y -= 0.05

    def row(label, v1, v2, yy, bold=False):
        fig.text(tx, yy, label, fontsize=15, color=MUTED, va="center")
        fig.text(x0 + w - 0.115, yy, v1, fontsize=16, color=d1["color"], va="center", ha="right", fontweight="bold" if bold else "normal")
        fig.text(x0 + w - 0.018, yy, v2, fontsize=16, color=d2["color"], va="center", ha="right", fontweight="bold" if bold else "normal")

    fig.text(x0 + w - 0.115, y, c1, fontsize=17, color=d1["color"], va="center", ha="right", fontweight="bold")
    fig.text(x0 + w - 0.018, y, c2, fontsize=17, color=d2["color"], va="center", ha="right", fontweight="bold")
    y -= 0.042
    row("Tiempo de vuelta", S[c1]["lap_time"], S[c2]["lap_time"], y, bold=True); y -= 0.038
    for i in range(3):
        row(f"Sector {i + 1}", fmt_n(S[c1]["sector_times_s"][i], 3), fmt_n(S[c2]["sector_times_s"][i], 3), y); y -= 0.036
    row("Neumático", f"{S[c1]['compound_es']} · {S[c1]['tyre_life_laps']} v.", f"{S[c2]['compound_es']} · {S[c2]['tyre_life_laps']} v.", y); y -= 0.036
    row("Velocidad máxima", f"{fmt_n(F['max_speed'][c1]['max_kmh'])} km/h", f"{fmt_n(F['max_speed'][c2]['max_kmh'])} km/h", y); y -= 0.036
    row("Vel. trampa meta", f"{fmt_n(S[c1]['speed_traps_kmh']['speed_fl'])} km/h", f"{fmt_n(S[c2]['speed_traps_kmh']['speed_fl'])} km/h", y); y -= 0.03
    fig.lines.append(Line2D([tx, x0 + w - 0.018], [y, y], transform=fig.transFigure, color=GRID, lw=1.2))
    y -= 0.035

    lines = summary_lines(d1, d2, A)
    for ln in lines:
        fig.text(tx, y, ln, fontsize=14.5, color=FG, va="center", wrap=True)
        y -= 0.034


def summary_lines(d1, d2, A) -> list[str]:
    return A.get("summary_lines", [])


# --------------------------------------------------------------- textos -----
def build_summary_lines(d1, d2, A) -> list[str]:
    """Frases cortas con cifras reales para el panel del mapa (genéricas)."""
    c1, c2 = d1["code"], d2["code"]
    F = A["findings"]
    S = A["drivers"]
    out = []
    diff = F["lap_time_difference_s"]
    faster = F["faster_lap"]
    out.append(f"Diferencia de vuelta: {fmt_n(abs(diff), 3)} s a favor de {faster}")
    sd = F["sector_differences_s"]
    out.append("Por sectores (" + c1 + " − " + c2 + "): " + " · ".join(f"S{i + 1} {fmt_s(v)}" for i, v in enumerate(sd)))
    g0, gf = F["gap_at_lap_start_s"], F["gap_at_finish_s"]
    if g0 is not None and gf is not None:
        lead0 = c2 if g0 > 0 else c1
        leadf = c2 if gf > 0 else c1
        out.append(f"En pista: al inicio {lead0} delante por {fmt_n(abs(g0), 3)} s")
        out.append(f"En pista: en meta {leadf} delante por {fmt_n(abs(gf), 3)} s")
    fp = F.get("first_lead_change_to_" + c1) if faster == c1 else None
    if fp is None:
        fp = next((c for c in F["lead_changes_aligned_gap"] if c["new_leader"] == faster), None)
    if fp is not None and g0 is not None and ((g0 > 0 and faster == c1) or (g0 < 0 and faster == c2)):
        out.append(f"{faster} pasa a liderar a los {fmt_n(fp['distance_m'])} m ({fp['near']})")
    for code in (c1, c2):
        sw = F["biggest_gain_swing"].get(code)
        if sw:
            cs = ", ".join(f"c.{n}" for n in sw["corners"][:4])
            out.append(f"Mayor tramo de {code}: {fmt_n(abs(sw['change_s']), 3)} s ({fmt_n(sw['from_m'])}–{fmt_n(sw['to_m'])} m{' · ' + cs if cs else ''})")
    mc = F["mini_sector_dominance_count"]
    out.append(f"Mini-sectores ganados: {c1} {mc[c1]} · {c2} {mc[c2]} (de {sum(mc.values())})")
    return out


# ----------------------------------------------------------------- JSON -----
def export_json(path, session_meta, d1, d2, df, A, n_points=400):
    c1, c2 = d1["code"], d2["code"]
    idx = np.unique(np.linspace(0, len(df) - 1, n_points).round().astype(int))
    sub = df.iloc[idx]

    def arr(col, digits=3):
        return [round(float(v), digits) for v in sub[col]]

    payload = {
        "metadata": session_meta["json"],
        "drivers": A["drivers"],
        "summary": A["findings"],
        "mini_sectors": A["mini_sectors"],
        "corners": [
            {"number": c["number"], "distance_m": round(c["distance_m"], 1), "relative_distance": round(c["rd"], 4)}
            for c in A["corners"]
        ],
        "telemetry": {
            "description": "Series alineadas por RelativeDistance (fracción de vuelta). distance_m = distancia de driver1. delta_s = t_driver1 - t_driver2. gap_s = diferencia en pista (positivo = driver1 detrás).",
            "driver1": c1,
            "driver2": c2,
            "relative_distance": arr("rd", 4),
            "distance_m": arr("distance", 1),
            "delta_s": arr("delta", 3),
            "gap_s": arr("gap", 3),
            c1: {
                "speed_kmh": arr("speed_d1", 1),
                "throttle_pct": arr("throttle_d1", 0),
                "brake": [int(v > 0.5) for v in sub["brake_d1"]],
                "gear": [int(round(v)) for v in sub["ngear_d1"]],
                "drs": [int(round(v)) for v in sub["drs_d1"]],
                "lap_time_s": arr("laptime_d1", 3),
                "x": arr("x_d1", 1),
                "y": arr("y_d1", 1),
            },
            c2: {
                "speed_kmh": arr("speed_d2", 1),
                "throttle_pct": arr("throttle_d2", 0),
                "brake": [int(v > 0.5) for v in sub["brake_d2"]],
                "gear": [int(round(v)) for v in sub["ngear_d2"]],
                "drs": [int(round(v)) for v in sub["drs_d2"]],
                "lap_time_s": arr("laptime_d2", 3),
                "x": arr("x_d2", 1),
                "y": arr("y_d2", 1),
            },
        },
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


# ----------------------------------------------------------------- main -----
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Analiza un duelo vuelta a vuelta con telemetría oficial de FastF1.")
    p.add_argument("--year", type=int, default=2021)
    p.add_argument("--gp", default="Abu Dhabi", help='Nombre o número de ronda, p. ej. "Abu Dhabi"')
    p.add_argument("--session", default="R", help="R, Q, S, SQ, FP1, FP2, FP3")
    p.add_argument("--lap", type=int, default=58)
    p.add_argument("--driver1", default="VER", help="Piloto de referencia (delta = t1 - t2)")
    p.add_argument("--driver2", default="HAM")
    p.add_argument("--output-dir", default=str(OUTPUT_DIR))
    p.add_argument("--no-reel", action="store_true", help="No generar la tarjeta vertical 9:16")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    setup_fonts()
    enable_cache()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gp = int(args.gp) if str(args.gp).isdigit() else args.gp
    session = fastf1.get_session(args.year, gp, args.session)
    session.load(telemetry=True, laps=True, weather=False, messages=False)

    d1 = load_driver_lap(session, args.driver1.upper(), args.lap)
    d2 = load_driver_lap(session, args.driver2.upper(), args.lap)
    df = build_aligned(d1, d2)
    A = analyze(session, d1, d2, df)
    A["summary_lines"] = build_summary_lines(d1, d2, A)

    event_name = str(session.event["EventName"])
    gp_es = GP_ES.get(str(session.event.get("Location", "")), None) or GP_ES.get(event_name.replace(" Grand Prix", ""), event_name.replace(" Grand Prix", ""))
    sess_es = SESSION_ES.get(args.session.upper(), str(session.name))
    c1, c2 = d1["code"], d2["code"]
    S = A["drivers"]
    meta = {
        "title": f"{gp_es} {args.year} · Vuelta {args.lap}: {c1} vs {c2}",
        "subtitle": (
            f"{sess_es} · {d1['full_name']} {S[c1]['lap_time']} ({S[c1]['compound_es']}, {S[c1]['tyre_life_laps']} vueltas)  vs  "
            f"{d2['full_name']} {S[c2]['lap_time']} ({S[c2]['compound_es']}, {S[c2]['tyre_life_laps']} vueltas) · Telemetría oficial F1 vía FastF1"
        ),
        "track_title": f"{gp_es} {args.year} · Dominio en pista, vuelta {args.lap}",
        "json": {
            "year": args.year,
            "event": event_name,
            "location": str(session.event.get("Location", "")),
            "session": args.session.upper(),
            "session_name": str(session.name),
            "lap": args.lap,
            "driver1": c1,
            "driver2": c2,
            "source": "Formula 1 live timing data vía FastF1 " + fastf1.__version__,
            "delta_definition": "delta_s = tiempo de vuelta transcurrido de driver1 menos el de driver2 en el mismo punto (negativo = driver1 más rápido hasta ahí)",
            "gap_definition": "gap_s = tiempo de sesión de driver1 menos el de driver2 al pasar por el mismo punto (positivo = driver1 detrás)",
        },
    }

    try:
        total_laps = int(session.total_laps) if session.total_laps else None
    except Exception:
        total_laps = None
    meta["is_last_lap"] = bool(args.session.upper() == "R" and total_laps and args.lap == total_laps)
    meta["json"]["total_laps"] = total_laps

    stem = f"{slugify(event_name.replace(' Grand Prix', ''))}_{args.year}"
    if args.session.upper() != "R":
        stem += f"_{args.session.lower()}"
    paths = {
        "telemetry": out_dir / f"{stem}_telemetry.png",
        "track": out_dir / f"{stem}_track_dominance.png",
        "reel": out_dir / f"{stem}_reel_9x16.png",
        "json": out_dir / f"{stem}_lap{args.lap}.json",
    }

    plot_telemetry(paths["telemetry"], meta, d1, d2, df, A, A["corners"])
    plot_track(paths["track"], meta, d1, d2, df, A, session)
    payload = export_json(paths["json"], meta, d1, d2, df, A)
    if not args.no_reel:
        from reel_card import plot_reel  # noqa

        plot_reel(paths["reel"], meta, d1, d2, df, A, session)

    print_report(d1, d2, A)
    for k, p in paths.items():
        if k == "reel" and args.no_reel:
            continue
        print(f"[ok] {p}")
    return 0


def print_report(d1, d2, A):
    c1, c2 = d1["code"], d2["code"]
    S, F = A["drivers"], A["findings"]
    print("=" * 72)
    for c in (c1, c2):
        s = S[c]
        print(f"{c} {s['name']} ({s['team']}): vuelta {s['lap_time']} | S1 {s['sector_times_s'][0]} S2 {s['sector_times_s'][1]} S3 {s['sector_times_s'][2]} | "
              f"{s['compound']} vida {s['tyre_life_laps']} nuevo={s['fresh_tyre']} | trampas {s['speed_traps_kmh']}")
    print(json.dumps({k: v for k, v in F.items() if k not in ("corner_min_speeds",)}, ensure_ascii=False, indent=1, default=str))
    for cm in F["corner_min_speeds"]:
        print("  curva", cm)
    for ln in A["summary_lines"]:
        print("  -", ln)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.exit(main())
