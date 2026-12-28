#!/usr/bin/env python3
"""
Construye el dataset limpio de vueltas de carrera a partir de datos oficiales de FastF1.

    python src/build_dataset.py
    python src/build_dataset.py --races 2021:AbuDhabi 2024:Bahrain ...

Salida: data/f1_race_laps.csv  (+ data/dataset_summary.json con el conteo de filtros)

Filtros aplicados por carrera
-----------------------------
* vueltas de entrada/salida de boxes (PitInTime / PitOutTime)
* vueltas bajo Safety Car, VSC o bandera roja (TrackStatus contiene 4, 5, 6 o 7)
* vuelta 1 (salida lanzada / parrilla)
* vueltas sin tiempo, sin compuesto o sin edad de neumático
* outliers: vueltas > 107 % de la mediana de vueltas en verde de la carrera (regla del 107 %
  aplicada a la mediana, para no descartar ritmo normal con mucha gasolina)
  y vueltas cuyo tiempo se aleja más de 3 s de la mediana móvil del propio piloto
  (errores, tráfico extremo, trompos)
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import fastf1

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "fastf1_cache"
DATA_DIR = ROOT / "data"

DEFAULT_RACES = [
    (2021, "Abu Dhabi"),
    (2021, "Bahrain"),
    (2022, "Bahrain"),
    (2022, "Spain"),
    (2022, "Austria"),
    (2022, "Great Britain"),
    (2022, "Italy"),
    (2022, "Abu Dhabi"),
]

DRY = {"SOFT", "MEDIUM", "HARD"}


def _status_has(status: str, codes: str) -> bool:
    s = str(status) if status is not None else ""
    return any(c in s for c in codes)


def load_race(year: int, gp: str):
    session = fastf1.get_session(year, gp, "R")
    session.load(laps=True, telemetry=False, weather=True, messages=False)
    return session


def clean_race(session, year: int) -> tuple[pd.DataFrame, dict]:
    laps = session.laps.copy()
    event = session.event
    circuit = str(event["Location"])
    gp_name = str(event["EventName"]).replace(" Grand Prix", "")
    race_id = f"{year}_{gp_name.replace(' ', '_')}"
    total_laps = int(session.total_laps) if session.total_laps else int(laps["LapNumber"].max())

    stats = {"race_id": race_id, "year": year, "gp": gp_name, "circuit": circuit,
             "total_laps": total_laps, "raw_laps": int(len(laps))}

    laps["LapTime_s"] = laps["LapTime"].dt.total_seconds()
    n0 = len(laps)

    # sin tiempo / sin datos de neumático
    m_valid = laps["LapTime_s"].notna() & laps["Compound"].isin(DRY) & laps["TyreLife"].notna()
    stats["dropped_missing_or_wet"] = int((~m_valid).sum())
    laps = laps[m_valid]

    # vuelta 1
    m_lap1 = laps["LapNumber"] <= 1
    stats["dropped_lap1"] = int(m_lap1.sum())
    laps = laps[~m_lap1]

    # pit in / pit out
    m_pit = laps["PitInTime"].notna() | laps["PitOutTime"].notna()
    stats["dropped_pit_in_out"] = int(m_pit.sum())
    laps = laps[~m_pit]

    # SC / VSC / roja
    m_sc = laps["TrackStatus"].apply(lambda s: _status_has(s, "4567"))
    stats["dropped_sc_vsc_red"] = int(m_sc.sum())
    laps = laps[~m_sc]

    # 107 %: se aplica sobre la mediana de las vueltas en verde de la carrera (no sobre la vuelta
    # más rápida, que suele ser con poco combustible y dejaría fuera ritmo normal de carrera)
    ref = laps["LapTime_s"].median()
    m_107 = laps["LapTime_s"] > 1.07 * ref
    stats["dropped_107pct"] = int(m_107.sum())
    laps = laps[~m_107]

    # outliers respecto a la mediana móvil del piloto (dentro del stint)
    laps = laps.sort_values(["Driver", "LapNumber"]).reset_index(drop=True)
    roll = (
        laps.groupby(["Driver", "Stint"])["LapTime_s"]
        .transform(lambda s: s.rolling(5, center=True, min_periods=2).median())
    )
    m_out = (laps["LapTime_s"] - roll).abs() > 3.0
    stats["dropped_driver_outliers"] = int(m_out.sum())
    laps = laps[~m_out].reset_index(drop=True)

    # clima: se asigna la muestra meteorológica más cercana al inicio de la vuelta
    w = session.weather_data.copy()
    if w is not None and len(w):
        w = w.sort_values("Time")
        laps = laps.sort_values("LapStartTime")
        laps = pd.merge_asof(
            laps, w[["Time", "AirTemp", "TrackTemp", "Humidity", "Rainfall"]],
            left_on="LapStartTime", right_on="Time", direction="nearest", suffixes=("", "_w"),
        )
    else:
        for c in ("AirTemp", "TrackTemp", "Humidity", "Rainfall"):
            laps[c] = np.nan

    race_median = float(laps["LapTime_s"].median())
    out = pd.DataFrame({
        "race_id": race_id,
        "year": year,
        "gp": gp_name,
        "circuit": circuit,
        "driver": laps["Driver"],
        "team": laps["Team"],
        "lap_number": laps["LapNumber"].astype(int),
        "total_laps": total_laps,
        "stint": laps["Stint"].astype(int),
        "compound": laps["Compound"],
        "tyre_life": laps["TyreLife"].astype(float),
        "fresh_tyre": laps["FreshTyre"].astype(bool),
        "race_fraction": laps["LapNumber"] / total_laps,
        "fuel_load_est": (1.0 - (laps["LapNumber"] - 1) / total_laps),  # fracción de combustible restante (aprox. lineal)
        "laps_remaining": total_laps - laps["LapNumber"],
        "position": laps["Position"],
        "track_temp": laps["TrackTemp"],
        "air_temp": laps["AirTemp"],
        "humidity": laps["Humidity"],
        "lap_time_s": laps["LapTime_s"],
        "race_median_lap_s": race_median,
        "lap_time_delta_s": laps["LapTime_s"] - race_median,
    })

    # target: ¿el piloto entra a boxes en las próximas 3 vueltas?
    # Se calcula sobre TODAS las vueltas originales del piloto (incluidas las de pit-in),
    # buscando la siguiente vuelta con PitInTime.
    all_laps = session.laps[["Driver", "LapNumber", "PitInTime"]].copy()
    pit_laps = all_laps[all_laps["PitInTime"].notna()].groupby("Driver")["LapNumber"].apply(lambda s: np.sort(s.to_numpy()))
    last_lap = all_laps.groupby("Driver")["LapNumber"].max()

    def target(row):
        pits = pit_laps.get(row["driver"], np.array([]))
        nxt = pits[pits > row["lap_number"]]
        if len(nxt) and nxt[0] - row["lap_number"] <= 3:
            return 1
        return 0

    out["pit_next_3"] = out.apply(target, axis=1).astype(int)
    # vueltas finales: si el piloto termina la carrera en <=3 vueltas sin parar, no hay decisión de parada -> se excluyen del clasificador
    def censored(row):
        pits = pit_laps.get(row["driver"], np.array([]))
        nxt = pits[pits > row["lap_number"]]
        return int(len(nxt) == 0 and last_lap[row["driver"]] - row["lap_number"] <= 3)
    out["pit_target_censored"] = out.apply(censored, axis=1).astype(int)

    # degradación reciente: cambio de ritmo respecto a la mediana de las 3 vueltas anteriores del mismo stint
    out = out.sort_values(["driver", "lap_number"]).reset_index(drop=True)
    prev = out.groupby(["driver", "stint"])["lap_time_delta_s"].transform(
        lambda s: s.shift(1).rolling(3, min_periods=1).median()
    )
    out["pace_trend_s"] = (out["lap_time_delta_s"] - prev).fillna(0.0)
    out["stint_lap"] = out.groupby(["driver", "stint"]).cumcount() + 1

    stats["clean_laps"] = int(len(out))
    stats["pit_next_3_rate"] = round(float(out.loc[out["pit_target_censored"] == 0, "pit_next_3"].mean()), 4)
    stats["race_median_lap_s"] = round(race_median, 3)
    return out, stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--races", nargs="*", help="Lista año:GP, p. ej. 2021:AbuDhabi 2024:Italy")
    ap.add_argument("--out", default=str(DATA_DIR / "f1_race_laps.csv"))
    args = ap.parse_args(argv)

    races = DEFAULT_RACES
    if args.races:
        races = []
        for r in args.races:
            y, gp = r.split(":", 1)
            races.append((int(y), gp))

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(CACHE_DIR))
    warnings.filterwarnings("ignore")
    fastf1.set_log_level("ERROR")

    frames, summaries = [], []
    for year, gp in races:
        try:
            session = load_race(year, gp)
            df, st = clean_race(session, year)
        except Exception as exc:  # noqa: BLE001
            print(f"[!] {year} {gp}: no se pudo cargar ({exc})", file=sys.stderr)
            continue
        frames.append(df)
        summaries.append(st)
        print(f"[ok] {st['race_id']}: {st['raw_laps']} vueltas brutas -> {st['clean_laps']} limpias "
              f"(pit {st['dropped_pit_in_out']}, SC/VSC {st['dropped_sc_vsc_red']}, 107% {st['dropped_107pct']}, "
              f"outliers {st['dropped_driver_outliers']})")

    if not frames:
        print("No se cargó ninguna carrera", file=sys.stderr)
        return 1
    data = pd.concat(frames, ignore_index=True)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(out_path, index=False, float_format="%.4f")
    summary = {
        "races": summaries,
        "n_races": len(summaries),
        "n_laps": int(len(data)),
        "n_drivers": int(data["driver"].nunique()),
        "pit_next_3_positive_rate": round(float(data.loc[data["pit_target_censored"] == 0, "pit_next_3"].mean()), 4),
        "compounds": data["compound"].value_counts().to_dict(),
    }
    (out_path.parent / "dataset_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nDataset: {len(summaries)} carreras, {len(data)} vueltas limpias -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
