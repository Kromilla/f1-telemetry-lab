#!/usr/bin/env bash
# Copia los resultados ya generados (PNG, JSON, CSV) al sitio estático.
# No instala dependencias de Python ni reentrena modelos.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SITE="$ROOT/site"
ASSETS="$SITE/assets"
DATA="$SITE/data"

mkdir -p "$ASSETS" "$DATA"

copy_required() {
  local src="$1"
  local dest="$2"
  if [[ ! -f "$src" ]]; then
    echo "Falta el archivo requerido: $src" >&2
    exit 1
  fi
  cp "$src" "$dest"
}

# Gráficas PNG publicadas
for png in \
  abu_dhabi_2021_telemetry.png \
  abu_dhabi_2021_track_dominance.png \
  abu_dhabi_2021_reel_9x16.png \
  model_benchmark_dashboard.png \
  pit_window_dashboard.png \
  tire_degradation_curves.png
do
  copy_required "$ROOT/outputs/$png" "$ASSETS/$png"
done

# Resultados tabulares / JSON
copy_required "$ROOT/outputs/abu_dhabi_2021_lap58.json" "$DATA/abu_dhabi_2021_lap58.json"
copy_required "$ROOT/outputs/model_insights.json" "$DATA/model_insights.json"
copy_required "$ROOT/outputs/roc_curves_auxiliary.json" "$DATA/roc_curves_auxiliary.json"
copy_required "$ROOT/outputs/tire_degradation_curves.csv" "$DATA/tire_degradation_curves.csv"
copy_required "$ROOT/models/metrics.json" "$DATA/metrics.json"
copy_required "$ROOT/data/dataset_summary.json" "$DATA/dataset_summary.json"

echo "Sitio estático listo en $SITE"
