<div align="center">

# 🏎️ F1 Telemetry Lab

### Telemetría, degradación de neumáticos y Machine Learning en Fórmula 1

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![FastF1](https://img.shields.io/badge/FastF1-3.10-E10600)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-4.7-4CBB17)
![XGBoost](https://img.shields.io/badge/XGBoost-3.5-EB5E28)

</div>

**F1 Telemetry Lab** es un proyecto de ciencia de datos que convierte datos reales de Fórmula 1 en análisis visuales estilo retransmisión. Compara dos pilotos vuelta a vuelta y entrena modelos para predecir el ritmo de una vuelta y detectar cuándo un piloto está a punto de entrar a boxes.

| 🏁 Carreras | ⏱️ Vueltas limpias | 👤 Pilotos | 🤖 Modelos evaluados |
|:---:|:---:|:---:|:---:|
| **8** | **6.964** | **24** | **14** (7 por tarea, incluidos los modelos base) |

- **Tiempo de vuelta:** gana **Ridge**, con un MAE de **0,6865 s** y R² de **0,5361**. Reduce el error un **34,2 %** frente al modelo base.
- **Ventana de pit stop:** gana **HistGradientBoosting**, con **ROC-AUC de 0,7910** y **PR-AUC de 0,4246**.
- **Caso de estudio:** la última vuelta de Abu Dabi 2021, Max Verstappen contra Lewis Hamilton.

## Dashboard web

Hay un sitio estático en [`site/`](site/) que muestra estos mismos resultados en el navegador: el duelo de Abu Dabi 2021, las métricas de los modelos, la degradación de neumáticos y la galería de PNG. No instala las dependencias de Python ni reentrena nada.

El dashboard es multiidioma: **Español** (por defecto), **English** y **Português**. El selector está en el encabezado; el idioma se guarda en `localStorage`. Si no hay preferencia guardada, se usa el idioma del navegador y, si no es uno de esos tres, el español. Los textos de la interfaz, las etiquetas de los gráficos y los nombres de las métricas salen de `site/i18n/es.json`, `en.json` y `pt.json`.

```bash
bash site/build.sh
python3 -m http.server 4173 --directory site
```

Luego abre `http://127.0.0.1:4173`. El script copia a `site/assets/` y `site/data/` las gráficas de `outputs/` y [`models/metrics.json`](models/metrics.json).

Para publicarlo en **Vercel**:

| Ajuste | Valor |
|---|---|
| Framework Preset | Other |
| Root Directory | `.` (raíz del repositorio) |
| Install Command | `echo 'Sitio estático: se omite pip y requirements.txt'` |
| Build Command | `bash site/build.sh` |
| Output Directory | `site` |

[`vercel.json`](vercel.json) fija esos valores (`framework: null`) para que Vercel no detecte `requirements.txt` como una aplicación Python. [`.vercelignore`](.vercelignore) deja fuera el código, el dataset y los `.joblib`.

---

## 📊 Datos

El dataset incluido, `data/f1_race_laps.csv`, se descargó con FastF1. Se eliminaron la vuelta 1, las entradas y salidas de boxes, las vueltas bajo Safety Car, VSC o bandera roja, los datos incompletos o de lluvia y los valores atípicos. El detalle de los filtros está en [`data/dataset_summary.json`](data/dataset_summary.json).

| Año | Gran Premio | Circuito | Vueltas originales | Vueltas limpias |
|---:|---|---|---:|---:|
| 2021 | Abu Dabi | Yas Island | 1.000 | 815 |
| 2021 | Baréin | Sakhir | 1.027 | 848 |
| 2022 | Baréin | Sakhir | 1.125 | 892 |
| 2022 | España | Barcelona | 1.230 | 1.102 |
| 2022 | Austria | Spielberg | 1.324 | 842 |
| 2022 | Gran Bretaña | Silverstone | 815 | 657 |
| 2022 | Italia | Monza | 971 | 778 |
| 2022 | Abu Dabi | Yas Island | 1.117 | 1.030 |
| | **Total** | | **8.609** | **6.964** |

## 🤖 Modelos de Machine Learning

**Validación:** Leave-One-Race-Out. En cada partición se deja una carrera completa fuera para evaluar, de modo que el modelo siempre se prueba con una carrera que no vio. Los hiperparámetros se ajustan con `RandomizedSearchCV` y `GroupKFold(3)` por carrera, usando solo las carreras de entrenamiento de cada partición. El modelo ganador se vuelve a ajustar con todas las carreras para guardarlo.

Todas las métricas siguientes son **out-of-fold** y provienen de [`models/metrics.json`](models/metrics.json).

### Regresión: tiempo de vuelta

Objetivo: diferencia en segundos entre el tiempo de la vuelta y la mediana de su carrera (`lap_time_delta_s`). El ganador se elige por el menor MAE.

| Modelo | MAE (s) ↓ | RMSE (s) ↓ | R² ↑ |
|---|---:|---:|---:|
| **Ridge 🏆** | 0,6865 | 0,9089 | 0,5361 |
| Random Forest | 0,7593 | 0,9785 | 0,4623 |
| Extra Trees | 0,7609 | 0,9810 | 0,4595 |
| HistGradientBoosting | 0,7701 | 0,9904 | 0,4492 |
| XGBoost | 0,7815 | 0,9996 | 0,4389 |
| LightGBM | 0,7835 | 1,0008 | 0,4375 |
| Dummy (mediana) | 1,0428 | 1,3345 | -0,0001 |

![Benchmark de modelos](outputs/model_benchmark_dashboard.png)

### Clasificación: ventana de pit stop

Objetivo: determinar si el piloto entra a boxes en las **próximas 3 vueltas** (`pit_next_3`). Se usan **6.594 vueltas**; se excluyen las vueltas finales en las que el piloto termina sin parar. El **14,10 %** de las vueltas son positivas. El ganador se elige por el mayor ROC-AUC.

F1, precisión, recall y accuracy se calculan con un umbral de **0,5**.

| Modelo | ROC-AUC ↑ | PR-AUC ↑ | F1 ↑ | Precisión | Recall | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| **HistGradientBoosting 🏆** | 0,7910 | 0,4246 | 0,4159 | 0,2984 | 0,6860 | 0,7282 |
| XGBoost | 0,7798 | 0,3653 | 0,4131 | 0,2955 | 0,6860 | 0,7251 |
| LightGBM | 0,7704 | 0,3527 | 0,3996 | 0,2907 | 0,6387 | 0,7293 |
| Regresión logística | 0,7698 | 0,3305 | 0,4096 | 0,2948 | 0,6710 | 0,7272 |
| Random Forest | 0,7694 | 0,3905 | 0,4024 | 0,3192 | 0,5441 | 0,7721 |
| Extra Trees | 0,7497 | 0,3519 | 0,3610 | 0,3089 | 0,4344 | 0,7831 |
| Dummy (clase mayoritaria) | 0,4316 | 0,1227 | 0,0000 | 0,0000 | 0,0000 | 0,8590 |

![Dashboard de ventana de pit stop](outputs/pit_window_dashboard.png)

> En la gráfica ROC publicada, la curva de **HistGradientBoosting** corresponde a las predicciones exactas de la validación anidada. Las demás curvas se generaron con una validación Leave-One-Race-Out auxiliar y parámetros fijos, porque el primer entrenamiento solo guardó las predicciones del ganador; por eso sus AUC pueden diferir ligeramente de la tabla oficial. Los nuevos entrenamientos guardan las curvas exactas de todos los clasificadores en `models/roc_curves.json`.

### Degradación de neumáticos

![Curvas de degradación](outputs/tire_degradation_curves.png)

| Compuesto | Vueltas | Pérdida estimada (s/vuelta) | Punto de caída (*tire cliff*) |
|---|---:|---:|---|
| SOFT | 1.653 | 0,1230 | Sin caída brusca clara |
| MEDIUM | 2.807 | 0,0606 | Sin caída brusca clara |
| HARD | 2.504 | 0,0533 | Sin caída brusca clara |

Este análisis descriptivo descuenta el efecto del avance de carrera estimado por Ridge y compara vueltas dentro de un mismo stint. Se prueba un cambio de pendiente para cada compuesto y solo se acepta si mejora el criterio BIC. En estos datos no aparece una caída brusca clara; los equipos suelen cambiar los neumáticos antes de que llegue.

### Limitaciones

- El dataset contiene solo ocho carreras de 2021 y 2022 en seco. Los resultados pueden cambiar en otras temporadas o circuitos.
- El objetivo de regresión es relativo a la mediana de cada carrera, no un tiempo absoluto.
- Los clasificadores usan pesos por clase. Sus probabilidades no están calibradas y generan bastantes falsas alarmas: la precisión del ganador es 0,2984.
- El modelo final de clasificación guarda un umbral de **0,63**, elegido para maximizar F1 con validación agrupada sobre todo el dataset. Las métricas de la tabla usan 0,5.
- La importancia por permutación de los dashboards se calcula con los modelos finales sobre el dataset completo y es solo interpretativa.

## 🏁 Caso de estudio: Abu Dabi 2021, vuelta 58

> **¿Dónde exactamente ganó Max Verstappen la última vuelta de Abu Dabi 2021 frente a Lewis Hamilton?**

![Telemetría de Abu Dabi 2021](outputs/abu_dhabi_2021_telemetry.png)

![Mapa de dominio en pista](outputs/abu_dhabi_2021_track_dominance.png)

<p align="center">
  <img src="outputs/abu_dhabi_2021_reel_9x16.png" alt="Tarjeta vertical 9:16 de Abu Dabi 2021" width="360">
</p>

### Respuesta corta

Verstappen ganó la vuelta **en dos momentos distintos**:

1. **La posición en pista, en la salida de la curva 5.** Hamilton empezó la vuelta 58 con **0,456 s** de ventaja. Verstappen lo alcanzó en la frenada de la curva 5 y **pasó a liderar a los 1.466 m**, justo a la salida de la curva 5.
2. **El tiempo de vuelta, en el sector 3.** Hamilton recuperó terreno en la recta trasera y los dos llegaron **igualados al final del sector 2 (0,000 s)**. Desde ahí, Verstappen se escapó: ganó **2,256 s en el sector 3**, el **83,2 %** de los **2,712 s** de diferencia total de la vuelta, y cruzó la meta **2,256 s** antes que Hamilton.

### Datos del duelo (vuelta 58, carrera)

| Dato | VER · Max Verstappen | HAM · Lewis Hamilton |
|---|---|---|
| Tiempo de vuelta | **1:26.618** | **1:29.330** |
| Sector 1 | 17,476 s | 17,662 s |
| Sector 2 | 38,455 s | 38,725 s |
| Sector 3 | 30,687 s | 32,943 s |
| Neumático | Blando, vida 8 vueltas (usado) | Duro, vida 45 vueltas (usado) |
| Velocidad máxima | 308 km/h (a 1.266 m) | 319 km/h (a 2.407 m, recta trasera) |
| Trampa de velocidad meta | 222 km/h | 156 km/h |
| Trampa intermedia 1 / 2 | 301 / 305 km/h | 289 / 308 km/h |
| Trampa de velocidad (speed trap) | 304 km/h | 318 km/h |
| Posición al final de la vuelta | 1 | 2 |

Diferencias VER − HAM: vuelta **−2,712 s** · S1 **−0,186 s** · S2 **−0,270 s** · S3 **−2,256 s**.

Diferencia en pista (cronómetro de sesión): inicio **+0,456 s** (HAM delante) · final S1 **+0,270 s** · final S2 **0,000 s** (igualados) · meta **−2,256 s** (VER delante).

### Hallazgos detallados

- **Curva 5 (ápice a 1.419 m).** Velocidad mínima: VER **75,4 km/h**, HAM **67,2 km/h**. En la salida VER ganó **0,579 s** entre los 1.430 m y los 1.715 m, y pasó a liderar a los **1.466 m**.
- **Defensa en la recta trasera.** Tras la curva 5, VER llegó a ir **0,338 s** delante (a 1.715 m). HAM fue más rápido en la recta (máxima de **319 km/h** frente a **308 km/h** de VER) y recortó hasta **0,078 s** (a 2.528 m), frenando más tarde para la curva 6 (HAM a 2.481 m, VER a 2.469 m). VER aguantó delante.
- **Curvas 6 a 8 y recta hacia la curva 9.** El mayor tramo a favor de HAM fue de **0,365 s**, entre los 2.642 m y los 3.512 m. El gap alineado marca a HAM delante por un máximo de **0,065 s** hacia el final del sector 2, mientras que los cronometrajes oficiales de sector dan a los dos coches pasando el final del sector 2 en el mismo instante (0,000 s). En la práctica iban igualados.
- **Sector 3, desde la curva 9.** El mayor tramo a favor de VER fue de **2,321 s**, entre los 3.512 m y la meta (5.220 m). En la curva 9 la velocidad mínima fue VER **165,0 km/h** frente a HAM **144,0 km/h**.
- **Última curva.** HAM levantó el acelerador (0 %) desde unos 5.160 m hasta la meta; VER llegó a fondo. Por eso la trampa de meta marca 156 km/h para HAM y 222 km/h para VER.
- **Mini-sectores.** Dividiendo la vuelta en 30 mini-sectores, VER ganó tiempo en **21** y HAM en **9**.
- **DRS.** Ninguno de los dos abrió el DRS en esta vuelta (todos los registros del canal DRS están en 1 = cerrado), coherente con la relanzada tras el coche de seguridad.
- **Neumáticos.** VER montaba blandos con vida 8 (FastF1 los marca como usados, FreshTyre = False); HAM seguía con duros de vida 45. La diferencia de vida es de 37 vueltas.

#### Velocidades mínimas por curva (km/h)

| Curva | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| VER | 140,2 | 206,9 | 265,2 | 275,0 | 75,4 | 62,2 | 74,1 | 192,1 | 165,0 | 234,5 | 204,2 | 103,2 | 136,1 | 147,2 | 229,1 | 128,2 |
| HAM | 148,0 | 205,2 | 260,2 | 273,0 | 67,2 | 63,1 | 73,4 | 191,5 | 144,0 | 221,7 | 208,1 | 99,2 | 123,7 | 138,0 | 225,6 | 120,0 |

### Metodología

1. **Carga.** Se usa la sesión de FastF1 con caché local en la carpeta de caché, con telemetría y vueltas incluidas.
2. **Vuelta.** Se selecciona la vuelta indicada de cada piloto.
3. **Alineación.** Las dos vueltas se alinean por RelativeDistance (fracción de vuelta, de 0 a 1). Así el delta final coincide exactamente con la diferencia oficial de tiempos de vuelta, aunque cada coche recorra una distancia integrada ligeramente distinta. El eje en metros usa la distancia del piloto 1. Los canales del coche (velocidad, acelerador, freno, marcha, DRS) se llevan a RelativeDistance a través del tiempo de sesión.
4. **Delta.** delta = t_driver1 − t_driver2 en el mismo punto. Negativo significa que driver1 ha sido más rápido hasta ahí.
5. **Gap en pista.** gap = reloj_driver1 − reloj_driver2 al pasar por el mismo punto. Positivo significa que driver1 va detrás. Los gaps de inicio, final de sector y meta salen de los tiempos oficiales de cronometraje.
6. **Cambios de delta.** Se detectan los máximos y mínimos locales del delta (prominencia 0,04 s) y se mide cuánto ganó cada piloto entre ellos.
7. **Curvas.** Las posiciones de curva vienen de la información de circuito de FastF1; la velocidad mínima de cada curva se busca entre los puntos medios con las curvas vecinas.
8. **Dominio.** La vuelta se divide en 30 mini-sectores y cada uno se colorea según quién ganó tiempo allí.
9. **Comprobación física.** Además se proyectan las posiciones X/Y de ambos coches sobre la trazada para confirmar el momento del adelantamiento en la curva 5.

### Resultados generados

| Archivo | Contenido |
|---|---|
| outputs/abu_dhabi_2021_telemetry.png | Gráfico 16:9 (1920×1080) con velocidad, delta, acelerador, freno y marcha frente a la distancia, con los momentos clave anotados. |
| outputs/abu_dhabi_2021_track_dominance.png | Mapa de Yas Marina coloreado por mini-sector según quién ganó tiempo, con salida/meta, el punto del adelantamiento y un panel de resumen. |
| outputs/abu_dhabi_2021_reel_9x16.png | Tarjeta vertical 1080×1920 para @boxboxcuriosos con la pregunta, el mapa de dominio, la comparación de velocidad y 3 claves. |
| outputs/abu_dhabi_2021_lap58.json | JSON ligero con metadatos, métricas de resumen, mini-sectores, curvas y telemetría reducida a 400 puntos, pensado para integrarse después en Box Box Play. |

Colores: VER #3671C6, HAM #27F4D2. Para otros pilotos se usa el color oficial de su equipo.

## 🚀 Cómo ejecutarlo

Requiere Python 3.11 o superior. Proyecto probado con Python 3.13.

```bash
git clone https://github.com/Kromilla/f1-telemetry-lab.git
cd f1-telemetry-lab
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Reproducir el Machine Learning

El dataset limpio ya está incluido, así que se puede empezar directamente por el entrenamiento:

```bash
# Opcional: volver a descargar y limpiar las 8 carreras
python src/build_dataset.py

# Entrenar y comparar los modelos (unos 20 minutos)
python src/train_models.py

# Generar los tres dashboards
python src/visualize_models.py
```

Para usar otras carreras:

```bash
python src/build_dataset.py --races 2023:Spain 2023:Italy 2024:Bahrain 2024:Austria 2024:Italy
```

`python src/train_models.py --n-iter 8` controla cuántas combinaciones de hiperparámetros se prueban (8 por defecto).

### Usar los modelos guardados

```python
import joblib
import pandas as pd

df = pd.read_csv("data/f1_race_laps.csv")
df["fresh_tyre"] = df["fresh_tyre"].astype(int)

lap = joblib.load("models/lap_time_model.joblib")
pit = joblib.load("models/pit_window_model.joblib")

muestra = df.head(5)
print(lap["pipeline"].predict(muestra[lap["features_num"] + lap["features_cat"]]))
print(pit["pipeline"].predict_proba(muestra[pit["features_num"] + pit["features_cat"]])[:, 1])
```

### Analizar un duelo

```bash
# Caso de estudio: Abu Dabi 2021, vuelta 58, VER vs HAM
python src/analyze_duel.py --year 2021 --gp "Abu Dhabi" --session R --lap 58 --driver1 VER --driver2 HAM

# Cualquier otra carrera
python src/analyze_duel.py --year 2021 --gp Bahrain --session R --lap 56 --driver1 VER --driver2 HAM
```

Opciones: `--year`, `--gp` (nombre o número de ronda), `--session` (`R`, `Q`, `S`, `SQ`, `FP1`, `FP2`, `FP3`), `--lap`, `--driver1`, `--driver2`, `--output-dir`, `--no-reel`.

Los archivos se nombran a partir del evento: `<gp>_<año>_telemetry.png`, `<gp>_<año>_track_dominance.png`, `<gp>_<año>_reel_9x16.png` y `<gp>_<año>_lap<N>.json`.

## 🗂️ Estructura del proyecto

```text
f1-telemetry-lab/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── analyze_duel.py       # Comparación de telemetría entre dos pilotos
│   ├── reel_card.py          # Tarjeta vertical 9:16
│   ├── build_dataset.py      # Descarga y limpieza de vueltas
│   ├── train_models.py       # Entrenamiento y validación de modelos
│   └── visualize_models.py   # Dashboards de los modelos
├── data/
│   ├── f1_race_laps.csv      # Dataset limpio
│   └── dataset_summary.json  # Resumen y filtros por carrera
├── models/
│   ├── lap_time_model.joblib
│   ├── pit_window_model.joblib
│   ├── metrics.json          # Métricas de todos los modelos
│   └── oof_predictions.csv   # Predicciones out-of-fold de los ganadores
├── outputs/                  # Gráficas PNG y resultados JSON/CSV
├── site/                     # Dashboard web estático (HTML/CSS/JS, i18n ES/EN/PT)
├── vercel.json               # Publicación del dashboard en Vercel
├── .vercelignore
└── fastf1_cache/             # Caché local de FastF1 (no se versiona)
```

## Notas

- Fuente: datos oficiales de cronometraje de Fórmula 1 a través de [FastF1](https://docs.fastf1.dev/). Proyecto independiente, sin afiliación con Formula 1.
- La telemetría de posición y de coche se publica a unos pocos Hz; las distancias de los eventos (por ejemplo, el cambio de liderato a 1.466 m) salen de interpolar esas muestras.
- El gap alineado por fracción de vuelta puede diferir unas centésimas de los cronometrajes oficiales de sector cuando los coches siguen trazadas distintas; por eso los gaps de inicio, sectores y meta se toman de los tiempos oficiales.

---

**Carlos Alfredo Ibañez Ortiz y Adriana Olivares**
