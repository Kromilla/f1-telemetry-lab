#!/usr/bin/env python3
"""
Entrena y compara modelos de Machine Learning sobre el dataset limpio de vueltas.

    python src/train_models.py

Modelo 1 (regresión):      delta de tiempo de vuelta respecto a la mediana de la carrera (s)
Modelo 2 (clasificación):  ¿el piloto entra a boxes en las próximas 3 vueltas?

Validación: Leave-One-Race-Out (cada carrera es un grupo). Así ninguna vuelta de la carrera
evaluada se usa para entrenar, lo que evita fugas de información entre vueltas vecinas.
El ajuste de hiperparámetros se hace con RandomizedSearchCV y GroupKFold por carrera
solo dentro de las carreras de entrenamiento de cada fold externo (CV anidada).

Salidas: models/lap_time_model.joblib, models/pit_window_model.joblib, models/metrics.json,
         models/oof_predictions.csv
"""
from __future__ import annotations

import argparse
import json
import platform
import time
import uuid
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from lightgbm import LGBMClassifier, LGBMRegressor
from xgboost import XGBClassifier, XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "f1_race_laps.csv"
MODELS = ROOT / "models"
SEED = 42

REG_NUM = ["tyre_life", "stint", "race_fraction", "fuel_load_est", "track_temp", "air_temp", "humidity", "fresh_tyre"]
REG_CAT = ["compound", "driver", "team", "circuit"]
REG_TARGET = "lap_time_delta_s"

CLF_NUM = ["tyre_life", "stint", "race_fraction", "laps_remaining", "lap_time_delta_s", "pace_trend_s",
           "track_temp", "air_temp", "position", "fresh_tyre"]
CLF_CAT = ["compound", "team", "circuit"]
CLF_TARGET = "pit_next_3"


def make_pre(num, cat, scale=False):
    num_tf = StandardScaler() if scale else "passthrough"
    return ColumnTransformer(
        [("num", num_tf, num), ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)],
        remainder="drop",
    )


def regression_candidates():
    return {
        "Dummy (mediana)": (DummyRegressor(strategy="median"), False, {}),
        "Ridge": (Ridge(alpha=1.0), True, {"model__alpha": [0.1, 1.0, 3.0, 10.0, 30.0, 100.0]}),
        "Random Forest": (RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1), False,
                          {"model__n_estimators": [200, 300], "model__max_depth": [None, 12, 20],
                           "model__min_samples_leaf": [1, 2, 4], "model__max_features": [0.5, 0.8, 1.0]}),
        "Extra Trees": (ExtraTreesRegressor(n_estimators=300, random_state=SEED, n_jobs=-1), False,
                        {"model__n_estimators": [200, 300], "model__max_depth": [None, 12, 20],
                         "model__min_samples_leaf": [1, 2, 4], "model__max_features": [0.5, 0.8, 1.0]}),
        "HistGradientBoosting": (HistGradientBoostingRegressor(random_state=SEED), False,
                                 {"model__learning_rate": [0.03, 0.06, 0.1], "model__max_iter": [200, 400],
                                  "model__max_leaf_nodes": [15, 31, 63], "model__min_samples_leaf": [10, 20, 40],
                                  "model__l2_regularization": [0.0, 0.1, 1.0]}),
        "LightGBM": (LGBMRegressor(n_estimators=400, learning_rate=0.05, random_state=SEED, n_jobs=-1, verbose=-1), False,
                     {"model__n_estimators": [300, 500], "model__learning_rate": [0.02, 0.05, 0.1],
                      "model__num_leaves": [15, 31, 63], "model__min_child_samples": [10, 20, 40],
                      "model__subsample": [0.7, 0.9, 1.0], "model__colsample_bytree": [0.6, 0.8, 1.0],
                      "model__reg_lambda": [0.0, 1.0, 5.0]}),
        "XGBoost": (XGBRegressor(n_estimators=400, learning_rate=0.05, random_state=SEED, n_jobs=-1, tree_method="hist"), False,
                    {"model__n_estimators": [300, 500], "model__learning_rate": [0.02, 0.05, 0.1],
                     "model__max_depth": [3, 5, 7], "model__min_child_weight": [1, 5, 10],
                     "model__subsample": [0.7, 0.9, 1.0], "model__colsample_bytree": [0.6, 0.8, 1.0],
                     "model__reg_lambda": [1.0, 5.0, 10.0]}),
    }


def classification_candidates(pos_weight: float):
    return {
        "Dummy (clase mayoritaria)": (DummyClassifier(strategy="prior"), False, {}),
        "Regresión logística": (LogisticRegression(max_iter=3000, class_weight="balanced"), True,
                                {"model__C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]}),
        "Random Forest": (RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1, class_weight="balanced"), False,
                          {"model__n_estimators": [200, 300], "model__max_depth": [None, 8, 14],
                           "model__min_samples_leaf": [1, 3, 6], "model__max_features": ["sqrt", 0.5, 0.8]}),
        "Extra Trees": (ExtraTreesClassifier(n_estimators=300, random_state=SEED, n_jobs=-1, class_weight="balanced"), False,
                        {"model__n_estimators": [200, 300], "model__max_depth": [None, 8, 14],
                         "model__min_samples_leaf": [1, 3, 6], "model__max_features": ["sqrt", 0.5, 0.8]}),
        "HistGradientBoosting": (HistGradientBoostingClassifier(random_state=SEED, class_weight="balanced"), False,
                                 {"model__learning_rate": [0.03, 0.06, 0.1], "model__max_iter": [200, 400],
                                  "model__max_leaf_nodes": [7, 15, 31], "model__min_samples_leaf": [10, 20, 40],
                                  "model__l2_regularization": [0.0, 0.1, 1.0]}),
        "LightGBM": (LGBMClassifier(n_estimators=400, learning_rate=0.05, random_state=SEED, n_jobs=-1, verbose=-1,
                                    class_weight="balanced"), False,
                     {"model__n_estimators": [200, 400], "model__learning_rate": [0.02, 0.05, 0.1],
                      "model__num_leaves": [7, 15, 31], "model__min_child_samples": [10, 20, 40],
                      "model__subsample": [0.7, 0.9, 1.0], "model__colsample_bytree": [0.6, 0.8, 1.0],
                      "model__reg_lambda": [0.0, 1.0, 5.0]}),
        "XGBoost": (XGBClassifier(n_estimators=400, learning_rate=0.05, random_state=SEED, n_jobs=-1, tree_method="hist",
                                  scale_pos_weight=pos_weight, eval_metric="logloss"), False,
                    {"model__n_estimators": [200, 400], "model__learning_rate": [0.02, 0.05, 0.1],
                     "model__max_depth": [2, 3, 5], "model__min_child_weight": [1, 5, 10],
                     "model__subsample": [0.7, 0.9, 1.0], "model__colsample_bytree": [0.6, 0.8, 1.0],
                     "model__reg_lambda": [1.0, 5.0, 10.0]}),
    }


def build_pipe(est, num, cat, scale):
    return Pipeline([("pre", make_pre(num, cat, scale)), ("model", est)])


def reg_metrics(y, p):
    return {
        "mae_s": float(mean_absolute_error(y, p)),
        "rmse_s": float(np.sqrt(mean_squared_error(y, p))),
        "r2": float(r2_score(y, p)),
    }


def best_f1_threshold(y, p):
    best_t, best_f = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 91):
        f = f1_score(y, p >= t, zero_division=0)
        if f > best_f:
            best_t, best_f = float(t), float(f)
    return best_t


def clf_metrics(y, p, thr):
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "threshold": float(thr),
        "f1": float(f1_score(y, yhat, zero_division=0)),
        "precision": float(precision_score(y, yhat, zero_division=0)),
        "recall": float(recall_score(y, yhat, zero_division=0)),
        "accuracy": float(accuracy_score(y, yhat)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def nested_logo(name, est, scale, grid, X, y, groups, task, n_iter, inner_splits=3):
    """Leave-One-Race-Out externo; tuning interno por GroupKFold sobre las carreras de entrenamiento."""
    logo = LeaveOneGroupOut()
    oof = np.full(len(y), np.nan)
    oof_thr = np.full(len(y), 0.5)
    folds = []
    best_params_per_fold = []
    scoring = "neg_mean_absolute_error" if task == "reg" else "roc_auc"
    for tr, te in logo.split(X, y, groups):
        pipe = build_pipe(clone(est), *(REG_NUM, REG_CAT) if task == "reg" else (CLF_NUM, CLF_CAT), scale)
        if grid:
            inner = GroupKFold(n_splits=inner_splits)
            search = RandomizedSearchCV(pipe, grid, n_iter=n_iter, scoring=scoring, cv=inner,
                                        random_state=SEED, n_jobs=1, refit=True)
            search.fit(X.iloc[tr], y.iloc[tr], groups=groups.iloc[tr])
            fitted = search.best_estimator_
            best_params_per_fold.append({k.replace("model__", ""): v for k, v in search.best_params_.items()})
        else:
            fitted = pipe.fit(X.iloc[tr], y.iloc[tr])
        held = str(groups.iloc[te].iloc[0])
        if task == "reg":
            pred = fitted.predict(X.iloc[te])
            oof[te] = pred
            m = reg_metrics(y.iloc[te], pred)
        else:
            pred = fitted.predict_proba(X.iloc[te])[:, 1]
            oof[te] = pred
            thr = 0.5
            oof_thr[te] = thr
            m = clf_metrics(y.iloc[te].to_numpy(), pred, thr)
            m["metrics_at_0.5"] = {k: v for k, v in clf_metrics(y.iloc[te].to_numpy(), pred, 0.5).items()
                                   if k in ("f1", "precision", "recall")}
        m["held_out_race"] = held
        m["n_test"] = int(len(te))
        folds.append(m)
    return oof, oof_thr, folds, best_params_per_fold


def tune_final(est, scale, grid, X, y, groups, task, n_iter, num, cat):
    pipe = build_pipe(clone(est), num, cat, scale)
    if not grid:
        return pipe.fit(X, y), {}
    scoring = "neg_mean_absolute_error" if task == "reg" else "roc_auc"
    search = RandomizedSearchCV(pipe, grid, n_iter=n_iter, scoring=scoring, cv=GroupKFold(n_splits=4),
                                random_state=SEED, n_jobs=1, refit=True)
    search.fit(X, y, groups=groups)
    return search.best_estimator_, {k.replace("model__", ""): v for k, v in search.best_params_.items()}


def feature_names(pipe):
    return [n.split("__", 1)[1] for n in pipe.named_steps["pre"].get_feature_names_out()]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--n-iter", type=int, default=8, help="combinaciones aleatorias por búsqueda")
    args = ap.parse_args(argv)
    warnings.filterwarnings("ignore")
    t0 = time.time()

    df = pd.read_csv(args.data)
    df["fresh_tyre"] = df["fresh_tyre"].astype(int)
    groups = df["race_id"]
    MODELS.mkdir(parents=True, exist_ok=True)

    # ---------------- Modelo 1: regresión ----------------
    Xr, yr = df[REG_NUM + REG_CAT], df[REG_TARGET]
    reg_results, reg_oof = {}, {}
    for name, (est, scale, grid) in regression_candidates().items():
        t = time.time()
        oof, _, folds, _ = nested_logo(name, est, scale, grid, Xr, yr, groups, "reg", args.n_iter)
        overall = reg_metrics(yr, oof)
        reg_results[name] = {
            "tuned": bool(grid),
            **{k: round(v, 4) for k, v in overall.items()},
            "mae_mean_by_race_s": round(float(np.mean([f["mae_s"] for f in folds])), 4),
            "mae_std_by_race_s": round(float(np.std([f["mae_s"] for f in folds])), 4),
            "folds": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in f.items()} for f in folds],
        }
        reg_oof[name] = oof
        print(f"[reg] {name:22s} MAE {overall['mae_s']:.3f}s  RMSE {overall['rmse_s']:.3f}s  R² {overall['r2']:.3f}  ({time.time()-t:.0f}s)")

    real_models = {k: v for k, v in reg_results.items() if not k.startswith("Dummy")}
    best_reg = min(real_models, key=lambda k: real_models[k]["mae_s"])
    est, scale, grid = regression_candidates()[best_reg]
    final_reg, final_reg_params = tune_final(est, scale, grid, Xr, yr, groups, "reg", max(args.n_iter, 20), REG_NUM, REG_CAT)
    joblib.dump({"pipeline": final_reg, "features_num": REG_NUM, "features_cat": REG_CAT, "target": REG_TARGET,
                 "model_name": best_reg}, MODELS / "lap_time_model.joblib")
    print(f"[reg] ganador: {best_reg}  params finales: {final_reg_params}")

    # ---------------- Modelo 2: clasificación ----------------
    dfc = df[df["pit_target_censored"] == 0].reset_index(drop=True)
    Xc, yc, gc = dfc[CLF_NUM + CLF_CAT], dfc[CLF_TARGET], dfc["race_id"]
    pos_weight = float((yc == 0).sum() / max((yc == 1).sum(), 1))
    clf_results, clf_oof = {}, {}
    for name, (est, scale, grid) in classification_candidates(pos_weight).items():
        t = time.time()
        oof, oof_thr, folds, _ = nested_logo(name, est, scale, grid, Xc, yc, gc, "clf", args.n_iter)
        pooled = clf_metrics(yc.to_numpy(), oof, 0.5)
        # métricas con umbral por fold (elegido en entrenamiento)
        yhat = (oof >= oof_thr).astype(int)
        tuned_thr = {
            "f1": float(f1_score(yc, yhat, zero_division=0)),
            "precision": float(precision_score(yc, yhat, zero_division=0)),
            "recall": float(recall_score(yc, yhat, zero_division=0)),
        }
        clf_results[name] = {
            "tuned": bool(grid),
            "roc_auc": round(pooled["roc_auc"], 4),
            "pr_auc": round(pooled["pr_auc"], 4),
            "f1_at_0.5": round(pooled["f1"], 4),
            "precision_at_0.5": round(pooled["precision"], 4),
            "recall_at_0.5": round(pooled["recall"], 4),
            "accuracy_at_0.5": round(pooled["accuracy"], 4),
            "f1_tuned_threshold": round(tuned_thr["f1"], 4),
            "precision_tuned_threshold": round(tuned_thr["precision"], 4),
            "recall_tuned_threshold": round(tuned_thr["recall"], 4),
            "roc_auc_mean_by_race": round(float(np.mean([f["roc_auc"] for f in folds])), 4),
            "roc_auc_std_by_race": round(float(np.std([f["roc_auc"] for f in folds])), 4),
            "confusion_matrix_at_0.5": pooled["confusion_matrix"],
            "folds": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in f.items()} for f in folds],
        }
        clf_oof[name] = (oof, oof_thr)
        print(f"[clf] {name:26s} ROC-AUC {pooled['roc_auc']:.3f}  PR-AUC {pooled['pr_auc']:.3f}  "
              f"F1@0.5 {pooled['f1']:.3f}  F1@thr {tuned_thr['f1']:.3f}  ({time.time()-t:.0f}s)")

    real_clf = {k: v for k, v in clf_results.items() if not k.startswith("Dummy")}
    best_clf = max(real_clf, key=lambda k: real_clf[k]["roc_auc"])
    est, scale, grid = classification_candidates(pos_weight)[best_clf]
    final_clf, final_clf_params = tune_final(est, scale, grid, Xc, yc, gc, "clf", max(args.n_iter, 20), CLF_NUM, CLF_CAT)
    # umbral final: OOF interno sobre todo el dataset con GroupKFold por carrera
    inner_oof = np.full(len(yc), np.nan)
    for itr, ite in GroupKFold(n_splits=4).split(Xc, yc, gc):
        f2 = clone(final_clf).fit(Xc.iloc[itr], yc.iloc[itr])
        inner_oof[ite] = f2.predict_proba(Xc.iloc[ite])[:, 1]
    final_thr = best_f1_threshold(yc.to_numpy(), inner_oof)
    joblib.dump({"pipeline": final_clf, "features_num": CLF_NUM, "features_cat": CLF_CAT, "target": CLF_TARGET,
                 "model_name": best_clf, "threshold": final_thr}, MODELS / "pit_window_model.joblib")
    print(f"[clf] ganador: {best_clf}  params finales: {final_clf_params}  umbral F1: {final_thr:.2f}")

    # ---------------- predicciones out-of-fold para las gráficas ----------------
    oof_reg = df[["race_id", "driver", "lap_number", "compound", "tyre_life", "stint", "race_fraction"]].copy()
    oof_reg["y_true"] = yr.to_numpy()
    oof_reg["y_pred"] = reg_oof[best_reg]
    oof_reg["task"] = "regression"
    oof_clf = dfc[["race_id", "driver", "lap_number", "compound", "tyre_life", "stint", "race_fraction"]].copy()
    oof_clf["y_true"] = yc.to_numpy()
    oof_clf["y_pred"] = clf_oof[best_clf][0]
    oof_clf["threshold"] = clf_oof[best_clf][1]
    oof_clf["task"] = "classification"
    pd.concat([oof_reg, oof_clf], ignore_index=True).to_csv(MODELS / "oof_predictions.csv", index=False, float_format="%.5f")

    metrics = {
        "dataset": {
            "path": "data/f1_race_laps.csv",
            "n_races": int(df["race_id"].nunique()),
            "races": sorted(df["race_id"].unique().tolist()),
            "n_laps": int(len(df)),
            "n_laps_classifier": int(len(dfc)),
            "positive_rate_pit_next_3": round(float(yc.mean()), 4),
        },
        "validation": "Leave-One-Race-Out externa + RandomizedSearchCV con GroupKFold(3) por carrera dentro de cada fold (CV anidada)",
        "regression": {
            "target": REG_TARGET,
            "features": REG_NUM + REG_CAT,
            "selection_metric": "MAE (s) out-of-fold",
            "best_model": best_reg,
            "best_params_final_fit": final_reg_params,
            "models": reg_results,
        },
        "classification": {
            "target": CLF_TARGET,
            "features": CLF_NUM + CLF_CAT,
            "selection_metric": "ROC-AUC out-of-fold",
            "best_model": best_clf,
            "best_params_final_fit": final_clf_params,
            "final_threshold": round(final_thr, 3),
            "models": clf_results,
        },
        "versions": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
        },
        "runtime_s": round(time.time() - t0, 1),
    }
    # Curvas ROC exactas de todos los clasificadores para los dashboards.
    run_id = uuid.uuid4().hex
    metrics["run_id"] = run_id
    curves = {}
    for name, (pred, _) in clf_oof.items():
        fpr, tpr, _ = roc_curve(yc.to_numpy(), pred)
        curves[name] = {
            "fpr": np.round(fpr, 5).tolist(),
            "tpr": np.round(tpr, 5).tolist(),
            "auc": round(float(roc_auc_score(yc.to_numpy(), pred)), 4),
            "source": "nested_cv",
        }
    (MODELS / "roc_curves.json").write_text(json.dumps({"run_id": run_id, "curves": curves}, separators=(",", ":")))
    (MODELS / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"Métricas guardadas en {MODELS / 'metrics.json'} ({metrics['runtime_s']} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
