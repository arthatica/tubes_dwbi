#!/usr/bin/env python3
"""
Industry-Standard ML Optimization Pipeline for Hotel Booking Cancellation Prediction.

Strict Anti-Data-Leakage Protocol:
  - Train (2015-07-01 to 2016-12-31): 78,054 rows
      * TimeSeriesSplit(n_splits=4) sorted by arrival_date for hyperparameter tuning
      * Train-Core (2015-07-01 to 2016-09-30) + Temporal Val (2016-10-01 to 2016-12-31)
        for probability calibration and threshold selection
  - Locked Test Set (2017-01-01 to 2017-08-31): 40,509 rows
      * NEVER touched during tuning, calibration, or threshold selection
      * Evaluated strictly at the end for honest generalization metrics

Steps Logged:
  0. Baseline reproduction (XGBoost At-Booking Full, scale_pos_weight, t=0.50)
  1. Domain Feature Engineering (anti-leakage, derived strictly from at-booking inputs)
  2. Temporal CV Hyperparameter Tuning (XGBoost + LightGBM) & Soft-Voting Ensemble
  3. Probability Calibration (Natural prior vs scale_pos_weight vs Sigmoid/Isotonic)
     measured via Brier Score, Log-Loss, and Expected Calibration Error (ECE)
  4. Cost-Sensitive Threshold Optimization (F1 & F1.5 tuned on Temporal Val only)
  5. Exact TreeSHAP Explainability (native XGBoost pred_contribs=True)
"""

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

from features import DomainFeatureAdder, ENGINEERED_NUM

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "raw"
DOCS = ROOT / "docs"
MINING = ROOT / "mining"

MONTH_MAP = {
    "January": 1, "February": 2, "March": 3, "April": 4,
    "May": 5, "June": 6, "July": 7, "August": 8,
    "September": 9, "October": 10, "November": 11, "December": 12,
}

INTERNAL_NUM = [
    "lead_time", "arrival_month_num", "arrival_date_week_number",
    "stays_in_weekend_nights", "stays_in_week_nights", "total_nights",
    "adults", "children", "babies", "total_guests",
    "is_repeated_guest", "previous_cancellations", "previous_bookings_not_canceled",
    "adr", "required_car_parking_spaces", "total_of_special_requests",
    "has_agent", "has_company",
]
INTERNAL_CAT = [
    "hotel", "meal", "market_segment", "distribution_channel",
    "reserved_room_type", "deposit_type", "customer_type", "region",
]
EXTERNAL_NUM = [
    "temp_max", "temp_min", "precipitation_sum", "sunshine_duration",
    "wind_speed_max", "is_rainy", "is_pt_holiday", "is_holiday_origin",
    "holiday_supported", "distance_to_pt_km", "is_domestic", "is_eurozone",
    "fx_supported", "fx_pct_change_30d",
]


def load_from_raw() -> pd.DataFrame:
    df = pd.read_csv(RAW / "hotel_bookings.csv", low_memory=False)
    df["raw_row_id"] = np.arange(1, len(df) + 1)
    df["children"] = pd.to_numeric(df["children"], errors="coerce").fillna(0).astype(int)
    df["country_clean"] = (
        df["country"].fillna("UNK").astype(str).str.strip()
        .replace({"NULL": "UNK", "CN": "CHN", "TMP": "TLS", "": "UNK"})
    )
    df["has_agent"] = (df["agent"].notna() & (df["agent"].astype(str).str.strip() != "NULL")).astype(int)
    df["has_company"] = (df["company"].notna() & (df["company"].astype(str).str.strip() != "NULL")).astype(int)
    df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    df["total_guests"] = df["adults"] + df["children"] + df["babies"]

    valid_mask = (
        (df["total_guests"] > 0)
        & (df["total_nights"] > 0)
        & (df["adr"] >= 0)
        & (df["adr"] <= 1000)
    )
    df = df.loc[valid_mask].copy()

    df["arrival_month_num"] = df["arrival_date_month"].map(MONTH_MAP)
    df["arrival_date"] = pd.to_datetime(
        dict(year=df["arrival_date_year"], month=df["arrival_month_num"], day=df["arrival_date_day_of_month"])
    )
    df["booking_date"] = df["arrival_date"] - pd.to_timedelta(df["lead_time"], unit="D")
    df["arrival_date_str"] = df["arrival_date"].dt.strftime("%Y-%m-%d")
    df["booking_date_str"] = df["booking_date"].dt.strftime("%Y-%m-%d")

    countries = pd.read_csv(RAW / "countries_dim.csv")
    countries["is_domestic"] = countries["is_domestic"].astype(str).str.lower().eq("true").astype(int)
    countries["is_eurozone"] = countries["is_eurozone"].astype(str).str.lower().eq("true").astype(int)
    countries = countries[["iso3", "iso2", "region", "currency_code", "distance_to_pt_km", "is_domestic", "is_eurozone"]]
    df = df.merge(countries, left_on="country_clean", right_on="iso3", how="left")
    df["region"] = df["region"].fillna("Unknown")
    df["is_domestic"] = df["is_domestic"].fillna(0).astype(int)
    df["is_eurozone"] = df["is_eurozone"].fillna(0).astype(int)

    weather = pd.read_csv(RAW / "weather_daily.csv")
    weather["is_rainy"] = weather["is_rainy"].astype(str).str.lower().eq("true").astype(int)
    weather = weather[
        ["weather_date", "hotel_type", "temp_max", "temp_min", "precipitation_sum", "sunshine_duration", "wind_speed_max", "is_rainy"]
    ]
    df = df.merge(weather, left_on=["arrival_date_str", "hotel"], right_on=["weather_date", "hotel_type"], how="left")

    holidays = pd.read_csv(RAW / "holidays_2015_2017.csv")
    supported_iso2 = set(holidays["country_iso2"].dropna().unique())
    pt_holiday_dates = set(holidays.loc[holidays["country_iso2"] == "PT", "holiday_date"].unique())
    origin_holiday_pairs = set(zip(holidays["holiday_date"], holidays["country_iso2"]))
    df["is_pt_holiday"] = df["arrival_date_str"].isin(pt_holiday_dates).astype(int)
    df["holiday_supported"] = df["iso2"].isin(supported_iso2).astype(int)
    df["is_holiday_origin"] = [
        1 if (d, c) in origin_holiday_pairs else 0
        for d, c in zip(df["arrival_date_str"], df["iso2"])
    ]

    fx = pd.read_csv(RAW / "fx_eur_daily.csv")
    fx_currencies = set(fx["target_currency"].unique())
    fx_sub = fx[["fx_date", "target_currency", "pct_change_30d"]].rename(columns={"pct_change_30d": "fx_pct_change_30d"})
    df = df.merge(fx_sub, left_on=["booking_date_str", "currency_code"], right_on=["fx_date", "target_currency"], how="left")
    df["fx_supported"] = ((df["is_eurozone"] == 1) | df["currency_code"].isin(fx_currencies)).astype(int)
    df.loc[df["is_eurozone"] == 1, "fx_pct_change_30d"] = 0.0
    df["fx_pct_change_30d"] = df["fx_pct_change_30d"].fillna(0.0)

    return df.sort_values("arrival_date").reset_index(drop=True)


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if mask.any():
            acc = float(y_true[mask].mean())
            conf = float(probs[mask].mean())
            ece += (mask.sum() / n) * abs(acc - conf)
    return round(float(ece), 4)


def full_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.50) -> dict[str, Any]:
    probs_clip = np.clip(probs, 1e-6, 1.0 - 1e-6)
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    return {
        "threshold": round(float(threshold), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "recall": round(float(recall_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds)), 4),
        "f1_score": round(float(f1_score(y_true, preds)), 4),
        "f1_5_score": round(float(fbeta_score(y_true, preds, beta=1.5)), 4),
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "brier_score": round(float(brier_score_loss(y_true, probs_clip)), 4),
        "log_loss": round(float(log_loss(y_true, probs_clip)), 4),
        "ece_10bins": expected_calibration_error(y_true, probs_clip, n_bins=10),
        "mean_pred_prob": round(float(probs_clip.mean()), 4),
        "actual_pos_rate": round(float(y_true.mean()), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def find_best_threshold(y_val: np.ndarray, probs_val: np.ndarray, beta: float = 1.0) -> tuple[float, float]:
    best_t, best_score = 0.50, -1.0
    for t in np.linspace(0.20, 0.75, 111):
        preds = (probs_val >= t).astype(int)
        score = fbeta_score(y_val, preds, beta=beta)
        if score > best_score:
            best_score = float(score)
            best_t = float(t)
    return round(best_t, 4), round(best_score, 4)


def make_prep(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ])


def compute_treeshap_summary(pipe: Pipeline, X_sample: pd.DataFrame, top_n: int = 15) -> list[dict[str, Any]]:
    """Compute exact TreeSHAP using native XGBoost pred_contribs=True."""
    X_feat = pipe.named_steps["feat"].transform(X_sample) if "feat" in pipe.named_steps else X_sample
    prep = pipe.named_steps["prep"]
    clf = pipe.named_steps["clf"]
    X_mat = prep.transform(X_feat)
    feat_names = list(prep.get_feature_names_out())

    dmat = xgb.DMatrix(X_mat, feature_names=feat_names)
    contribs = clf.get_booster().predict(dmat, pred_contribs=True)
    shap_vals = contribs[:, :-1]  # last column is bias term

    mean_abs = np.abs(shap_vals).mean(axis=0)
    total = float(mean_abs.sum()) or 1.0

    rows = []
    for i, name in enumerate(feat_names):
        col_vals = X_mat[:, i]
        if np.std(col_vals) > 1e-12 and np.std(shap_vals[:, i]) > 1e-12:
            corr = float(np.corrcoef(col_vals, shap_vals[:, i])[0, 1])
        else:
            corr = 0.0
        direction = "Menaikkan risiko batal" if corr > 0.05 else ("Menurunkan risiko batal" if corr < -0.05 else "Non-linear / campuran")
        rows.append({
            "feature": str(name),
            "mean_abs_shap": round(float(mean_abs[i]), 4),
            "share_pct": round(float(mean_abs[i] / total * 100.0), 2),
            "direction": direction,
            "corr_with_shap": round(corr, 3),
        })
    rows.sort(key=lambda r: r["mean_abs_shap"], reverse=True)
    return rows[:top_n]


def main() -> None:
    t0 = time.time()
    print("Loading and cleansing raw datasets...")
    df = load_from_raw()

    base_num = INTERNAL_NUM + EXTERNAL_NUM
    base_cat = INTERNAL_CAT
    base_cols = base_num + base_cat
    fe_num = base_num + ENGINEERED_NUM

    # Strict Temporal Splits
    split_test = pd.Timestamp("2017-01-01")
    split_val = pd.Timestamp("2016-10-01")

    df_train_all = df.loc[df["arrival_date"] < split_test].copy()
    df_test = df.loc[df["arrival_date"] >= split_test].copy()

    df_train_core = df_train_all.loc[df_train_all["arrival_date"] < split_val].copy()
    df_val = df_train_all.loc[df_train_all["arrival_date"] >= split_val].copy()

    X_train_all, y_train_all = df_train_all[base_cols], df_train_all["is_canceled"].values
    X_train_core, y_train_core = df_train_core[base_cols], df_train_core["is_canceled"].values
    X_val, y_val = df_val[base_cols], df_val["is_canceled"].values
    X_test, y_test = df_test[base_cols], df_test["is_canceled"].values

    spw_all = float((y_train_all == 0).sum() / max((y_train_all == 1).sum(), 1))
    print(
        f"Splits | Train-All: {len(df_train_all)} (Core: {len(df_train_core)}, Val Q4-2016: {len(df_val)}) | "
        f"Locked Test 2017: {len(df_test)} | spw={spw_all:.3f}"
    )

    results: dict[str, Any] = {
        "splits": {
            "total_valid_rows": int(len(df)),
            "train_all_rows": int(len(df_train_all)),
            "train_core_rows": int(len(df_train_core)),
            "val_q4_2016_rows": int(len(df_val)),
            "test_2017_rows": int(len(df_test)),
            "train_cancel_rate": round(float(y_train_all.mean()), 4),
            "val_cancel_rate": round(float(y_val.mean()), 4),
            "test_cancel_rate": round(float(y_test.mean()), 4),
        },
        "experiments": {},
    }

    # =========================================================================
    # EXP 0: BASELINE (Current Production XGBoost with scale_pos_weight, t=0.50)
    # =========================================================================
    print("\n--- Exp 0: Baseline XGBoost (40 features, scale_pos_weight, t=0.50) ---")
    pipe_base = Pipeline([
        ("prep", make_prep(base_num, base_cat)),
        ("clf", XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.08,
            subsample=0.85, colsample_bytree=0.85,
            scale_pos_weight=spw_all, eval_metric="logloss",
            n_jobs=-1, random_state=42,
        )),
    ])
    pipe_base.fit(X_train_all, y_train_all)
    probs_base = pipe_base.predict_proba(X_test)[:, 1]
    m_base = full_metrics(y_test, probs_base, threshold=0.50)
    results["experiments"]["0_baseline_xgb_spw"] = m_base
    print(f"Baseline  | AUC={m_base['roc_auc']} | PR-AUC={m_base['pr_auc']} | F1={m_base['f1_score']} | Rec={m_base['recall']} | Brier={m_base['brier_score']} | ECE={m_base['ece_10bins']} | MeanP={m_base['mean_pred_prob']}")

    # =========================================================================
    # EXP 1: + DOMAIN FEATURE ENGINEERING (49 features, same XGBoost config)
    # =========================================================================
    print("\n--- Exp 1: + Domain Feature Engineering (9 new at-booking features) ---")
    pipe_fe = Pipeline([
        ("feat", DomainFeatureAdder()),
        ("prep", make_prep(fe_num, base_cat)),
        ("clf", XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.08,
            subsample=0.85, colsample_bytree=0.85,
            scale_pos_weight=spw_all, eval_metric="logloss",
            n_jobs=-1, random_state=42,
        )),
    ])
    pipe_fe.fit(X_train_all, y_train_all)
    probs_fe = pipe_fe.predict_proba(X_test)[:, 1]
    m_fe = full_metrics(y_test, probs_fe, threshold=0.50)
    results["experiments"]["1_feature_engineering_xgb_spw"] = m_fe
    print(f"+ FE      | AUC={m_fe['roc_auc']} | PR-AUC={m_fe['pr_auc']} | F1={m_fe['f1_score']} | Rec={m_fe['recall']} | Brier={m_fe['brier_score']} | ECE={m_fe['ece_10bins']}")

    # =========================================================================
    # EXP 2A: TEMPORAL CV HYPERPARAMETER TUNING — XGBoost (Natural Prior, spw=1)
    # =========================================================================
    print("\n--- Exp 2A: TimeSeriesSplit(4) Tuning — XGBoost (Natural Prior, spw=1.0) ---")
    tscv = TimeSeriesSplit(n_splits=4)
    xgb_pipe_search = Pipeline([
        ("feat", DomainFeatureAdder()),
        ("prep", make_prep(fe_num, base_cat)),
        ("clf", XGBClassifier(
            eval_metric="logloss",
            scale_pos_weight=1.0,
            n_jobs=-1,
            random_state=42,
        )),
    ])
    xgb_param_dist = {
        "clf__n_estimators": [300, 450, 600],
        "clf__max_depth": [4, 5, 6, 7],
        "clf__min_child_weight": [3, 5, 10, 20],
        "clf__learning_rate": [0.03, 0.05, 0.07],
        "clf__subsample": [0.75, 0.85, 0.90],
        "clf__colsample_bytree": [0.65, 0.75, 0.85],
        "clf__reg_alpha": [0.0, 0.5, 2.0, 5.0],
        "clf__reg_lambda": [1.0, 3.0, 10.0],
        "clf__gamma": [0.0, 0.1, 0.5],
    }
    xgb_search = RandomizedSearchCV(
        xgb_pipe_search,
        param_distributions=xgb_param_dist,
        n_iter=18,
        scoring="roc_auc",
        cv=tscv,
        random_state=42,
        n_jobs=1,
        verbose=0,
    )
    xgb_search.fit(X_train_all, y_train_all)
    best_xgb_params = {k.replace("clf__", ""): v for k, v in xgb_search.best_params_.items()}
    print(f"Best XGBoost TimeSeriesSplit CV AUC: {xgb_search.best_score_:.4f} | Params: {best_xgb_params}")

    pipe_xgb_tuned = xgb_search.best_estimator_
    probs_xgb_tuned = pipe_xgb_tuned.predict_proba(X_test)[:, 1]
    m_xgb_tuned = full_metrics(y_test, probs_xgb_tuned, threshold=0.50)
    m_xgb_tuned["cv_roc_auc"] = round(float(xgb_search.best_score_), 4)
    m_xgb_tuned["best_params"] = best_xgb_params
    results["experiments"]["2a_tuned_xgb_natural_prior"] = m_xgb_tuned
    print(f"Tuned XGB | AUC={m_xgb_tuned['roc_auc']} | PR-AUC={m_xgb_tuned['pr_auc']} | F1={m_xgb_tuned['f1_score']} | Rec={m_xgb_tuned['recall']} | Brier={m_xgb_tuned['brier_score']} | ECE={m_xgb_tuned['ece_10bins']} | MeanP={m_xgb_tuned['mean_pred_prob']}")

    # =========================================================================
    # EXP 2B: TEMPORAL CV HYPERPARAMETER TUNING — LightGBM (Natural Prior)
    # =========================================================================
    print("\n--- Exp 2B: TimeSeriesSplit(4) Tuning — LightGBM (Natural Prior) ---")
    lgb_pipe_search = Pipeline([
        ("feat", DomainFeatureAdder()),
        ("prep", make_prep(fe_num, base_cat)),
        ("clf", LGBMClassifier(n_jobs=-1, random_state=42, verbose=-1)),
    ])
    lgb_param_dist = {
        "clf__n_estimators": [300, 450, 600],
        "clf__num_leaves": [31, 45, 63],
        "clf__min_child_samples": [20, 40, 80],
        "clf__learning_rate": [0.03, 0.05, 0.07],
        "clf__subsample": [0.75, 0.85, 0.90],
        "clf__colsample_bytree": [0.65, 0.75, 0.85],
        "clf__reg_alpha": [0.0, 0.5, 2.0, 5.0],
        "clf__reg_lambda": [1.0, 3.0, 10.0],
    }
    lgb_search = RandomizedSearchCV(
        lgb_pipe_search,
        param_distributions=lgb_param_dist,
        n_iter=15,
        scoring="roc_auc",
        cv=tscv,
        random_state=42,
        n_jobs=1,
        verbose=0,
    )
    lgb_search.fit(X_train_all, y_train_all)
    best_lgb_params = {k.replace("clf__", ""): v for k, v in lgb_search.best_params_.items()}
    print(f"Best LightGBM TimeSeriesSplit CV AUC: {lgb_search.best_score_:.4f} | Params: {best_lgb_params}")

    pipe_lgb_tuned = lgb_search.best_estimator_
    probs_lgb_tuned = pipe_lgb_tuned.predict_proba(X_test)[:, 1]
    m_lgb_tuned = full_metrics(y_test, probs_lgb_tuned, threshold=0.50)
    m_lgb_tuned["cv_roc_auc"] = round(float(lgb_search.best_score_), 4)
    m_lgb_tuned["best_params"] = best_lgb_params
    results["experiments"]["2b_tuned_lgbm_natural_prior"] = m_lgb_tuned
    print(f"Tuned LGB | AUC={m_lgb_tuned['roc_auc']} | PR-AUC={m_lgb_tuned['pr_auc']} | F1={m_lgb_tuned['f1_score']} | Rec={m_lgb_tuned['recall']} | Brier={m_lgb_tuned['brier_score']} | ECE={m_lgb_tuned['ece_10bins']}")

    # =========================================================================
    # EXP 2C: SOFT-VOTING ENSEMBLE (Tuned XGBoost + Tuned LightGBM)
    # =========================================================================
    probs_ens = 0.5 * probs_xgb_tuned + 0.5 * probs_lgb_tuned
    m_ens = full_metrics(y_test, probs_ens, threshold=0.50)
    results["experiments"]["2c_soft_voting_xgb_lgbm"] = m_ens
    print(f"Ensemble  | AUC={m_ens['roc_auc']} | PR-AUC={m_ens['pr_auc']} | F1={m_ens['f1_score']} | Rec={m_ens['recall']} | Brier={m_ens['brier_score']} | ECE={m_ens['ece_10bins']}")

    # =========================================================================
    # EXP 3: PROBABILITY CALIBRATION CHECK (Fit on Train-Core, Calibrate on Val Q4-2016)
    # =========================================================================
    print("\n--- Exp 3: Probability Calibration on Temporal Validation (Q4 2016) ---")
    pipe_xgb_core = Pipeline([
        ("feat", DomainFeatureAdder()),
        ("prep", make_prep(fe_num, base_cat)),
        ("clf", XGBClassifier(
            **best_xgb_params,
            eval_metric="logloss",
            scale_pos_weight=1.0,
            n_jobs=-1,
            random_state=42,
        )),
    ])
    pipe_xgb_core.fit(X_train_core, y_train_core)
    probs_val_raw = pipe_xgb_core.predict_proba(X_val)[:, 1]
    probs_test_core = pipe_xgb_core.predict_proba(X_test)[:, 1]

    # Sigmoid (Platt) calibration on Val
    platt = LogisticRegression(C=1e6)
    platt.fit(probs_val_raw.reshape(-1, 1), y_val)
    probs_test_platt = platt.predict_proba(probs_test_core.reshape(-1, 1))[:, 1]

    # Isotonic calibration on Val
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(probs_val_raw, y_val)
    probs_test_iso = iso.predict(probs_test_core)

    m_core_raw = full_metrics(y_test, probs_test_core, threshold=0.50)
    m_core_platt = full_metrics(y_test, probs_test_platt, threshold=0.50)
    m_core_iso = full_metrics(y_test, probs_test_iso, threshold=0.50)
    results["experiments"]["3a_val_check_uncalibrated_core"] = m_core_raw
    results["experiments"]["3b_val_check_platt_calibrated"] = m_core_platt
    results["experiments"]["3c_val_check_isotonic_calibrated"] = m_core_iso
    print(f"Core Raw  | AUC={m_core_raw['roc_auc']} | Brier={m_core_raw['brier_score']} | LogLoss={m_core_raw['log_loss']} | ECE={m_core_raw['ece_10bins']}")
    print(f"Platt Cal | AUC={m_core_platt['roc_auc']} | Brier={m_core_platt['brier_score']} | LogLoss={m_core_platt['log_loss']} | ECE={m_core_platt['ece_10bins']}")
    print(f"Iso Cal   | AUC={m_core_iso['roc_auc']} | Brier={m_core_iso['brier_score']} | LogLoss={m_core_iso['log_loss']} | ECE={m_core_iso['ece_10bins']}")

    # =========================================================================
    # EXP 4: COST-SENSITIVE THRESHOLD OPTIMIZATION (Tuned ONLY on Val Q4 2016)
    # =========================================================================
    print("\n--- Exp 4: Threshold Optimization on Temporal Val (Q4 2016) -> Evaluated on Test 2017 ---")
    t_f1_val, val_f1 = find_best_threshold(y_val, probs_val_raw, beta=1.0)
    t_f15_val, val_f15 = find_best_threshold(y_val, probs_val_raw, beta=1.5)
    print(f"Val Q4-2016 optimal thresholds | t_F1={t_f1_val} (Val F1={val_f1}) | t_F1.5={t_f15_val} (Val F1.5={val_f15})")

    m_tuned_tf1 = full_metrics(y_test, probs_xgb_tuned, threshold=t_f1_val)
    m_tuned_tf1["val_selected_score"] = val_f1
    m_tuned_tf15 = full_metrics(y_test, probs_xgb_tuned, threshold=t_f15_val)
    m_tuned_tf15["val_selected_score"] = val_f15

    results["experiments"]["4a_tuned_xgb_threshold_f1"] = m_tuned_tf1
    results["experiments"]["4b_tuned_xgb_threshold_f1_5"] = m_tuned_tf15
    print(f"Test @ t_F1={t_f1_val}   | F1={m_tuned_tf1['f1_score']} | Rec={m_tuned_tf1['recall']} | Prec={m_tuned_tf1['precision']} | Acc={m_tuned_tf1['accuracy']} | FN={m_tuned_tf1['confusion_matrix']['fn']}")
    print(f"Test @ t_F1.5={t_f15_val} | F1={m_tuned_tf15['f1_score']} | Rec={m_tuned_tf15['recall']} | Prec={m_tuned_tf15['precision']} | Acc={m_tuned_tf15['accuracy']} | FN={m_tuned_tf15['confusion_matrix']['fn']}")

    # =========================================================================
    # EXP 5: EXACT TREESHAP EXPLAINABILITY (Native XGBoost pred_contribs=True)
    # =========================================================================
    print("\n--- Exp 5: Computing Exact TreeSHAP on Test Set 2017 ---")
    shap_top15 = compute_treeshap_summary(pipe_xgb_tuned, X_test, top_n=15)
    results["shap_top_15"] = shap_top15
    for i, r in enumerate(shap_top15[:8], 1):
        print(f"  {i:2d}. {r['feature']:40s} | mean|SHAP|={r['mean_abs_shap']:.4f} ({r['share_pct']:5.2f}%) | {r['direction']}")

    # =========================================================================
    # EXPORT WINNING PRODUCTION MODEL (Tuned XGBoost Natural Prior + Domain FE)
    # =========================================================================
    # Save optimized model + updated metadata (single source of truth)
    opt_model_path = MINING / "model_xgb_at_booking.joblib"
    joblib.dump(pipe_xgb_tuned, opt_model_path)

    categories = {c: sorted(df[c].dropna().astype(str).unique().tolist()) for c in base_cat}
    defaults = {c: round(float(df[c].median()), 2) for c in EXTERNAL_NUM}

    meta = {
        "model_name": "XGBoost Classifier Optimized (At-Booking Full + Domain FE + Natural Prior)",
        "model_version": "2.0-optimized",
        "train_rows": int(len(df_train_all)),
        "test_rows": int(len(df_test)),
        "num_cols": base_num,
        "cat_cols": base_cat,
        "engineered_cols": ENGINEERED_NUM,
        "optimal_threshold_f1": t_f1_val,
        "optimal_threshold_f1_5": t_f15_val,
        "best_hyperparameters": best_xgb_params,
        "metrics_test_2017": {
            "roc_auc": m_tuned_tf1["roc_auc"],
            "pr_auc": m_tuned_tf1["pr_auc"],
            "recall": m_tuned_tf1["recall"],
            "precision": m_tuned_tf1["precision"],
            "f1_score": m_tuned_tf1["f1_score"],
            "accuracy": m_tuned_tf1["accuracy"],
            "brier_score": m_tuned_tf1["brier_score"],
            "log_loss": m_tuned_tf1["log_loss"],
            "ece_10bins": m_tuned_tf1["ece_10bins"],
            "threshold": t_f1_val,
            "confusion_matrix": m_tuned_tf1["confusion_matrix"],
        },
        "baseline_metrics_test_2017": {
            "roc_auc": m_base["roc_auc"],
            "pr_auc": m_base["pr_auc"],
            "recall": m_base["recall"],
            "precision": m_base["precision"],
            "f1_score": m_base["f1_score"],
            "accuracy": m_base["accuracy"],
            "brier_score": m_base["brier_score"],
            "log_loss": m_base["log_loss"],
            "ece_10bins": m_base["ece_10bins"],
            "threshold": 0.50,
            "confusion_matrix": m_base["confusion_matrix"],
        },
        "shap_top_15": shap_top15,
        "categories": categories,
        "external_medians": defaults,
    }
    (MINING / "model_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (DOCS / "ml_optimization_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.1f}s! Saved optimized model to {opt_model_path} and results to {DOCS / 'ml_optimization_results.json'}")


if __name__ == "__main__":
    main()
