#!/usr/bin/env python3
"""
Data Mining Pipeline for Hotel Booking Demand Cancellation Prediction.
Supports:
  - Strict anti-data-leakage (at-booking primary model + H-1 comparison)
  - Time-based split (Train: Jul 2015 - Dec 2016, Test: Jan 2017 - Aug 2017)
  - Ablation study (Internal HBD only vs Internal + External DW features)
  - Candidate models: Logistic Regression, Random Forest, XGBoost, LightGBM
  - Optional write-back to PostgreSQL dw.fact_booking (--write-db)
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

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

H1_NUM = ["booking_changes", "days_in_waiting_list", "room_changed"]
H1_CAT = ["assigned_room_type"]


def load_from_raw() -> pd.DataFrame:
    """Load and cleanse raw/hotel_bookings.csv and enrich with 4 raw supporting datasets."""
    df = pd.read_csv(RAW / "hotel_bookings.csv", low_memory=False)
    df["raw_row_id"] = np.arange(1, len(df) + 1)

    # Cleansing rules verified in EDA
    df["children"] = pd.to_numeric(df["children"], errors="coerce").fillna(0).astype(int)
    df["country_clean"] = (
        df["country"].fillna("UNK").astype(str).str.strip().replace({"NULL": "UNK", "CN": "CHN", "TMP": "TLS", "": "UNK"})
    )
    df["has_agent"] = (df["agent"].fillna("NULL").astype(str).str.strip() != "NULL").astype(int)
    df["has_company"] = (df["company"].fillna("NULL").astype(str).str.strip() != "NULL").astype(int)

    df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    df["total_guests"] = df["adults"] + df["children"] + df["babies"]
    df["room_changed"] = (df["reserved_room_type"] != df["assigned_room_type"]).astype(int)

    # Drop invalid records per EDA_REPORT.md
    valid_mask = (
        (df["total_guests"] > 0)
        & (df["total_nights"] > 0)
        & (df["adr"] >= 0)
        & (df["adr"] <= 1000)
    )
    df = df.loc[valid_mask].copy()

    # Dates
    df["arrival_month_num"] = df["arrival_date_month"].map(MONTH_MAP)
    df["arrival_date"] = pd.to_datetime(
        dict(year=df["arrival_date_year"], month=df["arrival_month_num"], day=df["arrival_date_day_of_month"])
    )
    df["booking_date"] = df["arrival_date"] - pd.to_timedelta(df["lead_time"], unit="D")
    df["arrival_date_str"] = df["arrival_date"].dt.strftime("%Y-%m-%d")
    df["booking_date_str"] = df["booking_date"].dt.strftime("%Y-%m-%d")

    # 1. Enrich with countries_dim.csv
    countries = pd.read_csv(RAW / "countries_dim.csv")
    countries["is_domestic"] = countries["is_domestic"].astype(str).str.lower().eq("true").astype(int)
    countries["is_eurozone"] = countries["is_eurozone"].astype(str).str.lower().eq("true").astype(int)
    countries = countries[["iso3", "iso2", "region", "currency_code", "distance_to_pt_km", "is_domestic", "is_eurozone"]]
    df = df.merge(countries, left_on="country_clean", right_on="iso3", how="left")
    df["region"] = df["region"].fillna("Unknown")
    df["is_domestic"] = df["is_domestic"].fillna(0).astype(int)
    df["is_eurozone"] = df["is_eurozone"].fillna(0).astype(int)

    # 2. Enrich with weather_daily.csv
    weather = pd.read_csv(RAW / "weather_daily.csv")
    weather["is_rainy"] = weather["is_rainy"].astype(str).str.lower().eq("true").astype(int)
    weather = weather[
        ["weather_date", "hotel_type", "temp_max", "temp_min", "precipitation_sum", "sunshine_duration", "wind_speed_max", "is_rainy"]
    ]
    df = df.merge(weather, left_on=["arrival_date_str", "hotel"], right_on=["weather_date", "hotel_type"], how="left")

    # 3. Enrich with holidays_2015_2017.csv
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

    # 4. Enrich with fx_eur_daily.csv
    fx = pd.read_csv(RAW / "fx_eur_daily.csv")
    fx_currencies = set(fx["target_currency"].unique())
    fx_sub = fx[["fx_date", "target_currency", "pct_change_30d"]].rename(columns={"pct_change_30d": "fx_pct_change_30d"})
    df = df.merge(fx_sub, left_on=["booking_date_str", "currency_code"], right_on=["fx_date", "target_currency"], how="left")
    df["fx_supported"] = ((df["is_eurozone"] == 1) | df["currency_code"].isin(fx_currencies)).astype(int)
    df.loc[df["is_eurozone"] == 1, "fx_pct_change_30d"] = 0.0
    df["fx_pct_change_30d"] = df["fx_pct_change_30d"].fillna(0.0)

    return df


def load_from_dw(db_url: str) -> pd.DataFrame:
    """Load analytical dataset directly from PostgreSQL dw star schema."""
    from sqlalchemy import create_engine

    engine = create_engine(db_url)
    query = """
    SELECT
        f.booking_key AS raw_row_id,
        f.is_canceled,
        f.lead_time,
        dd_arr.full_date AS arrival_date,
        dd_arr.month_num AS arrival_month_num,
        dd_arr.week_of_year AS arrival_date_week_number,
        f.stays_in_weekend_nights,
        f.stays_in_week_nights,
        f.total_nights,
        f.adults,
        f.children,
        f.babies,
        f.total_guests,
        CASE WHEN dbt.is_repeated_guest THEN 1 ELSE 0 END AS is_repeated_guest,
        f.previous_cancellations,
        f.previous_bookings_not_canceled,
        f.adr,
        f.required_car_parking_spaces,
        f.total_of_special_requests,
        CASE WHEN dc.has_agent THEN 1 ELSE 0 END AS has_agent,
        CASE WHEN dc.has_company THEN 1 ELSE 0 END AS has_company,
        dh.hotel_type AS hotel,
        dbt.meal,
        dc.market_segment,
        dc.distribution_channel,
        dr.reserved_room_type,
        dbt.deposit_type,
        dbt.customer_type,
        COALESCE(dco.region, 'Unknown') AS region,
        dwth.temp_max,
        dwth.temp_min,
        dwth.precipitation_sum,
        dwth.sunshine_duration,
        dwth.wind_speed_max,
        CASE WHEN dwth.is_rainy THEN 1 ELSE 0 END AS is_rainy,
        CASE WHEN dd_arr.is_pt_holiday THEN 1 ELSE 0 END AS is_pt_holiday,
        CASE WHEN doh.is_holiday_origin THEN 1 ELSE 0 END AS is_holiday_origin,
        CASE WHEN dco.holiday_supported THEN 1 ELSE 0 END AS holiday_supported,
        dco.distance_to_pt_km,
        CASE WHEN dco.is_domestic THEN 1 ELSE 0 END AS is_domestic,
        CASE WHEN dco.is_eurozone THEN 1 ELSE 0 END AS is_eurozone,
        CASE WHEN (dco.is_eurozone OR dfx.fx_supported) THEN 1 ELSE 0 END AS fx_supported,
        COALESCE(dfx.pct_change_30d, 0.0) AS fx_pct_change_30d,
        f.booking_changes,
        f.days_in_waiting_list,
        CASE WHEN dr.room_changed THEN 1 ELSE 0 END AS room_changed,
        dr.assigned_room_type
    FROM dw.fact_booking f
    JOIN dw.dim_date dd_arr ON f.arrival_date_key = dd_arr.date_key
    JOIN dw.dim_hotel dh ON f.hotel_key = dh.hotel_key
    JOIN dw.dim_country dco ON f.country_key = dco.country_key
    JOIN dw.dim_channel dc ON f.channel_key = dc.channel_key
    JOIN dw.dim_booking_terms dbt ON f.booking_terms_key = dbt.booking_terms_key
    JOIN dw.dim_room dr ON f.room_key = dr.room_key
    JOIN dw.dim_weather dwth ON f.weather_key = dwth.weather_key
    JOIN dw.dim_origin_holiday doh ON f.origin_holiday_key = doh.origin_holiday_key
    JOIN dw.dim_fx dfx ON f.fx_key = dfx.fx_key
    """
    df = pd.read_sql(query, engine)
    df["arrival_date"] = pd.to_datetime(df["arrival_date"])
    return df


def build_preprocessor(num_cols: list[str], cat_cols: list[str], scale_num: bool) -> ColumnTransformer:
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_num:
        num_steps.append(("scaler", StandardScaler()))
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )


def evaluate_model(name: str, pipe: Pipeline, X_train, y_train, X_test, y_test) -> tuple[dict, np.ndarray]:
    pipe.fit(X_train, y_train)
    probs = pipe.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
    metrics = {
        "model": name,
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        "recall": round(float(recall_score(y_test, preds)), 4),
        "precision": round(float(precision_score(y_test, preds)), 4),
        "f1_score": round(float(f1_score(y_test, preds)), 4),
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    return metrics, probs


def run_suite(
    suite_name: str,
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    models_to_run: list[str],
) -> tuple[list[dict], dict[str, tuple[Pipeline, np.ndarray]]]:
    X_train = df_train[num_cols + cat_cols]
    y_train = df_train["is_canceled"].values
    X_test = df_test[num_cols + cat_cols]
    y_test = df_test["is_canceled"].values

    neg_cnt = int((y_train == 0).sum())
    pos_cnt = int((y_train == 1).sum())
    scale_pos_weight = neg_cnt / max(pos_cnt, 1)

    candidates = {
        "LogisticRegression": lambda: Pipeline([
            ("prep", build_preprocessor(num_cols, cat_cols, scale_num=True)),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]),
        "RandomForest": lambda: Pipeline([
            ("prep", build_preprocessor(num_cols, cat_cols, scale_num=False)),
            ("clf", RandomForestClassifier(
                n_estimators=200, max_depth=16, min_samples_leaf=10,
                class_weight="balanced", n_jobs=-1, random_state=42
            )),
        ]),
        "XGBoost": lambda: Pipeline([
            ("prep", build_preprocessor(num_cols, cat_cols, scale_num=False)),
            ("clf", XGBClassifier(
                n_estimators=300, max_depth=6, learning_rate=0.08,
                subsample=0.8, colsample_bytree=0.8,
                scale_pos_weight=scale_pos_weight, eval_metric="logloss",
                n_jobs=-1, random_state=42
            )),
        ]),
        "LightGBM": lambda: Pipeline([
            ("prep", build_preprocessor(num_cols, cat_cols, scale_num=False)),
            ("clf", LGBMClassifier(
                n_estimators=300, learning_rate=0.08, num_leaves=31,
                class_weight="balanced", n_jobs=-1, random_state=42, verbose=-1
            )),
        ]),
    }

    results = []
    fitted = {}
    for m in models_to_run:
        pipe = candidates[m]()
        metrics, probs = evaluate_model(m, pipe, X_train, y_train, X_test, y_test)
        metrics["suite"] = suite_name
        results.append(metrics)
        fitted[m] = (pipe, probs)
        print(
            f"[{suite_name}] {m:18s} | AUC={metrics['roc_auc']:.4f} | "
            f"Recall={metrics['recall']:.4f} | Prec={metrics['precision']:.4f} | "
            f"F1={metrics['f1_score']:.4f} | Acc={metrics['accuracy']:.4f}"
        )
    return results, fitted


def extract_feature_importance(pipe: Pipeline, top_n: int = 15) -> list[dict]:
    prep = pipe.named_steps["prep"]
    clf = pipe.named_steps["clf"]
    feature_names = prep.get_feature_names_out()
    importances = clf.feature_importances_
    total = float(np.sum(importances)) or 1.0
    pairs = sorted(zip(feature_names, importances / total), key=lambda x: x[1], reverse=True)[:top_n]
    return [{"feature": str(name), "importance": round(float(val), 4)} for name, val in pairs]


def risk_band(p: float) -> str:
    if p < 0.30:
        return "Low"
    if p < 0.60:
        return "Medium"
    return "High"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["raw", "dw"], default="raw")
    parser.add_argument("--db-url", default="postgresql+psycopg2://kalingga@localhost:5432/dwbi_hotel")
    parser.add_argument("--write-db", action="store_true")
    args = parser.parse_args()

    DOCS.mkdir(parents=True, exist_ok=True)
    MINING.mkdir(parents=True, exist_ok=True)

    df = load_from_raw() if args.source == "raw" else load_from_dw(args.db_url)
    split_date = pd.Timestamp("2017-01-01")
    df_train = df.loc[df["arrival_date"] < split_date].copy()
    df_test = df.loc[df["arrival_date"] >= split_date].copy()

    print(
        f"Dataset ({args.source}): {len(df)} valid rows | "
        f"Train (<2017-01-01): {len(df_train)} (cancel={df_train['is_canceled'].mean():.2%}) | "
        f"Test (>=2017-01-01): {len(df_test)} (cancel={df_test['is_canceled'].mean():.2%})"
    )

    all_models = ["LogisticRegression", "RandomForest", "XGBoost", "LightGBM"]

    # 1. Ablation: At-Booking Internal Only
    res_int, _ = run_suite(
        "at_booking_internal_only", df_train, df_test, INTERNAL_NUM, INTERNAL_CAT, all_models
    )

    # 2. Primary Model: At-Booking Full (Internal + External DW)
    res_full, fitted_full = run_suite(
        "at_booking_with_external", df_train, df_test, INTERNAL_NUM + EXTERNAL_NUM, INTERNAL_CAT, all_models
    )

    # 3. Comparison Model: H-1 (At-Booking Full + Post-Booking)
    res_h1, _ = run_suite(
        "h1_post_booking_comparison",
        df_train, df_test,
        INTERNAL_NUM + EXTERNAL_NUM + H1_NUM,
        INTERNAL_CAT + H1_CAT,
        ["RandomForest", "XGBoost", "LightGBM"],
    )

    # Select best at_booking_with_external model by ROC-AUC
    best_full = max(res_full, key=lambda x: x["roc_auc"])
    best_name = best_full["model"]
    best_pipe, _ = fitted_full[best_name]
    feat_imp = extract_feature_importance(best_pipe, top_n=15)

    # Generate predictions for full dataset using best at-booking model
    X_all = df[INTERNAL_NUM + EXTERNAL_NUM + INTERNAL_CAT]
    all_probs = np.round(best_pipe.predict_proba(X_all)[:, 1], 4)
    all_bands = [risk_band(float(p)) for p in all_probs]

    pred_df = pd.DataFrame({
        "raw_row_id": df["raw_row_id"],
        "arrival_date": df["arrival_date"].dt.strftime("%Y-%m-%d"),
        "hotel": df["hotel"],
        "is_canceled": df["is_canceled"],
        "cancel_probability": all_probs,
        "cancel_risk_band": all_bands,
    })
    pred_path = MINING / "predictions_hbd.csv"
    pred_df.to_csv(pred_path, index=False)

    if args.write_db and args.source == "dw":
        from sqlalchemy import create_engine, text
        engine = create_engine(args.db_url)
        with engine.begin() as conn:
            pred_df[["raw_row_id", "cancel_probability", "cancel_risk_band"]].rename(
                columns={"raw_row_id": "booking_key"}
            ).to_sql("_tmp_preds", conn, if_exists="replace", index=False)
            if engine.dialect.name in ("mysql", "mariadb"):
                conn.execute(text("""
                    UPDATE dw.fact_booking f
                    JOIN _tmp_preds t ON f.booking_key = t.booking_key
                    SET f.cancel_probability = t.cancel_probability,
                        f.cancel_risk_band = t.cancel_risk_band
                """))
                conn.execute(text("DROP TABLE _tmp_preds"))
            else:
                conn.execute(text("""
                    UPDATE dw.fact_booking f
                    SET cancel_probability = t.cancel_probability,
                        cancel_risk_band = t.cancel_risk_band
                    FROM _tmp_preds t
                    WHERE f.booking_key = t.booking_key;
                    DROP TABLE _tmp_preds;
                """))
        print("Updated dw.fact_booking with cancel_probability and cancel_risk_band.")

    band_counts = pred_df["cancel_risk_band"].value_counts().to_dict()
    output_summary = {
        "source": args.source,
        "total_valid_rows": int(len(df)),
        "train_rows": int(len(df_train)),
        "train_cancel_rate_pct": round(float(df_train["is_canceled"].mean() * 100), 2),
        "test_rows": int(len(df_test)),
        "test_cancel_rate_pct": round(float(df_test["is_canceled"].mean() * 100), 2),
        "best_at_booking_model": best_name,
        "risk_band_distribution": {k: int(v) for k, v in band_counts.items()},
        "experiments": {
            "at_booking_internal_only": res_int,
            "at_booking_with_external": res_full,
            "h1_post_booking_comparison": res_h1,
        },
        "top_15_feature_importance": feat_imp,
    }
    (DOCS / "ml_results.json").write_text(json.dumps(output_summary, indent=2), encoding="utf-8")
    print(f"Saved predictions to {pred_path} and metrics to {DOCS / 'ml_results.json'}")


if __name__ == "__main__":
    main()
