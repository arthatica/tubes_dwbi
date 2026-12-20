#!/usr/bin/env python3
"""Train and export the best At-Booking XGBoost pipeline from local DW (MySQL XAMPP)."""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sqlalchemy import create_engine
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
MINING = ROOT / "mining"
DB_URL = "mysql+pymysql://root@localhost:3306/dw"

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

QUERY = """
SELECT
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
    COALESCE(dfx.pct_change_30d, 0.0) AS fx_pct_change_30d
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


def main() -> None:
    MINING.mkdir(parents=True, exist_ok=True)
    engine = create_engine(DB_URL)
    df = pd.read_sql(QUERY, engine)
    df["arrival_date"] = pd.to_datetime(df["arrival_date"])

    num_cols = INTERNAL_NUM + EXTERNAL_NUM
    cat_cols = INTERNAL_CAT

    split_date = pd.Timestamp("2017-01-01")
    df_train = df.loc[df["arrival_date"] < split_date].copy()
    df_test = df.loc[df["arrival_date"] >= split_date].copy()

    X_train, y_train = df_train[num_cols + cat_cols], df_train["is_canceled"].values
    X_test, y_test = df_test[num_cols + cat_cols], df_test["is_canceled"].values

    neg, pos = int((y_train == 0).sum()), int((y_train == 1).sum())
    spw = neg / max(pos, 1)

    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ])
    clf = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.85,
        scale_pos_weight=spw,
        eval_metric="logloss",
        n_jobs=-1,
        random_state=42,
    )
    pipe = Pipeline([("prep", prep), ("clf", clf)])
    pipe.fit(X_train, y_train)

    probs = pipe.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)

    metrics = {
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        "recall": round(float(recall_score(y_test, preds)), 4),
        "precision": round(float(precision_score(y_test, preds)), 4),
        "f1_score": round(float(f1_score(y_test, preds)), 4),
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
    }

    model_path = MINING / "model_xgb_at_booking.joblib"
    joblib.dump(pipe, model_path)

    categories = {c: sorted(df[c].dropna().astype(str).unique().tolist()) for c in cat_cols}
    defaults = {c: round(float(df[c].median()), 2) for c in EXTERNAL_NUM}

    meta = {
        "model_name": "XGBoost Classifier (At-Booking Full: Internal + External DW)",
        "train_rows": int(len(df_train)),
        "test_rows": int(len(df_test)),
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "metrics_test_2017": metrics,
        "categories": categories,
        "external_medians": defaults,
    }
    meta_path = MINING / "model_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"Saved model to {model_path}")
    print(f"Saved metadata to {meta_path}")
    print("Test 2017 metrics:", metrics)


if __name__ == "__main__":
    main()
