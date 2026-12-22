"""Shared deterministic, strictly at-booking domain feature engineering (zero leakage)."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

ENGINEERED_NUM = [
    "estimated_revenue",
    "adr_per_person",
    "weekend_ratio",
    "prior_total_bookings",
    "prior_cancel_ratio",
    "is_family",
    "month_sin",
    "month_cos",
    "lead_time_log",
]


def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add deterministic at-booking features derived solely from the 40 base inputs."""
    out = df.copy()
    nights = np.maximum(out["total_nights"].astype(float), 1.0)
    guests = np.maximum(out["total_guests"].astype(float), 1.0)
    prev_c = out["previous_cancellations"].astype(float)
    prev_nc = out["previous_bookings_not_canceled"].astype(float)

    out["estimated_revenue"] = out["adr"].astype(float) * nights
    out["adr_per_person"] = out["adr"].astype(float) / guests
    out["weekend_ratio"] = out["stays_in_weekend_nights"].astype(float) / nights
    out["prior_total_bookings"] = prev_c + prev_nc
    out["prior_cancel_ratio"] = prev_c / (prev_c + prev_nc + 1.0)
    out["is_family"] = ((out["children"].astype(float) + out["babies"].astype(float)) > 0).astype(int)
    out["month_sin"] = np.sin(2.0 * np.pi * out["arrival_month_num"].astype(float) / 12.0)
    out["month_cos"] = np.cos(2.0 * np.pi * out["arrival_month_num"].astype(float) / 12.0)
    out["lead_time_log"] = np.log1p(np.maximum(out["lead_time"].astype(float), 0.0))
    return out


class DomainFeatureAdder(BaseEstimator, TransformerMixin):
    """Sklearn-compatible transformer so inference only needs the 40 base inputs."""

    def fit(self, X: pd.DataFrame, y: Any = None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return add_domain_features(X)
