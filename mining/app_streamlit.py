import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

MINING_DIR = Path(__file__).resolve().parent
if str(MINING_DIR) not in sys.path:
    sys.path.insert(0, str(MINING_DIR))

DOCS_DIR = MINING_DIR.parent / "docs"
MODEL_PATH = MINING_DIR / "model_xgb_at_booking.joblib"
META_PATH = MINING_DIR / "model_metadata.json"
RESULTS_PATH = DOCS_DIR / "ml_results.json"
OPT_RESULTS_PATH = DOCS_DIR / "ml_optimization_results.json"

MONTH_NAMES = {
    1: "Januari",
    2: "Februari",
    3: "Maret",
    4: "April",
    5: "Mei",
    6: "Juni",
    7: "Juli",
    8: "Agustus",
    9: "September",
    10: "Oktober",
    11: "November",
    12: "Desember",
}

MEAL_LABELS = {
    "BB": "BB — Sarapan saja (Bed & Breakfast)",
    "HB": "HB — Sarapan + makan malam (Half Board)",
    "FB": "FB — 3x makan penuh (Full Board)",
    "SC": "SC — Tanpa paket makan (Self Catering)",
    "Undefined": "Undefined — Belum ditentukan",
}

SCENARIO_LABELS = {
    "at_booking_internal_only": "Internal HBD saja (At-Booking)",
    "at_booking_with_external": "Internal + Eksternal DW (At-Booking Utama)",
    "h1_post_booking_comparison": "Pembanding H-1 (Pasca-Booking)",
}

OPT_STAGE_LABELS = {
    "0_baseline_xgb_spw": "0. Baseline XGBoost (40 fitur, spw, t=0.50)",
    "1_feature_engineering_xgb_spw": "1. + Domain Feature Engineering (49 fitur)",
    "2a_tuned_xgb_natural_prior": "2A. + TimeSeriesSplit Tuning XGBoost (spw=1, t=0.50)",
    "2b_tuned_lgbm_natural_prior": "2B. + TimeSeriesSplit Tuning LightGBM (spw=1, t=0.50)",
    "2c_soft_voting_xgb_lgbm": "2C. Soft-Voting Ensemble (XGB + LGBM, t=0.50)",
    "4a_tuned_xgb_threshold_f1": "3. Final: Tuned XGBoost + Val Threshold (t*=0.20)",
}

st.set_page_config(
    page_title="Prediksi pembatalan hotel — DWBI",
    page_icon=":material/hotel:",
    layout="wide",
)


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    results = (
        json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
        if RESULTS_PATH.exists()
        else None
    )
    opt_results = (
        json.loads(OPT_RESULTS_PATH.read_text(encoding="utf-8"))
        if OPT_RESULTS_PATH.exists()
        else None
    )
    return model, meta, results, opt_results


def risk_info(prob: float) -> tuple[str, str, str, str, str]:
    """Return (band_label, alert_level, badge_color, action_text, owner)."""
    if prob < 0.30:
        return (
            "Low Risk",
            "success",
            "green",
            "Monitoring standar; tidak perlu intervensi tambahan. Kirim email pengingat H-3 seperti biasa.",
            "Front Office / Otomatisasi Email",
        )
    if prob < 0.60:
        return (
            "Medium Risk",
            "warning",
            "orange",
            "Kirim konfirmasi ulang otomatis pada H-7 dan tawarkan opsi perubahan jadwal (reschedule) fleksibel.",
            "Tim Reservasi",
        )
    return (
        "High Risk",
        "error",
        "red",
        "Prioritas tinggi: lakukan konfirmasi proaktif H-14 & H-7, verifikasi pembayaran/deposit, dan masukkan ke daftar pertimbangan controlled overbooking.",
        "Revenue Manager & Tim Reservasi",
    )


def explain_single_prediction(pipe: Any, input_df: pd.DataFrame, top_k: int = 5) -> list[dict[str, Any]]:
    """Compute exact local TreeSHAP contributions for one reservation via XGBoost pred_contribs."""
    if not hasattr(pipe, "named_steps") or "clf" not in pipe.named_steps:
        return []
    X_feat = pipe.named_steps["feat"].transform(input_df) if "feat" in pipe.named_steps else input_df
    prep = pipe.named_steps["prep"]
    clf = pipe.named_steps["clf"]
    X_mat = prep.transform(X_feat)
    feat_names = list(prep.get_feature_names_out())

    dmat = xgb.DMatrix(X_mat, feature_names=feat_names)
    contribs = clf.get_booster().predict(dmat, pred_contribs=True)[0, :-1]
    order = np.argsort(np.abs(contribs))[::-1][:top_k]

    items = []
    for idx in order:
        val = float(contribs[idx])
        clean_name = feat_names[idx].replace("num__", "").replace("cat__", "")
        items.append({
            "Faktor": clean_name,
            "Dampak (SHAP log-odds)": round(val, 3),
            "Arah": "Menaikkan risiko" if val > 0 else "Menurunkan risiko",
        })
    return items


def default_inputs(cats: dict[str, list[str]], med: dict[str, float]) -> dict[str, Any]:
    default_region = "Europe" if "Europe" in cats["region"] else cats["region"][0]
    return {
        "hotel": cats["hotel"][0],
        "deposit_type": "No Deposit" if "No Deposit" in cats["deposit_type"] else cats["deposit_type"][0],
        "market_segment": "Online TA" if "Online TA" in cats["market_segment"] else cats["market_segment"][0],
        "distribution_channel": "TA/TO" if "TA/TO" in cats["distribution_channel"] else cats["distribution_channel"][0],
        "customer_type": "Transient" if "Transient" in cats["customer_type"] else cats["customer_type"][0],
        "meal": "BB" if "BB" in cats["meal"] else cats["meal"][0],
        "reserved_room_type": "A" if "A" in cats["reserved_room_type"] else cats["reserved_room_type"][0],
        "lead_time": 45,
        "arrival_month_num": 7,
        "arrival_date_week_number": 28,
        "stays_in_weekend_nights": 1,
        "stays_in_week_nights": 2,
        "adults": 2,
        "children": 0,
        "babies": 0,
        "adr": 105.0,
        "is_repeated_guest": False,
        "previous_cancellations": 0,
        "previous_bookings_not_canceled": 0,
        "required_car_parking_spaces": 0,
        "total_of_special_requests": 1,
        "has_agent": True,
        "has_company": False,
        "region": default_region,
        "is_domestic": False,
        "distance_to_pt_km": float(med["distance_to_pt_km"]),
        "is_eurozone": True,
        "fx_supported": True,
        "fx_pct_change_30d": 0.0,
        "is_rainy": False,
        "is_pt_holiday": False,
        "is_holiday_origin": False,
        "holiday_supported": True,
        "temp_max": float(med["temp_max"]),
        "temp_min": float(med["temp_min"]),
        "precipitation_sum": float(med["precipitation_sum"]),
        "sunshine_duration": float(med["sunshine_duration"]),
        "wind_speed_max": float(med["wind_speed_max"]),
    }


def preset_scenarios(cats: dict[str, list[str]], med: dict[str, float]) -> dict[str, dict[str, Any]]:
    base = default_inputs(cats, med)
    return {
        "Direct aman (Risiko rendah)": {
            **base,
            "hotel": "Resort Hotel",
            "deposit_type": "No Deposit",
            "market_segment": "Direct",
            "distribution_channel": "Direct",
            "customer_type": "Transient",
            "lead_time": 10,
            "arrival_month_num": 3,
            "arrival_date_week_number": 11,
            "stays_in_weekend_nights": 1,
            "stays_in_week_nights": 2,
            "adr": 90.0,
            "required_car_parking_spaces": 1,
            "total_of_special_requests": 2,
            "has_agent": False,
            "is_domestic": False,
            "distance_to_pt_km": 1200.0,
        },
        "Online TA standar (Risiko sedang)": {
            **base,
            "hotel": "City Hotel",
            "deposit_type": "No Deposit",
            "market_segment": "Online TA",
            "distribution_channel": "TA/TO",
            "customer_type": "Transient",
            "lead_time": 75,
            "arrival_month_num": 7,
            "arrival_date_week_number": 28,
            "stays_in_weekend_nights": 1,
            "stays_in_week_nights": 3,
            "adr": 120.0,
            "required_car_parking_spaces": 0,
            "total_of_special_requests": 0,
            "has_agent": True,
            "is_domestic": False,
            "distance_to_pt_km": 1500.0,
        },
        "Domestik Non-Refund (Risiko tinggi)": {
            **base,
            "hotel": "City Hotel",
            "deposit_type": "Non Refund",
            "market_segment": "Groups",
            "distribution_channel": "TA/TO",
            "customer_type": "Transient",
            "lead_time": 180,
            "arrival_month_num": 5,
            "arrival_date_week_number": 20,
            "stays_in_weekend_nights": 1,
            "stays_in_week_nights": 2,
            "adr": 135.0,
            "previous_cancellations": 1,
            "required_car_parking_spaces": 0,
            "total_of_special_requests": 0,
            "has_agent": True,
            "is_domestic": True,
            "distance_to_pt_km": 0.0,
        },
    }


def apply_preset(values: dict[str, Any]) -> None:
    for field, val in values.items():
        st.session_state[f"inp_{field}"] = val
    st.session_state["last_prediction"] = None


if not MODEL_PATH.exists() or not META_PATH.exists():
    st.error(
        "Jalankan `python mining/optimize_model.py` terlebih dahulu untuk membuat file model.",
        title="Model belum tersedia",
        icon=":material/error:",
    )
    st.stop()

model, meta, ml_results, opt_results = load_artifacts()
cats = meta["categories"]
med = meta["external_medians"]
metrics = meta["metrics_test_2017"]
base_metrics = meta.get("baseline_metrics_test_2017")
opt_threshold = float(meta.get("optimal_threshold_f1", 0.50))
presets = preset_scenarios(cats, med)

if "inp_hotel" not in st.session_state:
    apply_preset(default_inputs(cats, med))

# Page header
st.title("Prediksi risiko pembatalan reservasi hotel", icon=":material/hotel:")
st.caption(
    f"Model aktif: **{meta['model_name']}** · ROC-AUC Test 2017: **`{metrics['roc_auc']:.4f}`** · "
    f"F1-Score: **`{metrics['f1_score']:.4f}`** (t* = `{opt_threshold:.2f}`) · "
    f"Train: `{meta['train_rows']:,}` baris · Test: `{meta['test_rows']:,}` baris."
)

tab_pred, tab_eval = st.tabs([
    ":material/analytics: Simulasi prediksi reservasi",
    ":material/leaderboard: Evaluasi model & optimasi",
])

with tab_pred:
    st.markdown(
        "Isi detail reservasi di sisi kiri (atau pilih contoh skenario cepat), lalu klik **Hitung risiko pembatalan**. "
        "Grup bertanda *Opsional* sudah terisi nilai standar Data Warehouse sehingga tetap akurat meski tidak diubah."
    )

    with st.container(horizontal=True, vertical_alignment="center"):
        st.caption("Coba contoh cepat:")
        for preset_name, preset_vals in presets.items():
            st.button(
                preset_name,
                key=f"preset_{preset_name}",
                on_click=apply_preset,
                args=(preset_vals,),
                size="small",
                icon=":material/bolt:",
            )

    col_form, col_result = st.columns([1.35, 1.0], gap="large")

    with col_form:
        with st.form("prediction_form", border=False):
            with st.expander(
                "1. Informasi utama reservasi",
                expanded=True,
                icon=":material/bed:",
            ):
                hotel = st.segmented_control(
                    "Tipe hotel",
                    options=cats["hotel"],
                    key="inp_hotel",
                    help="Pilih lokasi hotel: City Hotel (Lisbon) atau Resort Hotel (Algarve).",
                )
                deposit_type = st.segmented_control(
                    "Tipe deposit",
                    options=cats["deposit_type"],
                    key="inp_deposit_type",
                    help="Kebijakan uang muka reservasi. Faktor paling berpengaruh pada risiko pembatalan.",
                )

                r1c1, r1c2 = st.columns(2)
                with r1c1:
                    market_segment = st.selectbox(
                        "Segmen pasar",
                        options=cats["market_segment"],
                        key="inp_market_segment",
                        help="Asal segmen pemesanan, misalnya Online TA (agen online), Direct (langsung), atau Groups.",
                    )
                    customer_type = st.selectbox(
                        "Tipe pelanggan",
                        options=cats["customer_type"],
                        key="inp_customer_type",
                        help="Jenis tamu: Transient (individu), Contract, Group, atau Transient-Party.",
                    )
                with r1c2:
                    distribution_channel = st.selectbox(
                        "Saluran distribusi",
                        options=cats["distribution_channel"],
                        key="inp_distribution_channel",
                        help="Kanal pemesanan yang digunakan (TA/TO, Direct, Corporate, GDS).",
                    )
                    reserved_room_type = st.selectbox(
                        "Tipe kamar dipesan",
                        options=cats["reserved_room_type"],
                        key="inp_reserved_room_type",
                        help="Kode kategori kamar yang dipesan tamu (A sampai L).",
                    )

                meal = st.selectbox(
                    "Paket makan (meal)",
                    options=cats["meal"],
                    format_func=lambda m: MEAL_LABELS.get(m, m),
                    key="inp_meal",
                    help="Jenis paket makanan yang termasuk dalam reservasi.",
                )

            with st.expander(
                "2. Jadwal menginap, jumlah tamu & tarif",
                expanded=True,
                icon=":material/calendar_month:",
            ):
                r2c1, r2c2 = st.columns(2)
                with r2c1:
                    lead_time = st.number_input(
                        "Jarak waktu pemesanan / lead time (hari)",
                        min_value=0,
                        max_value=737,
                        key="inp_lead_time",
                        help="Selisih hari antara tanggal pemesanan dan tanggal check-in. Semakin jauh, risiko batal biasanya lebih tinggi.",
                    )
                    arrival_month_num = st.selectbox(
                        "Bulan kedatangan",
                        options=list(range(1, 13)),
                        format_func=lambda m: f"{m} — {MONTH_NAMES[m]}",
                        key="inp_arrival_month_num",
                        help="Bulan rencana tamu check-in.",
                    )
                with r2c2:
                    adr = st.number_input(
                        "Tarif kamar per malam / ADR (EUR)",
                        min_value=0.0,
                        max_value=1000.0,
                        step=5.0,
                        key="inp_adr",
                        help="Average Daily Rate: harga rata-rata kamar per malam dalam Euro (EUR).",
                    )
                    arrival_date_week_number = st.slider(
                        "Minggu kedatangan ke- (1–53)",
                        min_value=1,
                        max_value=53,
                        key="inp_arrival_date_week_number",
                        help="Urutan minggu dalam satu tahun (misal Januari = 1–4, Juli = 27–30).",
                    )

                st.caption("Durasi menginap & jumlah tamu")
                n1, n2, n3, n4, n5 = st.columns(5)
                with n1:
                    stays_in_weekend_nights = st.number_input(
                        "Malam akhir pekan",
                        min_value=0,
                        max_value=20,
                        key="inp_stays_in_weekend_nights",
                        help="Jumlah malam Jumat/Sabtu.",
                    )
                with n2:
                    stays_in_week_nights = st.number_input(
                        "Malam hari kerja",
                        min_value=0,
                        max_value=50,
                        key="inp_stays_in_week_nights",
                        help="Jumlah malam Senin–Kamis.",
                    )
                with n3:
                    adults = st.number_input("Dewasa", min_value=0, max_value=20, key="inp_adults")
                with n4:
                    children = st.number_input("Anak", min_value=0, max_value=10, key="inp_children")
                with n5:
                    babies = st.number_input("Bayi", min_value=0, max_value=10, key="inp_babies")

            with st.expander(
                "3. Riwayat tamu & permintaan khusus (Opsional)",
                expanded=False,
                icon=":material/history:",
            ):
                h1, h2 = st.columns(2)
                with h1:
                    previous_cancellations = st.number_input(
                        "Pembatalan sebelumnya",
                        min_value=0,
                        max_value=30,
                        key="inp_previous_cancellations",
                        help="Berapa kali tamu ini pernah membatalkan reservasi sebelumnya.",
                    )
                    required_car_parking_spaces = st.number_input(
                        "Permintaan parkir mobil",
                        min_value=0,
                        max_value=8,
                        key="inp_required_car_parking_spaces",
                        help="Jumlah slot parkir yang diminta tamu. Tamu yang meminta parkir jarang membatalkan.",
                    )
                with h2:
                    previous_bookings_not_canceled = st.number_input(
                        "Booking sukses sebelumnya",
                        min_value=0,
                        max_value=75,
                        key="inp_previous_bookings_not_canceled",
                        help="Jumlah reservasi sebelumnya yang berhasil check-in tanpa batal.",
                    )
                    total_of_special_requests = st.number_input(
                        "Jumlah permintaan khusus",
                        min_value=0,
                        max_value=5,
                        key="inp_total_of_special_requests",
                        help="Contoh: kamar lantai atas, ranjang tambahan, atau late check-in.",
                    )

                c_flags = st.columns(3)
                with c_flags[0]:
                    is_repeated_guest = st.checkbox(
                        "Tamu berulang",
                        key="inp_is_repeated_guest",
                        help="Centang jika tamu pernah menginap di hotel ini sebelumnya.",
                    )
                with c_flags[1]:
                    has_agent = st.checkbox(
                        "Melalui agen perjalanan",
                        key="inp_has_agent",
                        help="Centang jika reservasi dicatat menggunakan ID agen perjalanan.",
                    )
                with c_flags[2]:
                    has_company = st.checkbox(
                        "Booking korporat",
                        key="inp_has_company",
                        help="Centang jika reservasi dibayar/dipesan oleh perusahaan.",
                    )

            with st.expander(
                "4. Negara asal & nilai tukar EUR (Opsional — Default median DW)",
                expanded=False,
                icon=":material/public:",
            ):
                g1, g2 = st.columns(2)
                with g1:
                    region = st.selectbox(
                        "Wilayah negara asal (region)",
                        options=cats["region"],
                        key="inp_region",
                        help="Benua / wilayah negara asal tamu sesuai data REST Countries.",
                    )
                    distance_to_pt_km = st.number_input(
                        "Jarak negara asal ke Portugal (km)",
                        min_value=0.0,
                        max_value=20000.0,
                        key="inp_distance_to_pt_km",
                        help="Jarak geografis dari negara asal tamu ke Portugal (0 km untuk tamu domestik).",
                    )
                with g2:
                    fx_pct_change_30d = st.number_input(
                        "Perubahan kurs EUR 30 hari (%)",
                        min_value=-0.5,
                        max_value=0.5,
                        format="%.4f",
                        key="inp_fx_pct_change_30d",
                        help="Persentase perubahan kurs mata uang asal terhadap EUR dalam 30 hari terakhir (Frankfurter ECB).",
                    )
                    st.space("small")
                    is_domestic = st.checkbox(
                        "Tamu domestik Portugal (PRT)",
                        key="inp_is_domestic",
                        help="Centang jika tamu berasal dari Portugal.",
                    )

                fx_flags = st.columns(2)
                with fx_flags[0]:
                    is_eurozone = st.checkbox(
                        "Mata uang Eurozone (EUR)",
                        key="inp_is_eurozone",
                        help="Centang jika negara asal tamu menggunakan mata uang Euro.",
                    )
                with fx_flags[1]:
                    fx_supported = st.checkbox(
                        "Kurs didukung ECB (fx_supported)",
                        key="inp_fx_supported",
                        help="Centang jika mata uang negara asal tercatat di API kurs ECB.",
                    )

            with st.expander(
                "5. Cuaca & hari libur nasional (Opsional — Default median DW)",
                expanded=False,
                icon=":material/partly_cloudy_day:",
            ):
                w_flags = st.columns(2)
                with w_flags[0]:
                    is_rainy = st.checkbox(
                        "Perkiraan hari hujan (Open-Meteo)",
                        key="inp_is_rainy",
                        help="Centang jika diprediksi terjadi hujan pada tanggal kedatangan.",
                    )
                    is_pt_holiday = st.checkbox(
                        "Hari libur nasional Portugal",
                        key="inp_is_pt_holiday",
                        help="Centang jika tanggal kedatangan bertepatan dengan hari libur Portugal.",
                    )
                with w_flags[1]:
                    is_holiday_origin = st.checkbox(
                        "Hari libur negara asal tamu",
                        key="inp_is_holiday_origin",
                        help="Centang jika tanggal kedatangan merupakan hari libur di negara asal tamu.",
                    )
                    holiday_supported = st.checkbox(
                        "Data libur negara tersedia (Nager.Date)",
                        key="inp_holiday_supported",
                        help="Centang jika negara asal tamu didukung oleh API kalender libur Nager.Date.",
                    )

                st.caption("Detail parameter cuaca harian (Open-Meteo ERA5)")
                w1, w2, w3 = st.columns(3)
                with w1:
                    temp_max = st.number_input("Suhu maks (°C)", key="inp_temp_max")
                    sunshine_duration = st.number_input(
                        "Durasi sinar matahari (detik)",
                        min_value=0.0,
                        key="inp_sunshine_duration",
                    )
                with w2:
                    temp_min = st.number_input("Suhu min (°C)", key="inp_temp_min")
                    wind_speed_max = st.number_input(
                        "Kecepatan angin maks (km/j)",
                        min_value=0.0,
                        key="inp_wind_speed_max",
                    )
                with w3:
                    precipitation_sum = st.number_input(
                        "Curah hujan (mm)",
                        min_value=0.0,
                        key="inp_precipitation_sum",
                    )

            submitted = st.form_submit_button(
                "Hitung risiko pembatalan",
                type="primary",
                icon=":material/search:",
                width="stretch",
            )

    hotel_val = hotel or cats["hotel"][0]
    deposit_val = deposit_type or cats["deposit_type"][0]
    total_nights = int(stays_in_weekend_nights + stays_in_week_nights)
    total_guests = int(adults + children + babies)

    if submitted or st.session_state.get("last_prediction") is None:
        if total_nights <= 0 or total_guests <= 0:
            st.session_state["last_prediction"] = {"error": True}
        else:
            row = {
                "lead_time": lead_time,
                "arrival_month_num": arrival_month_num,
                "arrival_date_week_number": arrival_date_week_number,
                "stays_in_weekend_nights": stays_in_weekend_nights,
                "stays_in_week_nights": stays_in_week_nights,
                "total_nights": total_nights,
                "adults": adults,
                "children": children,
                "babies": babies,
                "total_guests": total_guests,
                "is_repeated_guest": int(is_repeated_guest),
                "previous_cancellations": previous_cancellations,
                "previous_bookings_not_canceled": previous_bookings_not_canceled,
                "adr": adr,
                "required_car_parking_spaces": required_car_parking_spaces,
                "total_of_special_requests": total_of_special_requests,
                "has_agent": int(has_agent),
                "has_company": int(has_company),
                "hotel": hotel_val,
                "meal": meal,
                "market_segment": market_segment,
                "distribution_channel": distribution_channel,
                "reserved_room_type": reserved_room_type,
                "deposit_type": deposit_val,
                "customer_type": customer_type,
                "region": region,
                "temp_max": temp_max,
                "temp_min": temp_min,
                "precipitation_sum": precipitation_sum,
                "sunshine_duration": sunshine_duration,
                "wind_speed_max": wind_speed_max,
                "is_rainy": int(is_rainy),
                "is_pt_holiday": int(is_pt_holiday),
                "is_holiday_origin": int(is_holiday_origin),
                "holiday_supported": int(holiday_supported),
                "distance_to_pt_km": distance_to_pt_km,
                "is_domestic": int(is_domestic),
                "is_eurozone": int(is_eurozone),
                "fx_supported": int(fx_supported),
                "fx_pct_change_30d": fx_pct_change_30d,
            }
            input_df = pd.DataFrame([row])
            prob = float(model.predict_proba(input_df)[0, 1])
            shap_local = explain_single_prediction(model, input_df, top_k=5)
            st.session_state["last_prediction"] = {
                "error": False,
                "prob": prob,
                "est_rev": float(adr * total_nights),
                "exp_loss": float(adr * total_nights * prob),
                "shap_local": shap_local,
                "summary": {
                    "Hotel": hotel_val,
                    "Deposit": deposit_val,
                    "Segmen": market_segment,
                    "Lead time": f"{lead_time} hari",
                    "Durasi": f"{total_nights} malam",
                    "Jumlah tamu": f"{total_guests} orang",
                    "Wilayah asal": f"{region} ({'Domestik' if is_domestic else f'{distance_to_pt_km:,.0f} km'})",
                },
            }

    with col_result:
        pred = st.session_state.get("last_prediction")
        with st.card("Hasil prediksi & rekomendasi", icon=":material/monitoring:"):
            if not pred or pred.get("error"):
                st.warning(
                    "Jumlah malam menginap (`total_nights`) dan jumlah tamu (`total_guests`) harus lebih dari 0.",
                    title="Input belum valid",
                    icon=":material/warning:",
                )
            else:
                prob = pred["prob"]
                est_rev = pred["est_rev"]
                exp_loss = pred["exp_loss"]
                band, level, badge_color, action_text, owner = risk_info(prob)

                icon_map = {
                    "success": ":material/check_circle:",
                    "warning": ":material/warning:",
                    "error": ":material/error:",
                }
                st.badge(
                    f"Status: {band} ({prob * 100:.1f}%)",
                    icon=icon_map[level],
                    color=badge_color,
                )

                m_grid = st.grid(2)
                m_grid.metric(
                    "Probabilitas batal",
                    f"{prob * 100:.2f}%",
                    border=True,
                    height="stretch",
                )
                m_grid.metric(
                    "Kategori risiko",
                    band,
                    border=True,
                    height="stretch",
                )
                m_grid.metric(
                    "Estimasi nilai reservasi",
                    f"EUR {est_rev:,.2f}",
                    border=True,
                    height="stretch",
                )
                m_grid.metric(
                    "Potensi kerugian (expected loss)",
                    f"EUR {exp_loss:,.2f}",
                    border=True,
                    height="stretch",
                )

                st.caption("Skala risiko pembatalan (Low < 30% · Medium 30–59% · High ≥ 60%)")
                st.progress(min(max(prob, 0.0), 1.0))

                body = f"{action_text}\n\n**Penanggung jawab (PIC):** {owner}"
                if level == "success":
                    st.success(body, title="Rekomendasi tindakan", icon=":material/check_circle:")
                elif level == "warning":
                    st.warning(body, title="Rekomendasi tindakan", icon=":material/warning:")
                else:
                    st.error(body, title="Rekomendasi tindakan", icon=":material/priority_high:")

                if pred.get("shap_local"):
                    with st.expander(
                        "Alasan utama prediksi ini (Exact TreeSHAP)",
                        expanded=True,
                        icon=":material/psychology:",
                    ):
                        st.table(
                            pd.DataFrame(pred["shap_local"]),
                            alt="5 faktor teratas yang mendorong atau menurunkan probabilitas pembatalan untuk reservasi ini berdasarkan TreeSHAP",
                        )

                with st.expander("Ringkasan parameter aktif (40 input + 9 fitur turunan)", icon=":material/list_alt:"):
                    summary_df = pd.DataFrame(
                        list(pred["summary"].items()),
                        columns=["Parameter kunci", "Nilai"],
                    )
                    st.table(
                        summary_df,
                        alt="Ringkasan parameter kunci yang digunakan pada prediksi aktif",
                    )

                st.caption(
                    "Catatan: Prediksi bersifat probabilistik berdasarkan pola historis 2015–2017. "
                    "Ubah parameter di sisi kiri lalu klik **Hitung risiko pembatalan** untuk memperbarui hasil."
                )

with tab_eval:
    st.subheader("Performa model teroptimasi vs baseline (Test Set 2017)", icon=":material/verified:")
    with st.grid(5):
        if base_metrics:
            st.metric(
                "ROC-AUC",
                f"{metrics['roc_auc']:.4f}",
                f"{metrics['roc_auc'] - base_metrics['roc_auc']:+.4f} vs baseline",
                border=True,
                height="stretch",
            )
            st.metric(
                "F1-Score (t*=0.20)",
                f"{metrics['f1_score']:.4f}",
                f"{metrics['f1_score'] - base_metrics['f1_score']:+.4f} vs baseline",
                border=True,
                height="stretch",
            )
            st.metric(
                "Recall",
                f"{metrics['recall'] * 100:.2f}%",
                f"{(metrics['recall'] - base_metrics['recall']) * 100:+.2f}%",
                border=True,
                height="stretch",
            )
            st.metric(
                "Precision",
                f"{metrics['precision'] * 100:.2f}%",
                f"{(metrics['precision'] - base_metrics['precision']) * 100:+.2f}%",
                border=True,
                height="stretch",
            )
            st.metric(
                "Log-Loss",
                f"{metrics['log_loss']:.4f}",
                f"{metrics['log_loss'] - base_metrics['log_loss']:+.4f}",
                delta_color="inverse",
                border=True,
                height="stretch",
            )
        else:
            st.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}", border=True, height="stretch")
            st.metric("Recall", f"{metrics['recall'] * 100:.2f}%", border=True, height="stretch")
            st.metric("Precision", f"{metrics['precision'] * 100:.2f}%", border=True, height="stretch")
            st.metric("F1-Score", f"{metrics['f1_score']:.4f}", border=True, height="stretch")
            st.metric("Accuracy", f"{metrics['accuracy'] * 100:.2f}%", border=True, height="stretch")

    if opt_results:
        st.subheader("Progres optimasi bertahap (Before vs After)", icon=":material/trending_up:")
        opt_rows = []
        for key, label in OPT_STAGE_LABELS.items():
            it = opt_results["experiments"].get(key)
            if it:
                opt_rows.append({
                    "Tahap eksperimen": label,
                    "ROC-AUC": it["roc_auc"],
                    "PR-AUC": it["pr_auc"],
                    "F1-Score": it["f1_score"],
                    "Recall": it["recall"],
                    "Precision": it["precision"],
                    "Brier": it["brier_score"],
                    "Log-Loss": it["log_loss"],
                    "FN (Batal lolos)": it["confusion_matrix"]["fn"],
                })
        st.dataframe(
            pd.DataFrame(opt_rows),
            width="stretch",
            hide_index=True,
            alt="Perbandingan metrik sebelum dan sesudah optimasi model pada Test Set 2017",
        )

    eval_c1, eval_c2 = st.columns([1.3, 1.0], gap="large")
    with eval_c1:
        shap_list = meta.get("shap_top_15")
        if shap_list:
            st.subheader("Top 15 faktor paling berpengaruh (Exact TreeSHAP)", icon=":material/bar_chart:")
            fi = pd.DataFrame(shap_list)
            fi["feature_clean"] = fi["feature"].str.replace("num__", "", regex=False).str.replace("cat__", "", regex=False)
            st.bar_chart(
                fi.sort_values("mean_abs_shap", ascending=True),
                x="feature_clean",
                y="mean_abs_shap",
                horizontal=True,
                alt="15 fitur paling berpengaruh berdasarkan rata-rata nilai absolut TreeSHAP pada Test Set 2017",
            )
            st.dataframe(
                fi[["feature_clean", "mean_abs_shap", "share_pct", "direction"]].rename(
                    columns={
                        "feature_clean": "Fitur",
                        "mean_abs_shap": "Mean |SHAP|",
                        "share_pct": "Kontribusi (%)",
                        "direction": "Arah pengaruh",
                    }
                ),
                width="stretch",
                hide_index=True,
                alt="Tabel kontribusi dan arah pengaruh 15 fitur teratas menurut Exact TreeSHAP",
            )

    with eval_c2:
        cm = metrics.get("confusion_matrix")
        if cm:
            st.subheader(f"Confusion matrix model final (t* = {opt_threshold:.2f})", icon=":material/grid_on:")
            cm_df = pd.DataFrame(
                [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]],
                index=["Aktual: Tidak batal (0)", "Aktual: Batal (1)"],
                columns=["Prediksi: Tidak batal (0)", "Prediksi: Batal (1)"],
            )
            st.table(
                cm_df,
                alt="Confusion matrix model XGBoost teroptimasi pada 40.509 reservasi uji tahun 2017",
            )
            fn_delta = (
                f" (turun **{base_metrics['confusion_matrix']['fn'] - cm['fn']:,}** kasus dibanding baseline `{base_metrics['confusion_matrix']['fn']:,}`)"
                if base_metrics
                else ""
            )
            st.info(
                f"Dengan threshold optimal `t* = {opt_threshold:.2f}` (dipilih pada validasi Q4-2016), jumlah reservasi batal yang lolos (`FN`) "
                f"berhasil ditekan menjadi **`{cm['fn']:,}`**{fn_delta}. Trade-off yang transparan: `FP = {cm['fp']:,}`, "
                "namun biaya konfirmasi proaktif jauh lebih kecil dibanding kehilangan pendapatan kamar.",
                title="Interpretasi bisnis & trade-off",
                icon=":material/lightbulb:",
            )

    if ml_results:
        with st.expander("Lihat tabel ablation study awal (Internal HBD vs Eksternal DW vs H-1)", icon=":material/compare_arrows:"):
            rows = []
            for suite_name, items in ml_results["experiments"].items():
                for it in items:
                    rows.append({
                        "Skenario": SCENARIO_LABELS.get(suite_name, suite_name),
                        "Model": it["model"],
                        "ROC-AUC": it["roc_auc"],
                        "Recall": it["recall"],
                        "Precision": it["precision"],
                        "F1-Score": it["f1_score"],
                        "Accuracy": it["accuracy"],
                    })
            st.dataframe(
                pd.DataFrame(rows),
                width="stretch",
                hide_index=True,
                alt="Tabel ablation study awal membandingkan fitur internal, eksternal DW, dan skenario H-1",
            )
