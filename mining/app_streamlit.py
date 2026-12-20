import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MINING_DIR = Path(__file__).resolve().parent
DOCS_DIR = MINING_DIR.parent / "docs"
MODEL_PATH = MINING_DIR / "model_xgb_at_booking.joblib"
META_PATH = MINING_DIR / "model_metadata.json"
RESULTS_PATH = DOCS_DIR / "ml_results.json"

MONTH_NAMES = {
    1: "Januari", 2: "Februari", 3: "Maret", 4: "April",
    5: "Mei", 6: "Juni", 7: "Juli", 8: "Agustus",
    9: "September", 10: "Oktober", 11: "November", 12: "Desember",
}

st.set_page_config(
    page_title="Prediksi Pembatalan Hotel — DWBI",
    page_icon="🏨",
    layout="wide",
)


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8")) if RESULTS_PATH.exists() else None
    return model, meta, results


def risk_info(prob: float):
    if prob < 0.30:
        return (
            "Low Risk",
            "success",
            "Monitoring standar; tidak perlu intervensi tambahan. Kirim email pengingat H-3 seperti biasa.",
            "Front Office / Otomatisasi Email",
        )
    if prob < 0.60:
        return (
            "Medium Risk",
            "warning",
            "Kirim konfirmasi ulang otomatis pada H-7 dan tawarkan opsi perubahan jadwal (reschedule) fleksibel.",
            "Tim Reservasi",
        )
    return (
        "High Risk",
        "error",
        "Prioritas tinggi: lakukan konfirmasi proaktif H-14 & H-7, verifikasi pembayaran/deposit, dan masukkan ke daftar pertimbangan controlled overbooking.",
        "Revenue Manager & Tim Reservasi",
    )


if not MODEL_PATH.exists() or not META_PATH.exists():
    st.error("Model belum tersedia. Jalankan `python mining/export_model.py` terlebih dahulu.")
    st.stop()

model, meta, ml_results = load_artifacts()
cats = meta["categories"]
med = meta["external_medians"]
metrics = meta["metrics_test_2017"]

st.title("🏨 Prediksi Risiko Pembatalan Reservasi Hotel")
st.caption(
    f"**{meta['model_name']}** | Data Warehouse Lokal (`dw.fact_booking` + 9 Dimensi) | "
    f"Train: `{meta['train_rows']:,}` baris (Jul 2015–Des 2016) | Test: `{meta['test_rows']:,}` baris (Jan–Agu 2017)"
)

# Model metrics banner
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("ROC-AUC (Test 2017)", f"{metrics['roc_auc']:.4f}")
m2.metric("Recall", f"{metrics['recall']*100:.2f}%")
m3.metric("Precision", f"{metrics['precision']*100:.2f}%")
m4.metric("F1-Score", f"{metrics['f1_score']:.4f}")
m5.metric("Accuracy", f"{metrics['accuracy']*100:.2f}%")

tab_pred, tab_eval = st.tabs(["🔮 Simulasi Prediksi Reservasi", "📊 Evaluasi Model & Feature Importance"])

with tab_pred:
    st.markdown("Masukkan parameter reservasi baru untuk memprediksi **probabilitas pembatalan (`at-booking`)** dan potensi risiko pendapatan.")

    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)

        with c1:
            st.subheader("1. Detail Reservasi")
            hotel = st.selectbox("Tipe Hotel", cats["hotel"])
            market_segment = st.selectbox("Segmen Pasar", cats["market_segment"])
            distribution_channel = st.selectbox("Saluran Distribusi", cats["distribution_channel"])
            deposit_type = st.selectbox("Tipe Deposit", cats["deposit_type"])
            customer_type = st.selectbox("Tipe Pelanggan", cats["customer_type"])
            meal = st.selectbox("Paket Makan (Meal)", cats["meal"])
            reserved_room_type = st.selectbox("Tipe Kamar Dipesan", cats["reserved_room_type"])

        with c2:
            st.subheader("2. Waktu, Tamu & Tarif")
            lead_time = st.number_input("Lead Time (hari sebelum datang)", min_value=0, max_value=737, value=69)
            arrival_month_num = st.selectbox(
                "Bulan Kedatangan", list(range(1, 13)), index=6,
                format_func=lambda m: f"{m} - {MONTH_NAMES[m]}"
            )
            arrival_date_week_number = st.slider("Minggu ke- (1–53)", min_value=1, max_value=53, value=min(arrival_month_num * 4, 52))
            stays_in_weekend_nights = st.number_input("Malam Akhir Pekan", min_value=0, max_value=20, value=1)
            stays_in_week_nights = st.number_input("Malam Hari Kerja", min_value=0, max_value=50, value=2)
            adults = st.number_input("Jumlah Dewasa", min_value=0, max_value=20, value=2)
            children = st.number_input("Jumlah Anak", min_value=0, max_value=10, value=0)
            babies = st.number_input("Jumlah Bayi", min_value=0, max_value=10, value=0)
            adr = st.number_input("ADR / Tarif Harian (EUR)", min_value=0.0, max_value=1000.0, value=105.0, step=5.0)

        with c3:
            st.subheader("3. Riwayat & Faktor Eksternal DW")
            is_repeated_guest = st.checkbox("Tamu Berulang (Repeated Guest)", value=False)
            previous_cancellations = st.number_input("Pembatalan Sebelumnya", min_value=0, max_value=30, value=0)
            previous_bookings_not_canceled = st.number_input("Booking Sebelumnya Tidak Batal", min_value=0, max_value=75, value=0)
            required_car_parking_spaces = st.number_input("Permintaan Parkir Mobil", min_value=0, max_value=8, value=0)
            total_of_special_requests = st.number_input("Jumlah Permintaan Khusus", min_value=0, max_value=5, value=0)
            has_agent = st.checkbox("Melalui Agen (Has Agent)", value=True)
            has_company = st.checkbox("Booking Korporat (Has Company)", value=False)

            st.markdown("---")
            region = st.selectbox("Wilayah Negara Asal (Region)", cats["region"], index=cats["region"].index("Europe") if "Europe" in cats["region"] else 0)
            is_domestic = st.checkbox("Tamu Domestik Portugal (PRT)", value=False)
            distance_to_pt_km = st.number_input("Jarak Negara Asal ke Portugal (km)", min_value=0.0, max_value=20000.0, value=float(med["distance_to_pt_km"]))
            is_eurozone = st.checkbox("Mata Uang Eurozone (EUR)", value=True)
            fx_supported = st.checkbox("Kurs Didukung ECB (fx_supported)", value=True)
            fx_pct_change_30d = st.number_input("Perubahan Kurs 30 Hari (%)", min_value=-0.5, max_value=0.5, value=0.0, format="%.4f")
            is_rainy = st.checkbox("Perkiraan Hari Hujan (Open-Meteo)", value=False)
            is_pt_holiday = st.checkbox("Hari Libur Nasional Portugal", value=False)
            is_holiday_origin = st.checkbox("Hari Libur Negara Asal Tamu", value=False)
            holiday_supported = st.checkbox("Hari Libur Negara Didukung Nager.Date", value=True)

            with st.expander("Parameter Cuaca Lanjutan (Default = Median DW)"):
                temp_max = st.number_input("Suhu Maks (°C)", value=float(med["temp_max"]))
                temp_min = st.number_input("Suhu Min (°C)", value=float(med["temp_min"]))
                precipitation_sum = st.number_input("Curah Hujan (mm)", value=float(med["precipitation_sum"]))
                sunshine_duration = st.number_input("Durasi Sinar Matahari (detik)", value=float(med["sunshine_duration"]))
                wind_speed_max = st.number_input("Kecepatan Angin Maks (km/j)", value=float(med["wind_speed_max"]))

        submitted = st.form_submit_button("🔍 Prediksi Risiko Pembatalan", type="primary", use_container_width=True)

    if submitted:
        total_nights = int(stays_in_weekend_nights + stays_in_week_nights)
        total_guests = int(adults + children + babies)

        if total_nights <= 0 or total_guests <= 0:
            st.warning("Jumlah malam menginap (`total_nights`) dan jumlah tamu (`total_guests`) harus lebih dari 0.")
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
                "hotel": hotel,
                "meal": meal,
                "market_segment": market_segment,
                "distribution_channel": distribution_channel,
                "reserved_room_type": reserved_room_type,
                "deposit_type": deposit_type,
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
            band, level, action_text, owner = risk_info(prob)
            est_rev = adr * total_nights
            exp_loss = est_rev * prob

            st.markdown("---")
            st.subheader("Hasil Prediksi")
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Probabilitas Batal", f"{prob*100:.2f}%")
            r2.metric("Kategori Risiko", band)
            r3.metric("Estimasi Nilai Reservasi", f"EUR {est_rev:,.2f}")
            r4.metric("Expected Revenue at Risk", f"EUR {exp_loss:,.2f}")

            st.progress(min(max(prob, 0.0), 1.0))

            msg = f"**Rekomendasi Tindakan:** {action_text}\n\n**Penanggung Jawab (PIC):** {owner}"
            if level == "success":
                st.success(msg)
            elif level == "warning":
                st.warning(msg)
            else:
                st.error(msg)

            st.caption(
                "Catatan: Prediksi bersifat probabilistik (bukan kepastian). Gunakan bersama konteks bisnis dan metrik evaluasi model di tab sebelah."
            )

with tab_eval:
    if ml_results:
        st.subheader("Perbandingan Model & Ablation Study (Test Set 2017)")
        rows = []
        for suite_name, items in ml_results["experiments"].items():
            for it in items:
                rows.append({
                    "Skenario": suite_name,
                    "Model": it["model"],
                    "ROC-AUC": it["roc_auc"],
                    "Recall": it["recall"],
                    "Precision": it["precision"],
                    "F1-Score": it["f1_score"],
                    "Accuracy": it["accuracy"],
                })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        st.subheader("Top 15 Feature Importance (XGBoost At-Booking Full)")
        fi = pd.DataFrame(ml_results["top_15_feature_importance"]).set_index("feature")
        st.bar_chart(fi.sort_values("importance"))

        xgb_full = next(x for x in ml_results["experiments"]["at_booking_with_external"] if x["model"] == "XGBoost")
        cm = xgb_full["confusion_matrix"]
        st.subheader("Confusion Matrix — XGBoost At-Booking Full (n = 40.509)")
        cm_df = pd.DataFrame(
            [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]],
            index=["Aktual: Tidak Batal (0)", "Aktual: Batal (1)"],
            columns=["Prediksi: Tidak Batal (0)", "Prediksi: Batal (1)"],
        )
        st.table(cm_df)
        st.info(
            f"**Interpretasi Bisnis:** `FN = {cm['fn']:,}` (reservasi batal namun diprediksi aman) lebih merugikan dibanding "
            f"`FP = {cm['fp']:,}` (diprediksi batal namun ternyata hadir), karena FN menyebabkan kehilangan pendapatan kamar tanpa mitigasi."
        )
    else:
        st.warning("File `docs/ml_results.json` tidak ditemukan.")
