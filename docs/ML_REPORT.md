# Laporan Data Mining Prediktif — Klasifikasi Pembatalan Reservasi Hotel

> **Proyek:** Tugas Besar DW & BI (BBK3BAB3) — `TugasBesar-Kelas24-01-Kelompok12.pdf`  
> **Tanggal Eksekusi:** 7 Desember 2026  
> **Skrip Pipeline:** `mining/train_and_evaluate.py`  
> **Output Terstruktur:** `docs/ml_results.json` & `mining/predictions_hbd.csv`

---

## 1. Metodologi & Pencegahan *Data Leakage*

1. **Target Prediksi:** Klasifikasi biner `is_canceled` (`1` = Batal, `0` = Tidak Batal).
2. **Dataset Bersih:** **118.563** baris valid (setelah membuang baris dengan `total_guests = 0`, `total_nights = 0`, `adr < 0`, dan `adr > 1000` sesuai `docs/EDA_REPORT.md`).
3. **Time-Based Split (Sesuai Kondisi Dunia Nyata):**
   - **Train Set** (`arrival_date` Jul 2015 – Des 2016): **78.054** baris (tingkat batal: **36,44%**).
   - **Test Set** (`arrival_date` Jan 2017 – Agu 2017): **40.509** baris (tingkat batal: **38,83%**).
4. **Aturan Ketat Anti-*Data Leakage*:**
   - Kolom `reservation_status` dan `reservation_status_date` **dibuang total** dari semua eksperimen.
   - **Model Utama (`at-booking`):** Hanya memakai fitur yang diketahui saat tamu membuat reservasi (mengecualikan `assigned_room_type`, `booking_changes`, `days_in_waiting_list`, dan `room_changed`).
   - **Model Pembanding (`H-1`):** Menambahkan 4 fitur pasca-booking tersebut untuk skenario pemantauan operasional H-1 sebelum kedatangan.
5. **Penanganan Ketidakseimbangan Kelas:** Menggunakan `class_weight='balanced'` (Logistic Regression, Random Forest, LightGBM) dan `scale_pos_weight` (XGBoost).

---

## 2. Hasil Evaluasi & *Ablation Study* (Test Set 2017, n = 40.509)

### A. *Ablation Study*: Tanpa Fitur Eksternal vs Dengan Fitur Eksternal (`At-Booking`)

| Skenario Fitur | Model | ROC-AUC | Recall | Precision | F1-Score | Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Internal HBD Saja** | Logistic Regression | 0,8214 | 0,6808 | 0,6752 | 0,6780 | 0,7489 |
| **Internal HBD Saja** | Random Forest | 0,8456 | 0,5914 | 0,7578 | 0,6644 | 0,7680 |
| **Internal HBD Saja** | XGBoost | 0,8469 | 0,6561 | 0,7222 | 0,6876 | 0,7685 |
| **Internal HBD Saja** | LightGBM | 0,8452 | 0,6576 | 0,7274 | 0,6908 | 0,7714 |
| **Internal + Eksternal DW** | Logistic Regression | 0,8495 | 0,6738 | 0,7130 | 0,6929 | 0,7680 |
| **Internal + Eksternal DW** | Random Forest | 0,8609 | 0,6364 | **0,7748** | 0,6988 | **0,7870** |
| **Internal + Eksternal DW** | **XGBoost (Terbaik At-Booking)** | **0,8652** | **0,6626** | 0,7550 | **0,7058** | 0,7855 |
| **Internal + Eksternal DW** | LightGBM | 0,8605 | 0,6477 | 0,7605 | 0,6996 | 0,7840 |

**Temuan Kunci *Ablation Study*:**  
Integrasi fitur eksternal dari Data Warehouse (cuaca Open-Meteo, hari libur Nager.Date, kurs EUR Frankfurter, jarak & atribut negara asal) **meningkatkan ROC-AUC dan F1-Score pada keempat algoritma**:
- Logistic Regression: ROC-AUC **+0,0281** (`0,8214 → 0,8495`)
- Random Forest: ROC-AUC **+0,0153** (`0,8456 → 0,8609`)
- XGBoost: ROC-AUC **+0,0183** (`0,8469 → 0,8652`), F1-Score **+0,0182** (`0,6876 → 0,7058`)
- LightGBM: ROC-AUC **+0,0153** (`0,8452 → 0,8605`)

### B. Model Pembanding Operasional (`H-1` Pasca-Booking)

| Skenario | Model | ROC-AUC | Recall | Precision | F1-Score | Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **H-1 (Full + Pasca-Booking)** | Random Forest | 0,8700 | 0,6500 | **0,7790** | 0,7087 | 0,7925 |
| **H-1 (Full + Pasca-Booking)** | **XGBoost (Terbaik H-1)** | **0,8753** | **0,6873** | 0,7630 | **0,7232** | **0,7957** |
| **H-1 (Full + Pasca-Booking)** | LightGBM | 0,8688 | 0,6741 | 0,7656 | 0,7169 | 0,7933 |

Penambahan informasi perubahan kamar (`room_changed`, `assigned_room_type`), `booking_changes`, dan `days_in_waiting_list` pada skenario H-1 meningkatkan ROC-AUC XGBoost menjadi **0,8753** dan Recall menjadi **68,73%**.

---

## 3. Confusion Matrix Model Terbaik (`XGBoost At-Booking Full`)

Pada Test Set 2017 (`40.509` reservasi):
- **True Negative (TN):** `21.397` (diprediksi tidak batal, aktual tidak batal)
- **False Positive (FP):** `3.382` (diprediksi batal, aktual tidak batal)
- **False Negative (FN):** `5.308` (diprediksi tidak batal, aktual batal)
- **True Positive (TP):** `10.422` (diprediksi batal, aktual batal)

---

## 4. Top 15 *Feature Importance* (`XGBoost At-Booking Full`)

| Peringkat | Fitur | Kontribusi | Sumber |
| :---: | :--- | :---: | :--- |
| 1 | `deposit_type = Non Refund` | 41,27% | Internal HBD |
| 2 | `deposit_type = No Deposit` | 17,27% | Internal HBD |
| 3 | `market_segment = Online TA` | 5,23% | Internal HBD |
| 4 | `required_car_parking_spaces` | 5,20% | Internal HBD |
| 5 | `previous_cancellations` | 4,91% | Internal HBD |
| 6 | **`is_domestic`** | **2,27%** | **Eksternal DW (`dim_country`)** |
| 7 | `total_of_special_requests` | 1,87% | Internal HBD |
| 8 | **`distance_to_pt_km`** | **1,18%** | **Eksternal DW (`dim_country`)** |
| 9 | `customer_type = Transient` | 1,11% | Internal HBD |
| 10 | `hotel = Resort Hotel` | 0,86% | Internal HBD |
| 11 | **`fx_supported`** | **0,80%** | **Eksternal DW (`dim_fx`)** |
| 12 | `previous_bookings_not_canceled` | 0,74% | Internal HBD |
| 13 | `market_segment = Offline TA/TO` | 0,72% | Internal HBD |
| 14 | `region = Europe` | 0,68% | Eksternal DW (`dim_country`) |
| 15 | `hotel = City Hotel` | 0,67% | Internal HBD |

---

## 5. Distribusi *Risk Band* Prediksi (`mining/predictions_hbd.csv`)

Seluruh `118.563` reservasi diberi skor `cancel_probability` dan dikelompokkan ke dalam `cancel_risk_band` (`Low` < 0,30; `Medium` 0,30–0,5999; `High` ≥ 0,60):
- **Low Risk:** `62.368` reservasi (52,60%)
- **Medium Risk:** `17.007` reservasi (14,34%)
- **High Risk:** `39.188` reservasi (33,05%)

*Catatan Integrasi DW:* Setelah ETL Pentaho mengisi `dw.fact_booking`, jalankan perintah berikut untuk memperbarui kolom `cancel_probability` dan `cancel_risk_band` langsung di PostgreSQL:
```bash
.venv/bin/python mining/train_and_evaluate.py --source dw --write-db
```
