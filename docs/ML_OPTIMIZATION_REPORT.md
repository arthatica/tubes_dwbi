# Laporan Optimasi Model Data Mining Prediktif (Best-Practice Industri)

> **Proyek:** Tugas Besar Data Warehouse & Business Intelligence (BBK3BAB3) — Kelas 24-01 Kelompok 12  
> **Tanggal Eksekusi:** 22 Desember 2026  
> **Skrip Optimasi:** `mining/optimize_model.py` & `mining/features.py`  
> **Output Terstruktur:** `docs/ml_optimization_results.json`, `mining/model_metadata.json`, `mining/model_xgb_at_booking.joblib`  
> **Aplikasi Interaktif:** `mining/app_streamlit.py`

---

## 1. Ringkasan Eksekutif (*Before vs After*)

Optimasi dilakukan secara bertahap dan terkontrol terhadap model utama **XGBoost Classifier (`At-Booking Full`)** pada dataset bersih **118.563 reservasi** dengan skema **Locked Temporal Holdout (Test Set 2017, n = 40.509)** yang sama sekali tidak disentuh selama *feature engineering*, *hyperparameter tuning*, kalibrasi, maupun pemilihan *threshold*.

| Metrik Evaluasi (Locked Test Set 2017) | Baseline (`XGBoost spw, t=0,50`) | Model Final (`Tuned XGBoost + FE, t*=0,20`) | Perubahan | Catatan Objektif |
| :--- | :---: | :---: | :---: | :--- |
| **ROC-AUC** *(kualitas ranking)* | `0,8657` | **`0,8713`** | **`+0,0056`** | Membaik konsisten di data masa depan |
| **PR-AUC** *(precision-recall)* | `0,8222` | **`0,8251`** | **`+0,0029`** | Lebih baik pada kelas positif (batal) |
| **F1-Score** | `0,7076` | **`0,7309`** | **`+0,0233`** | Peningkatan signifikan |
| **Recall** *(deteksi pembatalan)* | `66,28%` | **`82,16%`** | **`+15,88%`** | Menangkap jauh lebih banyak kasus batal |
| **Precision** | **`75,89%`** | `65,82%` | `-10,07%` | *Trade-off* terukur akibat fokus tekan FN |
| **False Negative (FN)** *(batal lolos)* | `5.304` | **`2.807`** | **`-2.497 (-47,1%)`** | Risiko kehilangan pendapatan ditekan hampir setengah |
| **False Positive (FP)** *(alarm palsu)* | **`3.312`** | `6.711` | `+3.399` | Biaya konfirmasi email/telepon relatif murah |
| **Log-Loss** *(kualitas probabilitas)* | `0,4437` | **`0,4358`** | **`-0,0079`** | Probabilitas lebih akurat secara *likelihood* |
| **Brier Score** *(makin kecil makin baik)* | `0,1478` | **`0,1474`** | **`-0,0004`** | Sedikit membaik dibanding baseline |

> **Prinsip Anti-Overclaiming:** Seluruh peningkatan dan *trade-off* dilaporkan apa adanya. Penurunan *False Negative* sebesar 47,1% dibayar secara transparan oleh kenaikan *False Positive* (+3.399) dan penurunan *Precision* (-10,07%). Pada bisnis perhotelan, *trade-off* ini rasional karena biaya mitigasi (email/konfirmasi H-7) jauh lebih kecil daripada kehilangan pendapatan kamar akibat pembatalan tak terduga.

---

## 2. Protokol Validasi Temporal (*Strict Anti-Data-Leakage*)

Sesuai standar industri *time-series/tabular forecasting*, seluruh eksperimen mematuhi pembagian waktu kronologis ketat berdasarkan `arrival_date`:

1. **Train-All (`2015-07-01` – `2016-12-31`):** `78.054` baris (tingkat batal aktual: `36,44%`).
   - **TimeSeriesSplit (`n_splits=4`, expanding window):** Digunakan khusus untuk *hyperparameter tuning* agar evaluasi CV selalu memprediksi masa depan dari masa lalu.
   - **Train-Core (`2015-07-01` – `2016-09-30`):** `63.694` baris — digunakan untuk melatih model dasar saat uji kalibrasi & pencarian *threshold*.
   - **Temporal Validation (`2016-10-01` – `2016-12-31`):** `14.360` baris (tingkat batal: `38,59%`) — digunakan khusus untuk menguji kalibrasi probabilitas dan memilih *threshold* optimal $t^*$.
2. **Locked Test Set (`2017-01-01` – `2017-08-31`):** `40.509` baris (tingkat batal aktual: `38,83%`). **Terkunci penuh** hingga seluruh keputusan model selesai.

---

## 3. Log Eksperimen Optimasi Step-by-Step

### Step 0 — Reproduksi Baseline (`0_baseline_xgb_spw`)
- **Konfigurasi:** 40 fitur *at-booking* (Internal HBD + Eksternal DW), `XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.08, subsample=0.85, colsample_bytree=0.85, scale_pos_weight=1.744)`, threshold `0,50`.
- **Hasil Test 2017:** `ROC-AUC = 0,8657`, `PR-AUC = 0,8222`, `F1 = 0,7076`, `Recall = 66,28%`, `Precision = 75,89%`, `Brier = 0,1478`, `Log-Loss = 0,4437`, `ECE = 0,0554`, `FN = 5.304`.
- **Temuan teknis tambahan:** Ditemukan pula kerusakan header tidak sengaja pada `raw/hotel_bookings.csv` (`pip install -r requirements.txthotel`) dan perbedaan versi `scikit-learn` (`1.10.0` vs `1.9.1`) pada artefak model lama; keduanya telah dibersihkan.

---

### Step 1 — *Domain Feature Engineering* Bebas Leakage (`1_feature_engineering_xgb_spw`)
Menambahkan **9 fitur turunan deterministik** melalui transformer `DomainFeatureAdder` ([mining/features.py](file:///Users/kalingga/Dev/Telkom/SEM%2005/Tubes_DWBI/mining/features.py)) yang dihitung otomatis dari 40 input dasar (tanpa meminta input tambahan dari pengguna di Streamlit):
1. `estimated_revenue = adr × total_nights` (nilai ekonomi reservasi)
2. `adr_per_person = adr / total_guests` (tarif efektif per tamu)
3. `weekend_ratio = stays_in_weekend_nights / total_nights` (proporsi menginap akhir pekan vs hari kerja)
4. `prior_total_bookings = previous_cancellations + previous_bookings_not_canceled`
5. `prior_cancel_ratio = previous_cancellations / (prior_total_bookings + 1)` (rasio pembatalan historis ter-smooth)
6. `is_family = (children + babies > 0)` (indikator keluarga)
7. `month_sin` & `month_cos` (encoding siklikal musiman bulan kedatangan)
8. `lead_time_log = log1p(lead_time)` (stabilisasi distribusi *right-skewed* pada `lead_time`)

- **Hasil Test 2017:** `ROC-AUC` naik **`0,8657 → 0,8689`** (`+0,0032`), `F1` naik **`0,7076 → 0,7137`** (`+0,0061`), `Brier Score` membaik **`0,1478 → 0,1456`**, dan `ECE` membaik **`0,0554 → 0,0497`**. Seluruh metrik meningkat secara serentak.

---

### Step 2 — *Temporal CV Hyperparameter Tuning* & Uji *Ensemble* (`2a`, `2b`, `2c`)
Melakukan `RandomizedSearchCV` dengan **`TimeSeriesSplit(n_splits=4)`** (scoring `roc_auc`) pada dua algoritma *gradient boosting* utama menggunakan **Natural Prior (`scale_pos_weight = 1,0`)** serta regularisasi L1/L2:

- **2A. Tuned XGBoost (`2a_tuned_xgb_natural_prior`):**
  - *Best TimeSeriesSplit CV AUC:* `0,8825`
  - *Best Hyperparameters:* `max_depth=4`, `min_child_weight=5`, `learning_rate=0.05`, `n_estimators=300`, `subsample=0.85`, `colsample_bytree=0.85`, `reg_alpha=5.0`, `reg_lambda=10.0`, `gamma=0.1`.
  - **Insight regularisasi:** Pohon lebih dangkal (`max_depth=4` vs `6`) + penalti L1/L2 kuat (`reg_alpha=5,0`, `reg_lambda=10,0`) mengurangi *overfitting* pada pola 2015–2016 sehingga **ROC-AUC Test 2017 naik menjadi `0,8713`** (`+0,0056` dari baseline) dengan `Log-Loss` terbaik (`0,4358`).
- **2B. Tuned LightGBM (`2b_tuned_lgbm_natural_prior`):**
  - *Best TimeSeriesSplit CV AUC:* `0,8646` (`num_leaves=31`, `min_child_samples=40`, `learning_rate=0.03`, `n_estimators=450`, `reg_alpha=5.0`, `reg_lambda=10.0`, `colsample_bytree=0.65`, `subsample=0.85`).
  - **Hasil Test 2017:** `ROC-AUC = 0,8696`, `PR-AUC = 0,8244`.
- **2C. Soft-Voting Ensemble (`0,5 × XGBoost + 0,5 × LightGBM`):**
  - **Hasil Test 2017:** `ROC-AUC = 0,8717`, `PR-AUC = 0,8259`.
  - **Keputusan arsitektur:** Karena selisih *ensemble* terhadap *single Tuned XGBoost* sangat tipis (`+0,0004` AUC), **single Tuned XGBoost dipilih untuk produksi** demi kesederhanaan deployment, latensi rendah, dan dukungan *Exact TreeSHAP* native.

---

### Step 3 — Uji Kalibrasi Probabilitas & Temuan *Seasonal Drift* (`3a`, `3b`, `3c`)
Menguji kalibrasi pasca-pelatihan (*Platt Scaling / Sigmoid* dan *Isotonic Regression*) yang di-fit pada `Val Q4-2016` lalu dievaluasi pada `Test 2017`:

| Varian Uji Kalibrasi (Core Model) | ROC-AUC | Brier Score | Log-Loss | ECE (10-bin) | Mean Pred Prob (vs Aktual `0,3883`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Core Raw (`spw=1,0`, tanpa kalibrator) | `0,8663` | **`0,1505`** | **`0,4481`** | **`0,0685`** | `0,3274` |
| Platt Scaling (fit di Val Q4-2016) | `0,8663` | `0,1681` | `0,5610` | `0,1264` | `0,5147` *(overestimate)* |
| Isotonic Regression (fit di Val Q4-2016) | `0,8650` | `0,1630` | `0,4763` | `0,1201` | `0,5084` *(overestimate)* |

**Temuan Ilmiah Penting (*Honest Negative Result*):**
Kalibrasi pasca-pelatihan pada satu kuartal tunggal (`Q4-2016`) justru **memperburuk Brier Score dan ECE** pada `Jan–Agu 2017` karena adanya ***seasonal concept drift*** (pergeseran distribusi musim dingin vs musim panas dan pergeseran proporsi segmen `Online TA` di 2017). Oleh karena itu, **kalibrator pasca-pelatihan TIDAK dipaksakan ke produksi**. Model produksi tetap menggunakan **Tuned XGBoost Natural Prior (`Train-All`)** yang memiliki `Log-Loss` terendah (`0,4358`) dan `Brier Score` lebih baik dari baseline (`0,1474` vs `0,1478`).

---

### Step 4 — *Cost-Sensitive Threshold Optimization* (`4a`, `4b`)
Pemilihan ambang batas keputusan dilakukan **hanya pada `Val Q4-2016`** (tidak menyentuh Test 2017), dan menghasilkan threshold optimal **`t* = 0,20`** (Val F1 = `0,7392`). Berikut kurva *trade-off* operasional pada Test Set 2017 sebagai referensi pengambil keputusan:

| Threshold ($t$) | F1-Score | $F_{1.5}$-Score | Recall | Precision | Accuracy | FN *(Batal lolos)* | FP *(Alarm palsu)* | Profil Operasional |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`0,20` *(Terpilih via Val)*** | **`0,7309`** | **`0,7633`** | **`82,16%`** | `65,82%` | `76,50%` | **`2.807`** | `6.711` | Agresif proteksi pendapatan |
| `0,25` | `0,7291` | `0,7408` | `76,02%` | `70,05%` | `78,07%` | `3.772` | `5.112` | Seimbang (Recall & Precision ≥ 70%) |
| `0,30` | `0,7222` | `0,7212` | `71,96%` | `72,48%` | `78,50%` | `4.410` | `4.299` | Konservatif (tim reservasi terbatas) |
| `0,50` *(Default)* | `0,6844` | `0,6513` | `60,45%` | **`78,88%`** | `78,36%` | `6.222` | **`2.545`** | Terlalu pasif (banyak FN lolos) |

---

### Step 5 — *Explainability* Modern dengan *Exact TreeSHAP*
Menggunakan fitur native C++ XGBoost (`pred_contribs=True`) pada seluruh `40.509` baris Test Set 2017 untuk mendapatkan kontribusi global dan **arah pengaruh** yang objektif:

| Peringkat | Fitur | Mean `|SHAP|` | Kontribusi | Arah Pengaruh | Sumber |
| :---: | :--- | :---: | :---: | :--- | :--- |
| 1 | `deposit_type = Non Refund` | `0,7637` | `15,47%` | **Menaikkan risiko batal** | Internal HBD |
| 2 | **`distance_to_pt_km`** | **`0,7142`** | **`14,47%`** | **Menurunkan risiko batal** | **Eksternal DW (`dim_country`)** |
| 3 | `total_of_special_requests` | `0,6028` | `12,21%` | **Menurunkan risiko batal** | Internal HBD |
| 4 | `market_segment = Online TA` | `0,5212` | `10,56%` | **Menaikkan risiko batal** | Internal HBD |
| 5 | `lead_time` | `0,3410` | `6,91%` | **Menaikkan risiko batal** | Internal HBD |
| 6 | `required_car_parking_spaces` | `0,3175` | `6,43%` | **Menurunkan risiko batal** | Internal HBD |
| 7 | `customer_type = Transient` | `0,1951` | `3,95%` | **Menaikkan risiko batal** | Internal HBD |
| 8 | `adr` | `0,1694` | `3,43%` | **Menaikkan risiko batal** | Internal HBD |
| 9 | **`prior_cancel_ratio`** | **`0,1076`** | **`2,18%`** | **Menaikkan risiko batal** | **Engineered Feature (Baru)** |
| 10 | `deposit_type = No Deposit` | `0,1036` | `2,10%` | **Menurunkan risiko batal** | Internal HBD |
| 11 | **`is_domestic`** | **`0,1019`** | **`2,06%`** | **Menaikkan risiko batal** | **Eksternal DW (`dim_country`)** |
| 12 | `market_segment = Offline TA/TO` | `0,0864` | `1,75%` | **Menurunkan risiko batal** | Internal HBD |
| 13 | `arrival_date_week_number` | `0,0779` | `1,58%` | Non-linear / musiman | Internal HBD |
| 14 | `customer_type = Transient-Party` | `0,0700` | `1,42%` | **Menurunkan risiko batal** | Internal HBD |
| 15 | **`lead_time_log`** | **`0,0652`** | **`1,32%`** | **Menaikkan risiko batal** | **Engineered Feature (Baru)** |

**Validasi Nilai Data Warehouse & Feature Engineering:**
- Fitur eksternal DW (`distance_to_pt_km` di peringkat #2 dengan `14,47%` dan `is_domestic` di #11) terbukti menjadi pendorong utama keputusan model, bukan sekadar pelengkap.
- Dua fitur hasil *feature engineering* baru (`prior_cancel_ratio` dan `lead_time_log`) langsung masuk ke **Top 15 TreeSHAP**.
- Di aplikasi Streamlit (`mining/app_streamlit.py`), *Exact TreeSHAP* kini juga ditampilkan **per reservasi** (*local explanation*) agar pengguna awam dapat melihat langsung 5 alasan utama di balik skor risiko setiap simulasi.

---

## 4. Keterbatasan & Rekomendasi Pengembangan Lanjutan

1. **Temporal / Seasonal Drift:** Rata-rata probabilitas prediksi model (`0,3337`) sedikit lebih rendah dari tingkat pembatalan aktual 2017 (`0,3883`) karena tren pembatalan naik di 2017. Di lingkungan produksi nyata, diperlukan **monitoring drift bulanan** dan *retraining* berkala (*rolling window*).
2. **Ketiadaan Matriks Biaya Eksplisit:** Karena dataset tidak mencantumkan biaya operasional intervensi per reservasi, pemilihan threshold menggunakan metrik `F1` pada validasi. Jika manajemen hotel memiliki angka biaya aktual per panggilan/email vs margin kamar, threshold dapat disesuaikan langsung memakai *Expected Profit Maximization*.
3. **Verifikasi Artefak:** Seluruh pipeline, model (`model_xgb_at_booking.joblib`), metadata (`model_metadata.json`), dan aplikasi Streamlit (`app_streamlit.py`) telah diverifikasi berjalan bersih dengan **0 error** dan **0 warning** pada environment `.venv`.
