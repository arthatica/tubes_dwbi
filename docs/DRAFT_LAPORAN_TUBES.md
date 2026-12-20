# Draf Laporan Tugas Besar — BBK3BAB3 Data Warehouse dan Business Intelligence

> **Nama File Final PDF:** `TugasBesar-Kelas24-01-Kelompok12.pdf`  
> **Catatan Penggunaan:** Draf ini disusun mengikuti urutan resmi **Bab 1–9 pada lembar instruksi Tugas Besar BBK3BAB3**. Seluruh angka berasal dari eksekusi aktual pada dataset `raw/`, database `dw` (MariaDB/MySQL XAMPP), dan `docs/ml_results.json`. Bagian bertanda `[LENGKAPI ...]` tinggal diisi oleh tim.

---

## 1. SAMPUL (COVER)

Komponen wajib pada halaman sampul:
- **Judul Laporan:**  
  **ANALISIS DAN IMPLEMENTASI DATA WAREHOUSE, ETL, DATA MINING PREDIKTIF, SERTA DASHBOARD BUSINESS INTELLIGENCE UNTUK PENURUNAN PEMBATALAN RESERVASI DAN PERLINDUNGAN PENDAPATAN HOTEL (*HOTEL BOOKING DEMAND*)**
- **Subjudul / Jenis Tugas:** Tugas Besar Mata Kuliah Data Warehouse dan Business Intelligence (`BBK3BAB3`)
- **Identitas Mata Kuliah & Kampus:**
  - Mata Kuliah: Data Warehouse dan Business Intelligence (`BBK3BAB3`)
  - Program Studi / Fakultas: `[LENGKAPI: Program Studi & Fakultas]`
  - Universitas: Telkom University Jakarta
  - Dosen Pengampu: `[LENGKAPI: Nama Dosen]`
- **Identitas Kelompok:**
  - Kelas: `24-01`
  - Kelompok: `12`
  - Anggota Tim (4 Mahasiswa):
    1. `[LENGKAPI: Nama Anggota 1 — NIM]`
    2. `[LENGKAPI: Nama Anggota 2 — NIM]`
    3. `[LENGKAPI: Nama Anggota 3 — NIM]`
    4. `[LENGKAPI: Nama Anggota 4 — NIM]`
- **Tahun Akademik:** `2026` (Desember 2026)

---

## 2. PERUMUSAN OBJECTIVE, BALANCED SCORECARD, DAN KPI

### 2.1 Latar Belakang dan Pertanyaan Bisnis
Industri perhotelan menghadapi tantangan serius akibat tingginya tingkat pembatalan reservasi (*booking cancellation*) yang berdampak langsung pada hilangnya potensi pendapatan kamar dan ketidakpastian perencanaan operasional. Berdasarkan dataset *Hotel Booking Demand* (HBD) untuk dua hotel di Portugal (*City Hotel* di Lisbon dan *Resort Hotel* di Algarve), tingkat pembatalan historis mencapai **37,26%** pada data valid (`44.175` dari `118.563` reservasi).

**Pertanyaan Bisnis Utama:**  
*"Bagaimana pengelola hotel dapat menurunkan pembatalan reservasi dan melindungi pendapatan kamar, dengan memanfaatkan data booking yang diperkaya data cuaca harian, hari libur nasional, nilai tukar EUR, dan atribut negara asal tamu?"*

### 2.2 Pemilihan Perspektif Balanced Scorecard (BSC) dan Objective
- **Perspektif BSC Utama:** **Keuangan (*Financial Perspective*)** — berfokus pada perlindungan pendapatan kamar, pengendalian *revenue lost* akibat pembatalan, serta optimalisasi tarif harian (*Average Daily Rate* / ADR).
- **Perspektif BSC Pendamping:** **Pelanggan (*Customer Perspective*)** — berfokus pada pemahaman perilaku pembatalan berdasarkan segmen pasar, asal negara tamu, tipe deposit, dan lama menginap.
- **Strategic Objective:** Menurunkan tingkat pembatalan reservasi dan meminimalkan kehilangan pendapatan kamar melalui pemantauan KPI berbasis Data Warehouse serta deteksi dini reservasi berisiko batal tinggi menggunakan model prediktif.

### 2.3 Perumusan Key Performance Indicators (KPI) — Minimal 5 KPI
Karena data tahun 2017 berakhir pada bulan Agustus, evaluasi *Year-over-Year* (YoY) membandingkan periode setara **Januari–Agustus 2016** (sebagai *baseline*) dengan **Januari–Agustus 2017** (sebagai aktual periode evaluasi).

> **Catatan Metrik Proksi:** Karena dataset sumber tidak menyediakan kapasitas total kamar maupun biaya operasional/laba, `room_nights_sold` digunakan sebagai proksi volume penjualan kamar (bukan tingkat okupansi sejati), dan `estimated_revenue` digunakan sebagai proksi pendapatan kamar (bukan pendapatan akuntansi/laba bersih).

| No | Nama KPI | Perspektif BSC | Rumus Perhitungan (dari `dw.fact_booking`) | Baseline (Jan–Agu 2016) | Target | Arah |
| :---: | :--- | :---: | :--- | :---: | :---: | :---: |
| 1 | **Cancellation Rate** | Keuangan & Pelanggan | `SUM(is_canceled) / COUNT(*) × 100%` | `34,91%` | `≤ 30,00%` | Turun |
| 2 | **Average Daily Rate (ADR Non-Batal)** | Keuangan | `SUM(adr × total_nights) / SUM(total_nights)` (untuk `is_canceled = 0`) | `100,27` EUR | Naik `≥ 3%` (`≥ 103,28` EUR) | Naik |
| 3 | **Estimated Realized Revenue** *(proksi)* | Keuangan | `SUM(estimated_revenue)` (untuk `is_canceled = 0`) | `7.961.035,54` EUR | Tumbuh YoY (`> 0%`) | Naik |
| 4 | **Revenue Lost to Cancellation (%)** | Keuangan | `SUM(revenue_lost) / SUM(estimated_revenue) × 100%` | `37,28%` | `≤ 25,00%` | Turun |
| 5 | **Average Length of Stay (ALOS)** | Pelanggan | `AVG(total_nights)` (untuk `is_canceled = 0`) | `3,34` malam | `≥ 3,34` malam | Naik |
| 6 | **Room-Nights Sold** *(proksi volume)* | Keuangan & Pelanggan | `SUM(room_nights_sold)` | `79.393` malam | Tumbuh YoY (`> 0%`) | Naik |

---

## 3. ANALISIS SUMBER DATA

### 3.1 Sumber Data Utama
- **Dataset:** *Hotel Booking Demand* (`raw/hotel_bookings.csv`), bersumber dari Kaggle / publikasi ilmiah Antonio, de Almeida, & Nunes (2019), *Data in Brief*, Vol. 22, pp. 41–49 (`DOI: 10.1016/j.dib.2018.11.126`).
- **Cakupan Data Mentah:** **119.390 baris** reservasi, **32 kolom**, periode kedatangan **1 Juli 2015 – 31 Agustus 2017** (tanggal pemesanan paling awal **24 Juni 2013**).
  - *City Hotel* (Lisbon): **79.330** baris (`66,45%`).
  - *Resort Hotel* (Algarve): **40.060** baris (`33,55%`).

### 3.2 Sumber Data Pendukung (Eksternal)
Seluruh data pendukung ditarik secara *batch* ke folder `raw/` dan diintegrasikan ke dalam Data Warehouse:
1. **Open-Meteo Historical Weather API (ERA5)** (`raw/weather_daily.csv`, `1.586` baris): Data cuaca harian (*temp_max, temp_min, precipitation_sum, rain_sum, sunshine_duration, wind_speed_max, weather_code, is_rainy*) untuk koordinat Lisbon (`38.7223, -9.1393`) dan Algarve/Faro (`37.0194, -7.9304`). Cakupan kecocokan terhadap `arrival_date` HBD = **100%**.
2. **Nager.Date Public Holidays API** (`raw/holidays_2015_2017.csv`, `7.860` baris): Data hari libur nasional tahun 2015–2017. Mencakup **51 hari libur Portugal (`PT`)** secara penuh serta hari libur negara asal tamu (kecocokan **98,47%** setelah pemetaan kode `"CN" → "CHN"`).
3. **Frankfurter Currency API (ECB)** (`raw/fx_eur_daily.csv`, `63.011` baris): Kurs harian terhadap `EUR` periode `2013-01-02` s.d. `2017-08-31` dengan *forward-fill* pada akhir pekan/libur bank serta metrik perubahan 30 hari (`pct_change_30d`). Mencakup **100%** `booking_date` HBD.
4. **REST Countries (`mledoze/countries`)** (`raw/countries_dim.csv`, `250` baris): Atribut geografis, kode ISO-2/ISO-3, *region/subregion*, kode mata uang, *flag* `is_eurozone`, `is_domestic`, dan jarak ke Portugal (`distance_to_pt_km`).

### 3.3 Exploratory Data Analysis (EDA) & Temuan Kualitas Data
Berdasarkan eksekusi `scripts/run_eda.py` (terdokumentasi di `docs/EDA_REPORT.md`):
- **Baseline Mentah:** `44.224` batal (**37,04%**) vs `75.166` tidak batal (`62,96%`). *City Hotel* memiliki tingkat pembatalan lebih tinggi (**41,73%**) dibandingkan *Resort Hotel* (**27,76%**).
- **Analisis Duplikat (`31.994` baris / `26,80%`):**
  - **78,76%** baris duplikat berasal dari segmen **`Groups`** (`14.869` baris) dan **`Offline TA/TO`** (`10.330` baris), dengan tingkat pembatalan **63,13%** (vs **27,49%** pada baris unik).
  - **Keputusan Tim:** Baris duplikat **dipertahankan** karena pada sistem PMS sumber data, pemesanan rombongan/multi-kamar dicatat sebagai beberapa baris reservasi terpisah (1 baris = 1 kamar). Menghapus duplikat akan menghilangkan hampir 80% volume segmen grup dan mendistorsi metrik bisnis.
- **Isu Kualitas Data & Penanganan:**
  - `children` kosong/`NA` (`4` baris) → diisi `0`.
  - `country = "NULL"` (`488` baris) → dipetakan ke *unknown member* `"UNK"`; kode non-standar `"CN"` (`1.279` baris) → `"CHN"`, `"TMP"` (`3` baris) → `"TLS"`.
  - `agent = "NULL"` (`16.340` baris) & `company = "NULL"` (`112.593` baris) → bukan *missing value* (melainkan reservasi tanpa agen/korporat), diubah menjadi boolean `has_agent` / `has_company`.
  - Baris tidak valid dibuang (`827` baris total setelah memperhitungkan *overlap*): `total_guests = 0` (`180` baris), `total_nights = 0` (`715` baris), `adr < 0` (`1` baris: `-6,38`), dan `adr > 1000` (`1` baris: `5.400,00`) → menyisakan **`118.563`** baris valid.
  - `adr = 0` (`1.959` baris) → dipertahankan karena merepresentasikan segmen *Complementary* / promo khusus.
- **Pola Anomali Penting & Keterbatasan Data:**
  - `deposit_type = "Non Refund"` memiliki tingkat pembatalan **99,36%** (`14.494` dari `14.587` reservasi).
  - Kolom `reservation_status` dan `reservation_status_date` merupakan *data leakage* dan wajib dikecualikan dari fitur model prediksi.
  - **Keterbatasan:** (1) Data hanya mencakup 2 hotel di Portugal tahun 2015–2017; (2) Tidak ada data kapasitas kamar; (3) Tidak ada ID pelanggan unik, biaya operasional, maupun laba bersih.

`[LENGKAPI: Tambahkan 1–2 grafik ringkasan EDA jika diinginkan]`

---

## 4. STAR SCHEMA

### 4.1 Rancangan Konseptual Star Schema
Data Warehouse dirancang menggunakan arsitektur **Star Schema** pada database `dw` (MariaDB/MySQL di XAMPP, mengadaptasi skema awal PostgreSQL), terdiri atas **1 tabel fakta** (`dw.fact_booking`) dan **9 tabel dimensi** (`dw.dim_*`).

`[LENGKAPI: Tempelkan gambar Export PNG ER Diagram Star Schema dari DBeaver di sini]`

### 4.2 Tabel Fakta (`dw.fact_booking`)
- **Grain:** 1 baris = 1 reservasi kamar valid (`118.563` baris).
- **Primary Key:** `booking_key` (`BIGINT AUTO_INCREMENT`).
- **Foreign Keys (11 FK, termasuk 3 Role-Playing ke `dim_date`):**
  `arrival_date_key`, `booking_date_key`, `status_date_key`, `hotel_key`, `country_key`, `channel_key`, `booking_terms_key`, `room_key`, `weather_key`, `origin_holiday_key`, `fx_key`.
- **Measures:**
  - *Original Measures:* `is_canceled`, `lead_time`, `stays_in_weekend_nights`, `stays_in_week_nights`, `adults`, `children`, `babies`, `adr`, `booking_changes`, `days_in_waiting_list`, `required_car_parking_spaces`, `total_of_special_requests`, `previous_cancellations`, `previous_bookings_not_canceled`.
  - *Derived Measures:* `total_nights`, `total_guests`, `estimated_revenue` (`adr × total_nights`), `revenue_lost` (`estimated_revenue` jika batal, else `0`), `room_nights_sold` (`total_nights` jika tidak batal, else `0`).
  - *Mining Output Columns:* `cancel_probability`, `cancel_risk_band` (`Low` / `Medium` / `High`).

### 4.3 Tabel Dimensi (`dw.dim_*`)

| No | Tabel Dimensi | Grain / Peran | Atribut Utama | Jumlah Baris |
| :---: | :--- | :--- | :--- | :---: |
| 1 | `dw.dim_date` | *Role-playing dimension* (`arrival`, `booking`, `status` date; `2013-06-24` s.d. `2017-12-31` + `-1`) | `date_key`, `full_date`, `day_of_week`, `month_num`, `quarter_num`, `year_num`, `season`, `is_weekend`, `is_pt_holiday`, `pt_holiday_name`, `is_long_weekend` | `1.653` |
| 2 | `dw.dim_hotel` | Profil & lokasi hotel (+ `-1`) | `hotel_type`, `hotel_name`, `city`, `latitude`, `longitude` | `3` |
| 3 | `dw.dim_country` | Negara asal tamu (+ `-1` `UNK`) | `iso3`, `iso2`, `country_name`, `region`, `subregion`, `currency_code`, `distance_to_pt_km`, `is_domestic`, `is_eurozone`, `holiday_supported`, `fx_supported` | `250` |
| 4 | `dw.dim_channel` | Saluran distribusi & keagenan (+ `-1`) | `market_segment`, `distribution_channel`, `has_agent`, `has_company` | `75` |
| 5 | `dw.dim_booking_terms` | Ketentuan pemesanan (+ `-1`) | `deposit_type`, `customer_type`, `meal`, `is_repeated_guest` | `58` |
| 6 | `dw.dim_room` | Tipe kamar pesan vs aktual (+ `-1`) | `reserved_room_type`, `assigned_room_type`, `room_changed` | `76` |
| 7 | `dw.dim_weather` | Cuaca harian per hotel (+ `-1`) | `weather_date`, `hotel_type`, `temp_max`, `temp_min`, `precipitation_sum`, `rain_sum`, `sunshine_duration`, `wind_speed_max`, `weather_code`, `is_rainy` | `1.587` |
| 8 | `dw.dim_origin_holiday` | Hari libur negara asal tamu (+ `-1`) | `holiday_date`, `country_iso3`, `is_holiday_origin`, `holiday_name`, `holiday_supported` | `7.685` |
| 9 | `dw.dim_fx` | Nilai tukar harian terhadap EUR (+ `-1`) | `fx_date`, `currency_code`, `rate_to_eur`, `pct_change_30d`, `fx_supported` | `63.012` |

### 4.4 Implementasi DDL pada RDBMS
Skrip DDL diimplementasikan pada MariaDB/MySQL (XAMPP) melalui file `sql/02_ddl_stg_and_dw_mysql.sql` (mengadaptasi `sql/01_ddl_stg_and_dw.sql`) yang membentuk database `stg` (5 tabel *staging*) dan `dw` (9 tabel dimensi + 1 tabel fakta beserta 11 *foreign key constraint* dan 8 *index*).

`[LENGKAPI: Cuplikan DDL utama / screenshot eksekusi DDL berhasil di DBeaver]`

---

## 5. IMPLEMENTASI ETL (PENTAHO DATA INTEGRATION)

### 5.1 Arsitektur & Orkestrasi Job ETL
Proses ETL dibangun menggunakan **Pentaho Data Integration (PDI / Spoon) 10.2** dengan koneksi JDBC MySQL (`XAMPP_DWBI` ke `localhost:3306`) dan diorkestrasi oleh 1 Job utama `etl/00_main_etl_job.kjb` secara *truncate-and-load* (*idempotent*):
1. **Truncate DW Tables:** Mengosongkan `dw.fact_booking` dan seluruh `dw.dim_*` sebelum load ulang.
2. **Tahap Staging (`01_stg_*.ktr`, 5 transformasi):** Membaca 5 file CSV lokal di `raw/` (`hotel_bookings.csv`, `weather_daily.csv`, `fx_eur_daily.csv`, `holidays_2015_2017.csv`, `countries_dim.csv`) ke skema `stg.*` (*step* `Parse Scientific Numbers` ditambahkan pada `01_stg_fx.ktr` untuk menangani notasi ilmiah seperti `-6.8e-05`).
3. **Tahap Dimensi (`02_dim_*.ktr`, 9 transformasi):** Memuat seluruh tabel dimensi beserta *unknown member* (`-1`) agar tidak ada *orphan foreign key*.
4. **Tahap Fakta (`03_fact_booking.ktr`):** Membaca `stg.stg_hbd` (mempertahankan duplikat pemesanan grup), melakukan *cleansing*, menyaring `827` baris invalid lewat step `Filter Valid Bookings` (`total_guests > 0`, `total_nights > 0`, `0 <= adr <= 1000`), menghitung *derived measures*, melakukan 11 `Database lookup` ke seluruh tabel dimensi, dan menulis **`118.563`** baris bersih ke `dw.fact_booking`.
5. **Data Quality Check:** Memverifikasi rekonsiliasi jumlah baris dan 0 *orphan FK*.

`[LENGKAPI: Screenshot 00_main_etl_job.kjb di Pentaho Spoon]`  
`[LENGKAPI: Screenshot 01_stg_hbd.ktr & 03_fact_booking.ktr di Pentaho Spoon]`  
`[LENGKAPI: Screenshot Log Eksekusi Sukses di Spoon]`

### 5.2 Hasil Data Quality (DQ) Check
- Rekonsiliasi baris: `119.390` (`stg.stg_hbd`) − `827` (disaring) = **`118.563`** (`dw.fact_booking`).
- *Orphan Foreign Key*: **0** pada seluruh 11 kolom FK.
- Baris invalid (`total_guests <= 0`, `total_nights <= 0`, `adr < 0`, `adr > 1000`) di `dw.fact_booking`: **0**.
- Rentang `arrival_date`: `2015-07-01` s.d. `2017-08-31`.

`[LENGKAPI: Screenshot hasil query DQ Check (Query 2A & 2B) dari DBeaver]`

### 5.3 Implementasi Operasi OLAP Multidimensi
Lima operasi OLAP inti (ditambah *Drill-Through*) diimplementasikan dalam **`sql/03_olap_queries.sql`** pada database `dw` (hasil lengkap tersimpan di **`docs/OLAP_REPORT.md`**):
- **Roll-Up (Harian → Tahunan):** *Revenue Lost %* meningkat dari `33,83%` (2015) → `38,14%` (2016) → **`42,41%`** (2017 Jan–Agu).
- **Drill-Down (Tahun → Kuartal → Bulan):** Dari 20 bulan (2016–2017), hanya **Januari 2016 (`24,94%`)** yang mencapai target `≤ 30%`; puncak pembatalan terjadi di **Q2 2017 (`43,29% – 43,89%`)**.
- **Slice (Khusus Tahun 2017):** Penyumbang *revenue lost* terbesar adalah **`Online TA` (`5,05 juta EUR`, `40,98%` batal)**; hanya `Direct`, `Corporate`, `Aviation`, dan `Complementary` yang mencapai target `≤ 30%`.
- **Dice (2017 + `City Hotel` + Segmen Utama + Deposit + Cuaca):** Seluruh reservasi **`Non Refund`** di `City Hotel` 2017 mencatat pembatalan **`100,00%`**.
- **Pivot (Baris Tahun → Kolom `market_segment`):** Tingkat batal `Online TA` melonjak dari `27,02%` (2015) → `34,15%` (2016) → **`40,98%`** (2017).
- **Drill-Through (Top 15 `High Risk` 2017):** **14 dari 15 (93,3%)** reservasi bernilai terbesar yang ditandai `High Risk` oleh model benar-benar berakhir batal.

`[LENGKAPI: Screenshot hasil eksekusi query OLAP dari DBeaver]`

---

## 6. IMPLEMENTASI DATA MINING

### 6.1 Metodologi, Pencegahan Data Leakage, dan Pembagian Data
- **Target Prediksi:** Klasifikasi biner `is_canceled` (`1` = Batal, `0` = Tidak Batal) pada `118.563` reservasi bersih dari `dw.fact_booking`.
- **Pencegahan *Data Leakage*:**
  - Kolom `reservation_status` dan `reservation_status_date` dibuang total.
  - **Model Utama (`at-booking`):** Hanya memakai fitur yang tersedia saat tamu melakukan pemesanan (mengecualikan `assigned_room_type`, `booking_changes`, `days_in_waiting_list`, dan `room_changed`).
  - **Model Pembanding (`H-1`):** Menambahkan 4 fitur pasca-pemesanan tersebut untuk skenario pemantauan H-1 sebelum kedatangan.
- **Time-Based Split:**
  - **Train Set** (`arrival_date` Jul 2015 – Des 2016): **`78.054`** baris (tingkat batal: **36,44%**).
  - **Test Set** (`arrival_date` Jan 2017 – Agu 2017): **`40.509`** baris (tingkat batal: **38,83%**).
- **Penanganan Ketidakseimbangan Kelas:** `class_weight='balanced'` (Logistic Regression, Random Forest, LightGBM) dan `scale_pos_weight` (XGBoost).

### 6.2 Hasil Evaluasi Model & Ablation Study (Test Set 2017, n = 40.509)

| Skenario Fitur | Model | ROC-AUC | Recall | Precision | F1-Score | Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Internal HBD Saja (`At-Booking`) | Logistic Regression | `0,8213` | `0,6821` | `0,6745` | `0,6783` | `0,7487` |
| Internal HBD Saja (`At-Booking`) | Random Forest | `0,8489` | `0,5955` | `0,7564` | `0,6664` | `0,7684` |
| Internal HBD Saja (`At-Booking`) | XGBoost | `0,8499` | `0,6626` | `0,7214` | `0,6907` | `0,7696` |
| Internal HBD Saja (`At-Booking`) | LightGBM | `0,8467` | `0,6632` | `0,7272` | `0,6937` | `0,7726` |
| Internal + Eksternal DW (`At-Booking`) | Logistic Regression | `0,8493` | `0,6779` | `0,7121` | `0,6945` | `0,7685` |
| Internal + Eksternal DW (`At-Booking`) | Random Forest | `0,8613` | `0,6358` | **`0,7747`** | `0,6984` | `0,7868` |
| **Internal + Eksternal DW (`At-Booking`)** | **XGBoost (Terbaik Utama)** | **`0,8664`** | `0,6745` | `0,7514` | **`0,7109`** | **`0,7870`** |
| Internal + Eksternal DW (`At-Booking`) | LightGBM | `0,8608` | `0,6541` | `0,7574` | `0,7020` | `0,7843` |
| H-1 Pasca-Booking (`Comparison`) | Random Forest | `0,8714` | `0,6500` | **`0,7820`** | `0,7099` | `0,7937` |
| **H-1 Pasca-Booking (`Comparison`)** | **XGBoost (Terbaik H-1)** | **`0,8752`** | **`0,6876`** | `0,7606` | **`0,7223`** | **`0,7947`** |
| H-1 Pasca-Booking (`Comparison`) | LightGBM | `0,8711` | `0,6764` | `0,7638` | `0,7174` | `0,7931` |

- **Temuan *Ablation Study*:** Penambahan fitur eksternal DW meningkatkan ROC-AUC pada seluruh algoritma (XGBoost naik `+0,0165` dari `0,8499 → 0,8664`, Logistic Regression naik `+0,0280`).
- **Confusion Matrix XGBoost `At-Booking Full` (Test Set 2017):** `TN = 21.269`, `FP = 3.510`, `FN = 5.120`, `TP = 10.610`. Secara bisnis, **False Negative (`FN = 5.120`) lebih merugikan dibanding False Positive (`FP = 3.510`)** karena reservasi yang diprediksi aman namun ternyata batal mengakibatkan kehilangan pendapatan kamar tanpa sempat diantisipasi (inilah alasan metrik *Recall* dan *ROC-AUC* penting).
- **Faktor Prediktor Utama (*Feature Importance*):** `deposit_type` (`No Deposit` 38,23%, `Non Refund` 26,89%), `required_car_parking_spaces` (4,15%), `is_domestic` (3,84% — fitur eksternal DW), `previous_cancellations` (3,68%), `market_segment = Online TA` (3,53%), serta fitur eksternal lain seperti `distance_to_pt_km` dan `is_eurozone`.

### 6.3 Integrasi Skor Risiko ke Data Warehouse (`dw.fact_booking`)
Hasil probabilitas pembatalan ditulis kembali (*write-back*) ke seluruh `118.563` baris pada `dw.fact_booking`:
- **Low Risk (`< 0,30`):** `61.857` reservasi — tingkat pembatalan aktual **`6,67%`**
- **Medium Risk (`0,30 – 0,5999`):** `17.425` reservasi — tingkat pembatalan aktual **`36,67%`**
- **High Risk (`≥ 0,60`):** `39.281` reservasi — tingkat pembatalan aktual **`85,69%`**

### 6.4 Deployment Model Prediktif dengan Streamlit
Selain menulis skor risiko kembali ke `dw.fact_booking`, model terbaik **XGBoost `At-Booking Full`** diekspor ke `mining/model_xgb_at_booking.joblib` dan di-*deploy* sebagai aplikasi web interaktif menggunakan **Streamlit** (`mining/app_streamlit.py`). Pengguna dapat memasukkan parameter reservasi baru secara dinamis (detail hotel, `lead_time`, `deposit_type`, `market_segment`, `adr`, negara asal, status hujan, hari libur, dan kurs EUR) untuk memperoleh:
- Probabilitas pembatalan (`cancel_probability`) & kategori risiko (`Low`/`Medium`/`High`).
- Estimasi nilai reservasi & *expected revenue at risk*.
- Rekomendasi tindakan operasional beserta penanggung jawab (PIC).

`[LENGKAPI: Screenshot tampilan aplikasi Streamlit (form input & hasil prediksi)]`

---

## 7. PERANCANGAN DASHBOARD KPI

### 7.1 Tautan Dashboard Online & Desain 1 Halaman (Looker Studio)
- **Link Dashboard Publik:** `[LENGKAPI: Tempelkan URL Looker Studio yang sudah diuji di mode Incognito]`
- **Konsep Desain (*Single-Screen Paradigm* & Hierarki *F-Pattern*):** Seluruh KPI deskriptif (*lagging*), tren pendapatan, faktor pembatalan, distribusi risiko prediktif (*leading* + catatan akurasi model XGBoost), dan rekomendasi eksekutif disajikan dalam **1 halaman utuh (16:9 widescreen, tanpa *scrolling*)** dengan warna semantik konsisten (hijau = tercapai, merah = peringatan/tidak tercapai).

`[LENGKAPI: Screenshot 1 halaman penuh Dashboard Looker Studio]`

### 7.2 Evaluasi Status Pencapaian KPI (Periode Evaluasi Jan–Agu 2017 vs Baseline Jan–Agu 2016)

| No | KPI | Baseline (Jan–Agu 2016) | Target | Aktual (Jan–Agu 2017) | Status |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 1 | **Cancellation Rate** | `34,91%` | `≤ 30,00%` | **`38,83%`** (`+3,92 pp`) | **Tidak Tercapai** |
| 2 | **ADR (Non-Batal)** | `100,27` EUR | `≥ +3%` (`≥ 103,28` EUR) | **`113,14` EUR** (`+12,84%`) | **Tercapai** |
| 3 | **Estimated Realized Revenue** *(proksi)* | `7.961.035,54` EUR | Tumbuh YoY (`> 0%`) | **`9.808.729,64` EUR** (`+23,21%`) | **Tercapai** |
| 4 | **Revenue Lost to Cancellation (%)** | `37,28%` | `≤ 25,00%` | **`42,41%`** (`+5,13 pp`) | **Tidak Tercapai** |
| 5 | **Average Length of Stay (ALOS)** | `3,34` malam | `≥ 3,34` malam | **`3,50` malam** | **Tercapai** |
| 6 | **Room-Nights Sold** *(proksi volume)* | `79.393` malam | Tumbuh YoY (`> 0%`) | **`86.694` malam** (`+9,20%`) | **Tercapai** |

### 7.3 Rekomendasi Strategis untuk Tim Eksekutif (Beserta *Action Owner*)
1. **Audit & Pengetatan Kebijakan Deposit `Non Refund` dan Segmen `Groups` *(PIC: Revenue Manager & Finance)*:** Karena `Non Refund` memiliki tingkat pembatalan historis `99,36%` (`100%` di `City Hotel` 2017) dan segmen `Groups` mencapai `58,26%` di 2017, wajibkan pembayaran uang muka terverifikasi saat *booking* (bukan sekadar status PMS) dan skema termin pembayaran bertahap untuk pemesanan grup.
2. **Intervensi Proaktif Berbasis `cancel_risk_band = High` *(PIC: Tim Reservasi)*:** Fokuskan konfirmasi ulang otomatis pada H-14 dan H-7 sebelum kedatangan terhadap **`39.281` reservasi `High Risk`** (85,69% terbukti batal), serta tawarkan opsi *reschedule* fleksibel dibandingkan pembatalan penuh.
3. **Strategi *Controlled Overbooking* *(PIC: Revenue Manager)*:** Manfaatkan skor `cancel_probability` tingkat reservasi untuk mengatur batas *overbooking* terukur pada puncak Q2–Q3 (*Summer*) di *City Hotel* (tingkat batal `41,73%`).
4. **Penyesuaian Kanal & Paket Domestik/Internasional *(PIC: Tim Marketing & Sales)*:** Dorong konversi kanal `Direct` (batal hanya `15,60%` di 2017) dibandingkan `Online TA` (`40,98%`) melalui *benefit* langsung seperti parkir gratis atau jaminan *special request*.

---

## 8. PEMBAGIAN TUGAS ANGGOTA TIM

`[LENGKAPI: Sesuaikan nama & kontribusi aktual ke-4 anggota tim]`

| Anggota | Nama & NIM | Peran & Tanggung Jawab |
| :--- | :--- | :--- |
| Anggota 1 | `[Nama — NIM]` | Penarikan API REST Countries, pengunduhan HBD, EDA, dan perancangan skema Star Schema / DDL |
| Anggota 2 | `[Nama — NIM]` | Penarikan API Frankfurter FX, implementasi ETL Pentaho PDI (`.ktr` & `.kjb`), dan Data Quality Check |
| Anggota 3 | `[Nama — NIM]` | Penarikan API Nager.Date Holidays, implementasi pipeline Data Mining (XGBoost/LightGBM) & write-back DW |
| Anggota 4 | `[Nama — NIM]` | Penarikan API Open-Meteo Weather, perumusan BSC/KPI, pembuatan Dashboard Looker Studio, dan penyusunan Laporan |

---

## 9. LAMPIRAN BUKTI PENGGUNAAN AI

### 9.1 Tahapan Pengerjaan yang Dibantu AI
- Pembuatan skrip penarikan API pendukung (`scripts/fetch_*.py`) dan skrip EDA (`scripts/run_eda.py`).
- Perancangan arsitektur Star Schema, adaptasi DDL ke MySQL/MariaDB (`sql/02_ddl_stg_and_dw_mysql.sql`), dan perumusan query *Data Quality Check*.
- Pembuatan dan *debugging* transformasi & job Pentaho PDI (`etl/*.ktr`, `etl/00_main_etl_job.kjb`).
- Pengembangan serta penyesuaian skrip Data Mining (`mining/train_and_evaluate.py`) untuk mendukung *write-back* ke DW MySQL.
- Perumusan KPI Scorecard, rekomendasi eksekutif, dan struktur laporan.

### 9.2 Tautan / File Ekspor Percakapan AI
`[LENGKAPI: Lampirkan link percakapan AI dan/atau file HTML hasil ekspor percakapan selama pengerjaan]`
