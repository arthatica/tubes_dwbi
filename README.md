# Tugas Besar DW & BI (BBK3BAB3) — Kelas 24-01 Kelompok 12

**Topik:** Penurunan Pembatalan Reservasi & Perlindungan Pendapatan Hotel (*Hotel Booking Demand*) yang Diperkaya Data Cuaca, Hari Libur Nasional, Kurs EUR, dan Atribut Negara Asal Tamu.

---

## Struktur Folder

```text
Tubes_DWBI/
├── DECISION_LOG.md            # Keputusan tim (§2)
├── README.md                  # Panduan setup & kolaborasi tim
├── raw/                       # Data mentah lokal (Kaggle HBD + 4 API pendukung)
├── scripts/                   # Skrip batch penarikan API & EDA
│   ├── fetch_countries.py     # Anggota A: REST Countries (mledoze/countries)
│   ├── fetch_fx.py            # Anggota B: Frankfurter ECB (2013-2017, forward-fill)
│   ├── fetch_holidays.py      # Anggota C: Nager.Date (2015-2017, 204 negara)
│   ├── fetch_weather.py       # Anggota D: Open-Meteo ERA5 (Lisbon & Algarve)
│   └── run_eda.py             # EDA & verifikasi integrasi lintas dataset
├── sql/
│   └── 01_ddl_stg_and_dw.sql  # DDL PostgreSQL (skema stg & dw Star Schema)
├── etl/                       # Folder kerja Pentaho PDI (.ktr & .kjb)
├── mining/                    # Pipeline Data Mining / Machine Learning (Python)
├── docs/                      # Laporan EDA, hasil evaluasi ML, dll.
└── tools/                     # Driver JDBC PostgreSQL (postgresql-42.7.4.jar)
```

---

## 1. Setup Environment (PostgreSQL + Pentaho PDI)

### A. PostgreSQL 16
1. **macOS (Homebrew):**
   ```bash
   brew install postgresql@16
   brew services start postgresql@16
   ```
   *(Binary `psql` berada di `/opt/homebrew/opt/postgresql@16/bin/psql`)*
2. **Buat database & jalankan DDL:**
   ```bash
   createdb dwbi_hotel
   psql -d dwbi_hotel -f sql/01_ddl_stg_and_dw.sql
   ```
   *(Di Windows/pgAdmin: buat database `dwbi_hotel`, lalu jalankan `sql/01_ddl_stg_and_dw.sql` via Query Tool).*

### B. Pentaho Data Integration (PDI / Spoon)
1. Unduh & ekstrak **Pentaho PDI Community Edition** di laptop masing-masing (tidak di-commit ke Git).
2. **Salin (copy)** file `tools/postgresql-42.7.4.jar` ke dalam folder `data-integration/lib/` milik Pentaho PDI.
3. Buat koneksi database di Spoon ke PostgreSQL (`localhost:5432`, database `dwbi_hotel`).
4. **Penting agar portabel:** Gunakan path relatif `${Internal.Entry.Current.Directory}/../raw/<nama_file>` saat membaca CSV di folder `raw/`.

---

## 2. Panduan Tugas ETL Pentaho PDI (Untuk Anggota B)

Simpan seluruh file `.ktr` dan `.kjb` di folder `etl/`. Ikuti aturan *cleansing* hasil verifikasi di [docs/EDA_REPORT.md](docs/EDA_REPORT.md):

1. **Staging (`stg.*`):** Truncate & load dari `raw/` ke `stg_hbd`, `stg_weather`, `stg_fx`, `stg_holiday`, `stg_country`.
2. **Aturan Cleansing HBD (`stg_hbd` → `dw.fact_booking`):**
   - **Duplikat:** **Pertahankan** seluruh baris sesuai [DECISION_LOG.md](DECISION_LOG.md) (mencerminkan pemesanan grup/multi-kamar).
   - `children` kosong/`NA` → `0`.
   - `country`: `"CN"` → `"CHN"`, `"TMP"` → `"TLS"`, `"NULL"`/kosong → `"UNK"`.
   - `agent` / `company` bernilai `"NULL"` → ubah ke boolean `has_agent` / `has_company`.
   - **Buang baris tidak valid:** `total_guests = 0` (180 baris), `total_nights = 0` (715 baris), `adr < 0` (1 baris), `adr > 1000` (1 baris).
   - Bentuk `arrival_date` dan `booking_date = arrival_date - lead_time`.
3. **Orkestrasi:** Buat 1 Job utama (`.kjb`) yang bersifat *truncate-and-load* (load seluruh `dw.dim_*` terlebih dahulu beserta *unknown member* `-1`, lalu `dw.fact_booking`).
4. **Bukti Wajib Laporan:** Screenshot setiap `.ktr` dan `.kjb`, log eksekusi sukses di Spoon, dan hasil query SQL *Data Quality Check* (0 orphan FK, rekonsiliasi jumlah baris).

---

## 3. Panduan Menjalankan Data Mining (Python)

Lihat skrip dan dokumentasi di folder `mining/` serta hasil evaluasi di `docs/ML_REPORT.md`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install pandas numpy scikit-learn xgboost lightgbm psycopg2-binary sqlalchemy
python3 mining/train_and_evaluate.py --source raw
```
*(Setelah ETL Pentaho selesai mengisi PostgreSQL, jalankan dengan `--source dw --write-db` untuk sinkronisasi penuh dengan `dw.fact_booking`).*
