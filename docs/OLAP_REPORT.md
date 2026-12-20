# Laporan Operasi OLAP Multidimensi — `dw` (Hotel Booking Demand)

> **File Query:** `sql/03_olap_queries.sql`  
> **Database:** `dw` (MariaDB/MySQL XAMPP — Star Schema `dw.fact_booking` + 9 `dw.dim_*`)  
> **Acuan Materi:** `Week 6 - OLAP, SCD, Cloud DW.pdf` & `MODUL 2 DWBI.pdf`

---

## 1. ROLL-UP (Harian → Tahunan)
| Tahun | Total Booking | Total Batal | Cancellation Rate (%) | ADR Non-Batal | Realized Revenue | Revenue Lost | Revenue Lost (%) | ALOS (mlm) | Room-Nights Sold |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 2015 | 21.820 | 8.140 | 37,31% | 93,60 | 4.511.541,11 | 2.306.557,45 | 33,83% | 3,52 | 48.198 |
| 2016 | 56.234 | 20.305 | 36,11% | 97,72 | 11.666.705,28 | 7.191.699,77 | 38,14% | 3,32 | 119.390 |
| 2017* | 40.509 | 15.730 | 38,83% | 113,14 | 9.808.729,64 | 7.223.579,90 | 42,41% | 3,50 | 86.694 |

*\*Data 2017 mencakup Januari–Agustus.*

---

## 2. DRILL-DOWN (Tahun → Kuartal → Bulan, 2016–2017)
- Dari 20 bulan pengamatan (Jan 2016 – Agu 2017), **hanya 1 bulan yang memenuhi target `≤ 30%`**, yaitu **Januari 2016 (`24,94%`)**.
- Lonjakan pembatalan tertinggi terjadi pada **Q2 2017**: April (`43,52%`), Mei (`43,89%`), dan Juni (`43,29%`).

---

## 3. SLICE (Irisan 1 Dimensi: Tahun 2017 per `market_segment`)
| Market Segment | Total Booking | Total Batal | Cancel Rate (%) | Realized Revenue | Revenue Lost | Status (`≤ 30%`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Online TA | 22.581 | 9.253 | 40,98% | 5.685.212,10 | 5.054.428,46 | **Tidak Tercapai** |
| Groups | 5.836 | 3.400 | 58,26% | 675.997,54 | 963.803,32 | **Tidak Tercapai** |
| Offline TA/TO | 5.646 | 1.913 | 33,88% | 1.609.898,60 | 695.698,30 | **Tidak Tercapai** |
| Direct | 4.583 | 715 | 15,60% | 1.657.401,57 | 413.701,71 | **Tercapai** |
| Corporate | 1.551 | 397 | 25,60% | 148.212,94 | 89.640,11 | **Tercapai** |
| Aviation | 106 | 22 | 20,75% | 30.713,36 | 6.229,00 | **Tercapai** |
| Complementary | 206 | 30 | 14,56% | 1.293,53 | 79,00 | **Tercapai** |

---

## 4. DICE (Multi-Dimensi: `2017` + `City Hotel` + Segmen Utama + Deposit + Cuaca)
- Seluruh reservasi bertipe **`Non Refund`** pada `City Hotel` tahun 2017 (`Groups`, `Offline TA/TO`, `Online TA` — baik cerah maupun hujan) mencatat tingkat pembatalan **`100,00%`**.
- Penyumbang kerugian absolut terbesar adalah **`Online TA` + `No Deposit` + Cerah/Kering** (`13.709` booking, `41,09%` batal, `revenue_lost = 2.659.220,36` EUR), disusul **`Groups` + `Non Refund` + Cerah/Kering** (`648.794,00` EUR).

---

## 5. PIVOT (Baris Tahun → Kolom Perbandingan `market_segment`)
| Market Segment | Cancel 2015 | Cancel 2016 (Jan–Agu) | Cancel 2017 (Jan–Agu) | Rev Lost 2016 (Jan–Agu) | Rev Lost 2017 (Jan–Agu) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Online TA | 27,02% | 34,15% | **40,98%** | 2.899.410,85 | **5.054.428,46** |
| Groups | 63,16% | 63,09% | 58,26% | 626.625,42 | 963.803,32 |
| Offline TA/TO | 34,18% | 34,15% | 33,88% | 852.401,16 | 695.698,30 |
| Direct | 15,37% | 14,57% | 15,60% | 295.007,63 | 413.701,71 |
| Corporate | 18,91% | 16,10% | 25,60% | 49.768,20 | 89.640,11 |
| Aviation | NULL | 22,73% | 20,75% | 7.750,00 | 6.229,00 |
| Complementary | 9,32% | 11,79% | 14,56% | 79,00 | 79,00 |
| Undefined | 100,00% | NULL | NULL | 0,00 | 0,00 |

---

## 6. DRILL-THROUGH (Top 15 Reservasi `High Risk` 2017 Berdasarkan `estimated_revenue`)
- Dari 15 reservasi bernilai terbesar (`3.076,71` – `6.300,00` EUR per reservasi) yang ditandai `High Risk` oleh model XGBoost, **14 dari 15 (93,3%) benar-benar berakhir batal**.
- Contoh terbesar: `booking_key = 13059` (`Resort Hotel`, `Portugal`, `Online TA`, `lead_time = 378`, `14` malam, `ADR = 450,00`, `estimated_revenue = 6.300,00`, `cancel_probability = 0,9506`, aktual `is_canceled = 1`).
