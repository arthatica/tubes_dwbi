-- ============================================================================
-- Tugas Besar DW & BI (BBK3BAB3) - Operasi OLAP Multidimensi (MySQL / MariaDB)
-- Database: dw (Star Schema: dw.fact_booking + 9 dw.dim_*)
-- Referensi Materi: Week 6 (OLAP, SCD, Cloud DW) & Modul 2 Praktikum DWBI
-- ============================================================================

-- ============================================================================
-- 1. ROLL-UP (Agregasi Naik: Transaksi Harian -> Level Tahunan)
-- Tujuan: Memantau ringkasan seluruh 6 KPI utama per tahun.
-- ============================================================================
SELECT
    dd.year_num AS tahun,
    COUNT(*) AS total_booking,
    SUM(f.is_canceled) AS total_batal,
    ROUND(SUM(f.is_canceled) / COUNT(*) * 100, 2) AS cancellation_rate_pct,
    ROUND(
        SUM(CASE WHEN f.is_canceled = 0 THEN f.adr * f.total_nights ELSE 0 END)
        / NULLIF(SUM(CASE WHEN f.is_canceled = 0 THEN f.total_nights ELSE 0 END), 0),
        2
    ) AS adr_non_batal,
    ROUND(SUM(CASE WHEN f.is_canceled = 0 THEN f.estimated_revenue ELSE 0 END), 2) AS realized_revenue,
    ROUND(SUM(f.revenue_lost), 2) AS revenue_lost,
    ROUND(SUM(f.revenue_lost) / NULLIF(SUM(f.estimated_revenue), 0) * 100, 2) AS revenue_lost_pct,
    ROUND(AVG(CASE WHEN f.is_canceled = 0 THEN f.total_nights END), 2) AS alos_malam,
    SUM(f.room_nights_sold) AS room_nights_sold
FROM dw.fact_booking f
JOIN dw.dim_date dd ON f.arrival_date_key = dd.date_key
GROUP BY dd.year_num
ORDER BY dd.year_num;


-- ============================================================================
-- 2. DRILL-DOWN (Agregasi Turun: Tahun -> Kuartal -> Bulan)
-- Tujuan: Menelusuri pola musiman & kapan target Cancellation Rate (<= 30%)
--         tercapai atau meleset di setiap kuartal/bulan pada periode 2016-2017.
-- ============================================================================
SELECT
    dd.year_num AS tahun,
    CONCAT('Q', dd.quarter_num) AS kuartal,
    dd.month_num AS bulan_ke,
    dd.month_name AS bulan,
    COUNT(*) AS total_booking,
    ROUND(SUM(f.is_canceled) / COUNT(*) * 100, 2) AS cancellation_rate_pct,
    ROUND(SUM(CASE WHEN f.is_canceled = 0 THEN f.estimated_revenue ELSE 0 END), 2) AS realized_revenue,
    ROUND(SUM(f.revenue_lost), 2) AS revenue_lost,
    CASE
        WHEN (SUM(f.is_canceled) / COUNT(*) * 100) <= 30 THEN 'TERCAPAI'
        ELSE 'TIDAK TERCAPAI'
    END AS status_target_cancel
FROM dw.fact_booking f
JOIN dw.dim_date dd ON f.arrival_date_key = dd.date_key
WHERE dd.year_num IN (2016, 2017)
GROUP BY dd.year_num, dd.quarter_num, dd.month_num, dd.month_name
ORDER BY dd.year_num, dd.quarter_num, dd.month_num;


-- ============================================================================
-- 3. SLICE (Irisan 1 Dimensi: Khusus Tahun 2017)
-- Tujuan: Menganalisis kinerja KPI & status target pembatalan per segmen pasar
--         hanya untuk satu irisan dimensi waktu (arrival_year = 2017).
-- ============================================================================
SELECT
    dc.market_segment,
    COUNT(*) AS total_booking,
    SUM(f.is_canceled) AS total_batal,
    ROUND(SUM(f.is_canceled) / COUNT(*) * 100, 2) AS cancellation_rate_pct,
    ROUND(SUM(CASE WHEN f.is_canceled = 0 THEN f.estimated_revenue ELSE 0 END), 2) AS realized_revenue,
    ROUND(SUM(f.revenue_lost), 2) AS revenue_lost,
    CASE
        WHEN (SUM(f.is_canceled) / COUNT(*) * 100) <= 30 THEN 'TERCAPAI'
        ELSE 'TIDAK TERCAPAI'
    END AS status_target_cancel
FROM dw.fact_booking f
JOIN dw.dim_date dd ON f.arrival_date_key = dd.date_key
JOIN dw.dim_channel dc ON f.channel_key = dc.channel_key
WHERE dd.year_num = 2017
GROUP BY dc.market_segment
ORDER BY revenue_lost DESC;


-- ============================================================================
-- 4. DICE (Irisan Multi-Dimensi: Tahun + Hotel + Segmen Pasar + Deposit)
-- Tujuan: Membedah kombinasi paling berisiko tinggi penyumbang revenue_lost
--         terbesar (City Hotel, 2017, Groups/Online TA/Offline TA/TO,
--         dengan deposit No Deposit/Non Refund) serta kaitannya dgn cuaca hujan.
-- ============================================================================
SELECT
    dh.hotel_type,
    dc.market_segment,
    dbt.deposit_type,
    CASE WHEN dwth.is_rainy = 1 THEN 'Hujan' ELSE 'Cerah/Kering' END AS kondisi_cuaca,
    COUNT(*) AS total_booking,
    SUM(f.is_canceled) AS total_batal,
    ROUND(SUM(f.is_canceled) / COUNT(*) * 100, 2) AS cancellation_rate_pct,
    ROUND(SUM(f.revenue_lost), 2) AS revenue_lost
FROM dw.fact_booking f
JOIN dw.dim_date dd ON f.arrival_date_key = dd.date_key
JOIN dw.dim_hotel dh ON f.hotel_key = dh.hotel_key
JOIN dw.dim_channel dc ON f.channel_key = dc.channel_key
JOIN dw.dim_booking_terms dbt ON f.booking_terms_key = dbt.booking_terms_key
JOIN dw.dim_weather dwth ON f.weather_key = dwth.weather_key
WHERE dd.year_num = 2017
  AND dh.hotel_type = 'City Hotel'
  AND dc.market_segment IN ('Groups', 'Online TA', 'Offline TA/TO')
  AND dbt.deposit_type IN ('No Deposit', 'Non Refund')
GROUP BY dh.hotel_type, dc.market_segment, dbt.deposit_type, dwth.is_rainy
ORDER BY revenue_lost DESC;


-- ============================================================================
-- 5. PIVOT / ROTATE (Ubah Baris Tahun menjadi Kolom)
-- Tujuan: Membandingkan Cancellation Rate (%) & Revenue Lost (EUR) lintas tahun
--         (2015, 2016, 2017) serta perbandingan setara Jan-Agu 2016 vs 2017
--         untuk setiap segmen pasar secara berdampingan.
-- ============================================================================
SELECT
    dc.market_segment,
    ROUND(
        SUM(CASE WHEN dd.year_num = 2015 THEN f.is_canceled ELSE 0 END)
        / NULLIF(SUM(CASE WHEN dd.year_num = 2015 THEN 1 ELSE 0 END), 0) * 100,
        2
    ) AS cancel_2015_pct,
    ROUND(
        SUM(CASE WHEN dd.year_num = 2016 AND dd.month_num BETWEEN 1 AND 8 THEN f.is_canceled ELSE 0 END)
        / NULLIF(SUM(CASE WHEN dd.year_num = 2016 AND dd.month_num BETWEEN 1 AND 8 THEN 1 ELSE 0 END), 0) * 100,
        2
    ) AS cancel_2016_jan_agu_pct,
    ROUND(
        SUM(CASE WHEN dd.year_num = 2017 AND dd.month_num BETWEEN 1 AND 8 THEN f.is_canceled ELSE 0 END)
        / NULLIF(SUM(CASE WHEN dd.year_num = 2017 AND dd.month_num BETWEEN 1 AND 8 THEN 1 ELSE 0 END), 0) * 100,
        2
    ) AS cancel_2017_jan_agu_pct,
    ROUND(SUM(CASE WHEN dd.year_num = 2016 AND dd.month_num BETWEEN 1 AND 8 THEN f.revenue_lost ELSE 0 END), 2) AS rev_lost_2016_jan_agu,
    ROUND(SUM(CASE WHEN dd.year_num = 2017 AND dd.month_num BETWEEN 1 AND 8 THEN f.revenue_lost ELSE 0 END), 2) AS rev_lost_2017_jan_agu
FROM dw.fact_booking f
JOIN dw.dim_date dd ON f.arrival_date_key = dd.date_key
JOIN dw.dim_channel dc ON f.channel_key = dc.channel_key
GROUP BY dc.market_segment
ORDER BY rev_lost_2017_jan_agu DESC;


-- ============================================================================
-- 6. DRILL-THROUGH (Bonus: Telusur dari Agregat ke Detail Transaksi)
-- Tujuan: Menampilkan 15 reservasi individu berisiko tinggi (High Risk) di 2017
--         dengan potensi kerugian pendapatan terbesar untuk ditindaklanjuti tim
--         reservasi beserta konteks negara, cuaca, dan hari libur.
-- ============================================================================
SELECT
    f.booking_key,
    dd.full_date AS arrival_date,
    dh.hotel_type,
    dco.country_name,
    dc.market_segment,
    dbt.deposit_type,
    f.lead_time,
    f.total_nights,
    f.adr,
    f.estimated_revenue,
    f.cancel_probability,
    f.cancel_risk_band,
    f.is_canceled,
    CASE WHEN dwth.is_rainy = 1 THEN 'Ya' ELSE 'Tidak' END AS hujan,
    CASE WHEN dd.is_pt_holiday = 1 THEN 'Ya' ELSE 'Tidak' END AS libur_pt
FROM dw.fact_booking f
JOIN dw.dim_date dd ON f.arrival_date_key = dd.date_key
JOIN dw.dim_hotel dh ON f.hotel_key = dh.hotel_key
JOIN dw.dim_country dco ON f.country_key = dco.country_key
JOIN dw.dim_channel dc ON f.channel_key = dc.channel_key
JOIN dw.dim_booking_terms dbt ON f.booking_terms_key = dbt.booking_terms_key
JOIN dw.dim_weather dwth ON f.weather_key = dwth.weather_key
WHERE dd.year_num = 2017
  AND f.cancel_risk_band = 'High'
ORDER BY f.estimated_revenue DESC
LIMIT 15;
