-- ============================================================================
-- Tugas Besar DW & BI (BBK3BAB3) - Kelas 24-01 Kelompok 12
-- DDL Schema Staging (stg) & Data Warehouse Star Schema (dw)
-- Database: MySQL / MariaDB (XAMPP Lokal)
-- ============================================================================

SET FOREIGN_KEY_CHECKS = 0;

CREATE DATABASE IF NOT EXISTS stg CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
CREATE DATABASE IF NOT EXISTS dw  CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;

-- ============================================================================
-- 1. STAGING TABLES (stg.*)
-- ============================================================================

DROP TABLE IF EXISTS stg.stg_hbd;
CREATE TABLE stg.stg_hbd (
    stg_row_id                      BIGINT AUTO_INCREMENT PRIMARY KEY,
    hotel                           VARCHAR(50),
    is_canceled                     INT,
    lead_time                       INT,
    arrival_date_year               INT,
    arrival_date_month              VARCHAR(20),
    arrival_date_week_number        INT,
    arrival_date_day_of_month       INT,
    stays_in_weekend_nights         INT,
    stays_in_week_nights            INT,
    adults                          INT,
    children                        VARCHAR(20),
    babies                          INT,
    meal                            VARCHAR(20),
    country                         VARCHAR(10),
    market_segment                  VARCHAR(50),
    distribution_channel            VARCHAR(50),
    is_repeated_guest               INT,
    previous_cancellations          INT,
    previous_bookings_not_canceled  INT,
    reserved_room_type              VARCHAR(10),
    assigned_room_type              VARCHAR(10),
    booking_changes                 INT,
    deposit_type                    VARCHAR(30),
    agent                           VARCHAR(20),
    company                         VARCHAR(20),
    days_in_waiting_list            INT,
    customer_type                   VARCHAR(30),
    adr                             DECIMAL(12, 4),
    required_car_parking_spaces     INT,
    total_of_special_requests       INT,
    reservation_status              VARCHAR(30),
    reservation_status_date         DATE
) ENGINE=InnoDB;

DROP TABLE IF EXISTS stg.stg_weather;
CREATE TABLE stg.stg_weather (
    weather_date        DATE,
    hotel_type          VARCHAR(50),
    city                VARCHAR(50),
    latitude            DECIMAL(9, 6),
    longitude           DECIMAL(9, 6),
    temp_max            DECIMAL(6, 2),
    temp_min            DECIMAL(6, 2),
    precipitation_sum   DECIMAL(8, 2),
    rain_sum            DECIMAL(8, 2),
    sunshine_duration   DECIMAL(10, 2),
    wind_speed_max      DECIMAL(6, 2),
    weather_code        INT,
    is_rainy            BOOLEAN
) ENGINE=InnoDB;

DROP TABLE IF EXISTS stg.stg_fx;
CREATE TABLE stg.stg_fx (
    fx_date             DATE,
    base_currency       VARCHAR(10),
    target_currency     VARCHAR(10),
    rate_to_eur         DECIMAL(16, 6),
    pct_change_30d      DECIMAL(12, 6),
    is_forward_filled   BOOLEAN
) ENGINE=InnoDB;

DROP TABLE IF EXISTS stg.stg_holiday;
CREATE TABLE stg.stg_holiday (
    holiday_date        DATE,
    country_iso2        VARCHAR(10),
    local_name          VARCHAR(200),
    holiday_name        VARCHAR(200),
    is_global           BOOLEAN,
    types               VARCHAR(100)
) ENGINE=InnoDB;

DROP TABLE IF EXISTS stg.stg_country;
CREATE TABLE stg.stg_country (
    iso3                VARCHAR(10),
    iso2                VARCHAR(10),
    country_name        VARCHAR(150),
    region              VARCHAR(80),
    subregion           VARCHAR(80),
    latitude            DECIMAL(10, 6),
    longitude           DECIMAL(10, 6),
    currency_code       VARCHAR(10),
    currency_name       VARCHAR(100),
    is_eurozone         BOOLEAN,
    is_domestic         BOOLEAN,
    distance_to_pt_km   DECIMAL(10, 2)
) ENGINE=InnoDB;

-- ============================================================================
-- 2. DATA WAREHOUSE STAR SCHEMA (dw.*)
-- ============================================================================

DROP TABLE IF EXISTS dw.fact_booking;
DROP TABLE IF EXISTS dw.dim_date;
DROP TABLE IF EXISTS dw.dim_hotel;
DROP TABLE IF EXISTS dw.dim_country;
DROP TABLE IF EXISTS dw.dim_channel;
DROP TABLE IF EXISTS dw.dim_booking_terms;
DROP TABLE IF EXISTS dw.dim_room;
DROP TABLE IF EXISTS dw.dim_weather;
DROP TABLE IF EXISTS dw.dim_origin_holiday;
DROP TABLE IF EXISTS dw.dim_fx;

-- P1: dim_date (role-playing: arrival_date, booking_date, status_date)
CREATE TABLE dw.dim_date (
    date_key        INT PRIMARY KEY, -- YYYYMMDD, -1 = Unknown
    full_date       DATE UNIQUE,
    day_of_week     INT,             -- 1=Mon .. 7=Sun
    day_name        VARCHAR(15),
    day_of_month    INT,
    week_of_year    INT,
    month_num       INT,
    month_name      VARCHAR(15),
    quarter_num     INT,
    year_num        INT,
    season          VARCHAR(15),     -- Winter/Spring/Summer/Autumn
    is_weekend      BOOLEAN NOT NULL DEFAULT FALSE,
    is_pt_holiday   BOOLEAN NOT NULL DEFAULT FALSE,
    pt_holiday_name VARCHAR(200),
    is_long_weekend BOOLEAN NOT NULL DEFAULT FALSE
) ENGINE=InnoDB;

-- P1: dim_hotel
CREATE TABLE dw.dim_hotel (
    hotel_key   INT AUTO_INCREMENT PRIMARY KEY,
    hotel_type  VARCHAR(50) NOT NULL UNIQUE,
    hotel_name  VARCHAR(100) NOT NULL,
    city        VARCHAR(50) NOT NULL,
    latitude    DECIMAL(9, 6),
    longitude   DECIMAL(9, 6)
) ENGINE=InnoDB;

-- P1: dim_country
CREATE TABLE dw.dim_country (
    country_key         INT AUTO_INCREMENT PRIMARY KEY,
    iso3                VARCHAR(10) NOT NULL UNIQUE,
    iso2                VARCHAR(10),
    country_name        VARCHAR(150) NOT NULL,
    region              VARCHAR(80),
    subregion           VARCHAR(80),
    currency_code       VARCHAR(10),
    distance_to_pt_km   DECIMAL(10, 2),
    is_domestic         BOOLEAN NOT NULL DEFAULT FALSE,
    is_eurozone         BOOLEAN NOT NULL DEFAULT FALSE,
    holiday_supported   BOOLEAN NOT NULL DEFAULT FALSE,
    fx_supported        BOOLEAN NOT NULL DEFAULT FALSE
) ENGINE=InnoDB;

-- P1: dim_channel
CREATE TABLE dw.dim_channel (
    channel_key             INT AUTO_INCREMENT PRIMARY KEY,
    market_segment          VARCHAR(50) NOT NULL,
    distribution_channel    VARCHAR(50) NOT NULL,
    has_agent               BOOLEAN NOT NULL,
    has_company             BOOLEAN NOT NULL,
    UNIQUE KEY uq_dim_channel (market_segment, distribution_channel, has_agent, has_company)
) ENGINE=InnoDB;

-- P1: dim_booking_terms
CREATE TABLE dw.dim_booking_terms (
    booking_terms_key   INT AUTO_INCREMENT PRIMARY KEY,
    deposit_type        VARCHAR(30) NOT NULL,
    customer_type       VARCHAR(30) NOT NULL,
    meal                VARCHAR(20) NOT NULL,
    is_repeated_guest   BOOLEAN NOT NULL,
    UNIQUE KEY uq_dim_terms (deposit_type, customer_type, meal, is_repeated_guest)
) ENGINE=InnoDB;

-- P1: dim_room
CREATE TABLE dw.dim_room (
    room_key            INT AUTO_INCREMENT PRIMARY KEY,
    reserved_room_type  VARCHAR(10) NOT NULL,
    assigned_room_type  VARCHAR(10) NOT NULL,
    room_changed        BOOLEAN NOT NULL,
    UNIQUE KEY uq_dim_room (reserved_room_type, assigned_room_type, room_changed)
) ENGINE=InnoDB;

-- P1: dim_weather (grain: hotel_type x weather_date)
CREATE TABLE dw.dim_weather (
    weather_key         INT AUTO_INCREMENT PRIMARY KEY,
    weather_date        DATE NOT NULL,
    hotel_type          VARCHAR(50) NOT NULL,
    city                VARCHAR(50),
    temp_max            DECIMAL(6, 2),
    temp_min            DECIMAL(6, 2),
    precipitation_sum   DECIMAL(8, 2),
    rain_sum            DECIMAL(8, 2),
    sunshine_duration   DECIMAL(10, 2),
    wind_speed_max      DECIMAL(6, 2),
    weather_code        INT,
    is_rainy            BOOLEAN NOT NULL DEFAULT FALSE,
    UNIQUE KEY uq_dim_weather (weather_date, hotel_type)
) ENGINE=InnoDB;

-- P2: dim_origin_holiday (grain: country_iso3 x holiday_date)
CREATE TABLE dw.dim_origin_holiday (
    origin_holiday_key  INT AUTO_INCREMENT PRIMARY KEY,
    holiday_date        DATE NOT NULL,
    country_iso3        VARCHAR(10) NOT NULL,
    is_holiday_origin   BOOLEAN NOT NULL DEFAULT FALSE,
    holiday_name        VARCHAR(200),
    holiday_supported   BOOLEAN NOT NULL DEFAULT FALSE,
    UNIQUE KEY uq_dim_origin_holiday (holiday_date, country_iso3)
) ENGINE=InnoDB;

-- P3: dim_fx (grain: currency_code x fx_date)
CREATE TABLE dw.dim_fx (
    fx_key          INT AUTO_INCREMENT PRIMARY KEY,
    fx_date         DATE NOT NULL,
    currency_code   VARCHAR(10) NOT NULL,
    rate_to_eur     DECIMAL(16, 6),
    pct_change_30d  DECIMAL(12, 6),
    fx_supported    BOOLEAN NOT NULL DEFAULT FALSE,
    UNIQUE KEY uq_dim_fx (fx_date, currency_code)
) ENGINE=InnoDB;

-- Fact Table: dw.fact_booking (grain: 1 row = 1 reservation)
CREATE TABLE dw.fact_booking (
    booking_key                     BIGINT AUTO_INCREMENT PRIMARY KEY,
    stg_row_id                      BIGINT,
    arrival_date_key                INT NOT NULL,
    booking_date_key                INT NOT NULL,
    status_date_key                 INT NOT NULL,
    hotel_key                       INT NOT NULL,
    country_key                     INT NOT NULL,
    channel_key                     INT NOT NULL,
    booking_terms_key               INT NOT NULL,
    room_key                        INT NOT NULL,
    weather_key                     INT NOT NULL,
    origin_holiday_key              INT NOT NULL,
    fx_key                          INT NOT NULL,

    -- Original measures
    is_canceled                     SMALLINT NOT NULL,
    lead_time                       INT NOT NULL,
    stays_in_weekend_nights         INT NOT NULL,
    stays_in_week_nights            INT NOT NULL,
    adults                          INT NOT NULL,
    children                        INT NOT NULL,
    babies                          INT NOT NULL,
    adr                             DECIMAL(12, 4) NOT NULL,
    booking_changes                 INT NOT NULL,
    days_in_waiting_list            INT NOT NULL,
    required_car_parking_spaces     INT NOT NULL,
    total_of_special_requests       INT NOT NULL,
    previous_cancellations          INT NOT NULL,
    previous_bookings_not_canceled  INT NOT NULL,

    -- Derived measures (proksi volume & pendapatan)
    total_nights                    INT NOT NULL,
    total_guests                    INT NOT NULL,
    estimated_revenue               DECIMAL(14, 4) NOT NULL,
    revenue_lost                    DECIMAL(14, 4) NOT NULL,
    room_nights_sold                INT NOT NULL,

    -- Data Mining output columns (populated post-modeling)
    cancel_probability              DECIMAL(6, 4),
    cancel_risk_band                VARCHAR(10),

    CONSTRAINT fk_fact_arrival_date   FOREIGN KEY (arrival_date_key)   REFERENCES dw.dim_date(date_key),
    CONSTRAINT fk_fact_booking_date   FOREIGN KEY (booking_date_key)   REFERENCES dw.dim_date(date_key),
    CONSTRAINT fk_fact_status_date    FOREIGN KEY (status_date_key)    REFERENCES dw.dim_date(date_key),
    CONSTRAINT fk_fact_hotel          FOREIGN KEY (hotel_key)          REFERENCES dw.dim_hotel(hotel_key),
    CONSTRAINT fk_fact_country        FOREIGN KEY (country_key)        REFERENCES dw.dim_country(country_key),
    CONSTRAINT fk_fact_channel        FOREIGN KEY (channel_key)        REFERENCES dw.dim_channel(channel_key),
    CONSTRAINT fk_fact_booking_terms  FOREIGN KEY (booking_terms_key)  REFERENCES dw.dim_booking_terms(booking_terms_key),
    CONSTRAINT fk_fact_room           FOREIGN KEY (room_key)           REFERENCES dw.dim_room(room_key),
    CONSTRAINT fk_fact_weather        FOREIGN KEY (weather_key)        REFERENCES dw.dim_weather(weather_key),
    CONSTRAINT fk_fact_origin_holiday FOREIGN KEY (origin_holiday_key) REFERENCES dw.dim_origin_holiday(origin_holiday_key),
    CONSTRAINT fk_fact_fx             FOREIGN KEY (fx_key)             REFERENCES dw.dim_fx(fx_key)
) ENGINE=InnoDB;

CREATE INDEX idx_fact_arrival_date ON dw.fact_booking(arrival_date_key);
CREATE INDEX idx_fact_booking_date ON dw.fact_booking(booking_date_key);
CREATE INDEX idx_fact_hotel        ON dw.fact_booking(hotel_key);
CREATE INDEX idx_fact_country      ON dw.fact_booking(country_key);
CREATE INDEX idx_fact_channel      ON dw.fact_booking(channel_key);
CREATE INDEX idx_fact_terms        ON dw.fact_booking(booking_terms_key);
CREATE INDEX idx_fact_weather      ON dw.fact_booking(weather_key);
CREATE INDEX idx_fact_canceled     ON dw.fact_booking(is_canceled);

SET FOREIGN_KEY_CHECKS = 1;
