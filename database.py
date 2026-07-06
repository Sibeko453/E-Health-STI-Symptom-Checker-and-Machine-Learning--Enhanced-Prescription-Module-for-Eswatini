"""
database.py — MySQL Database Setup & Connection
Run this ONCE to create all tables:  python database.py
"""

import mysql.connector
from mysql.connector import Error
from config import DB_CONFIG


def get_connection():
    """Return a live MySQL connection."""
    return mysql.connector.connect(**DB_CONFIG)


def init_db():
    """Create all tables if they don't exist."""
    conn   = None
    cursor = None
    try:
        # Connect without specifying DB first, so we can create it
        base_cfg = {k: v for k, v in DB_CONFIG.items() if k != "database"}
        conn   = mysql.connector.connect(**base_cfg)
        cursor = conn.cursor()

        # Create database
        cursor.execute(f"CREATE DATABASE IF NOT EXISTS {DB_CONFIG['database']} "
                       f"CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci")
        cursor.execute(f"USE {DB_CONFIG['database']}")

        # ── assessments ──────────────────────────────────────────
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS assessments (
                id               INT AUTO_INCREMENT PRIMARY KEY,
                assessment_id    VARCHAR(20)  NOT NULL UNIQUE,
                timestamp        DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,

                -- Inputs
                symptoms         JSON         NOT NULL,
                risk_factors     JSON         NOT NULL,
                sex              VARCHAR(20),
                age              INT,
                pregnant         TINYINT(1)   DEFAULT 0,
                hiv_positive     TINYINT(1)   DEFAULT 0,

                -- ML output
                predicted_syndrome   VARCHAR(60),
                risk_probability     FLOAT,
                confidence           VARCHAR(20),
                syndrome_probs       JSON,
                feature_importance   JSON,
                model_version        VARCHAR(20),

                -- Clinical decision
                condition_name       VARCHAR(100),
                icd10_code           VARCHAR(10),
                urgency_level        VARCHAR(20),
                clinician_required   TINYINT(1) DEFAULT 0,
                partner_notification TINYINT(1) DEFAULT 0,
                hiv_test_recommended TINYINT(1) DEFAULT 0,
                follow_up_days       INT,
                safety_flags         JSON,
                clinical_notes       TEXT,
                treatment_first_line JSON,
                treatment_alternative JSON,

                INDEX idx_assessment_id (assessment_id),
                INDEX idx_timestamp     (timestamp),
                INDEX idx_syndrome      (predicted_syndrome)
            ) ENGINE=InnoDB
        """)

        # ── prescriptions ─────────────────────────────────────────
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS prescriptions (
                id                  INT AUTO_INCREMENT PRIMARY KEY,
                prescription_id     VARCHAR(20)  NOT NULL UNIQUE,
                assessment_id       VARCHAR(20)  NOT NULL,
                verification_code   VARCHAR(20)  NOT NULL,
                issued_at           DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
                valid_until         DATE         NOT NULL,
                facility            VARCHAR(200),
                clinician_id        VARCHAR(50)  DEFAULT 'SELF_SERVICE',
                patient_reference   VARCHAR(50)  DEFAULT 'ANONYMOUS',

                -- Diagnosis
                condition_name      VARCHAR(100),
                icd10_code          VARCHAR(10),
                syndrome            VARCHAR(60),

                -- Medications & instructions
                medications         JSON,
                dispensing_instructions TEXT,
                follow_up_date      DATE,
                partner_notification_required TINYINT(1) DEFAULT 0,
                hiv_test_recommended          TINYINT(1) DEFAULT 0,

                -- Status
                status              VARCHAR(20)  DEFAULT 'active',
                pharmacy_verified   TINYINT(1)   DEFAULT 0,
                verified_at         DATETIME,
                dispensed_at        DATETIME,

                FOREIGN KEY (assessment_id) REFERENCES assessments(assessment_id),
                INDEX idx_rx_id     (prescription_id),
                INDEX idx_status    (status),
                INDEX idx_valid     (valid_until)
            ) ENGINE=InnoDB
        """)

        conn.commit()
        print("✅  Database and tables created successfully.")
        print(f"    Database : {DB_CONFIG['database']}")
        print(f"    Tables   : assessments, prescriptions")

    except Error as e:
        print(f"❌  Database error: {e}")
        raise
    finally:
        if cursor: cursor.close()
        if conn and conn.is_connected(): conn.close()


if __name__ == "__main__":
    init_db()
