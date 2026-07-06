"""
app.py — E-Health STI Symptom Checker
Flask Backend with MySQL + ML-Enhanced Decision Support + E-Prescription Module
Eswatini Ministry of Health
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
from datetime import datetime, timedelta
import uuid
import hashlib
import json

from config import SECRET_KEY, DEBUG, PORT, PRESCRIPTION_VALID_DAYS
from database import get_connection

app = Flask(__name__)
app.secret_key = SECRET_KEY
CORS(app)


# ─────────────────────────────────────────────────────────
# ESWATINI NATIONAL STI TREATMENT GUIDELINES
# ─────────────────────────────────────────────────────────
TREATMENT_GUIDELINES = {
    "urethral_discharge": {
        "condition":  "Urethral Discharge Syndrome",
        "first_line": [
            {"drug": "Cefixime",    "dose": "400mg", "route": "Oral",        "duration": "Single dose"},
            {"drug": "Doxycycline", "dose": "100mg", "route": "Oral",        "duration": "7 days, twice daily"},
        ],
        "alternative": [
            {"drug": "Azithromycin","dose": "1g",    "route": "Oral",        "duration": "Single dose"},
        ],
        "notes": "Treat for both gonorrhoea and chlamydia. Partner notification required. Avoid unprotected sex during treatment.",
        "icd10": "A54.0", "follow_up_days": 7, "clinician_required": False,
    },
    "vaginal_discharge": {
        "condition":  "Vaginal Discharge Syndrome",
        "first_line": [
            {"drug": "Metronidazole","dose": "400mg","route": "Oral",        "duration": "7 days, twice daily"},
            {"drug": "Fluconazole",  "dose": "150mg","route": "Oral",        "duration": "Single dose"},
        ],
        "alternative": [
            {"drug": "Clindamycin", "dose": "300mg", "route": "Oral",       "duration": "7 days, twice daily"},
        ],
        "notes": "Treat for BV and candidiasis. Avoid alcohol during metronidazole course.",
        "icd10": "N76.0", "follow_up_days": 7, "clinician_required": False,
    },
    "genital_ulcer": {
        "condition":  "Genital Ulcer Disease",
        "first_line": [
            {"drug": "Benzathine Benzylpenicillin", "dose": "2.4 MU", "route": "IM injection", "duration": "Single dose"},
            {"drug": "Acyclovir",   "dose": "400mg", "route": "Oral",        "duration": "7 days, three times daily"},
        ],
        "alternative": [
            {"drug": "Doxycycline", "dose": "100mg", "route": "Oral",       "duration": "14 days, twice daily"},
        ],
        "notes": "IM injection requires clinician. HIV co-testing strongly recommended. Refer for syphilis serology.",
        "icd10": "A51.0", "follow_up_days": 14, "clinician_required": True,
    },
    "lower_abdominal_pain": {
        "condition":  "Pelvic Inflammatory Disease (PID)",
        "first_line": [
            {"drug": "Ceftriaxone", "dose": "250mg", "route": "IM injection","duration": "Single dose"},
            {"drug": "Doxycycline", "dose": "100mg", "route": "Oral",        "duration": "14 days, twice daily"},
            {"drug": "Metronidazole","dose": "400mg","route": "Oral",        "duration": "14 days, twice daily"},
        ],
        "alternative": [],
        "notes": "Requires clinician review. Admit if fever >38.5°C or severe pain. Avoid unprotected sex during treatment.",
        "icd10": "N73.0", "follow_up_days": 3, "clinician_required": True,
    },
    "scrotal_swelling": {
        "condition":  "Epididymo-Orchitis",
        "first_line": [
            {"drug": "Cefixime",    "dose": "400mg", "route": "Oral",       "duration": "Single dose"},
            {"drug": "Doxycycline", "dose": "100mg", "route": "Oral",       "duration": "14 days, twice daily"},
        ],
        "alternative": [],
        "notes": "Scrotal support recommended. Refer if abscess suspected.",
        "icd10": "N45", "follow_up_days": 7, "clinician_required": False,
    },
    "low_risk": {
        "condition":  "Low STI Risk",
        "first_line": [], "alternative": [],
        "notes": "No treatment indicated at this time. Practice safe sex. Consider routine STI screening if risk factors present.",
        "icd10": "Z11.3", "follow_up_days": 30, "clinician_required": False,
    },
}

# ─────────────────────────────────────────────────────────
# ML MODEL  (weight-based classifier)
# ─────────────────────────────────────────────────────────
SYMPTOM_WEIGHTS = {
    "urethral_discharge": {
        "urethral_discharge": 3.5, "penile_discharge": 3.0,
        "burning_urination": 2.0,  "painful_urination": 1.5, "testicular_pain": 1.0,
    },
    "vaginal_discharge": {
        "vaginal_discharge": 3.5, "itching_vagina": 2.5,
        "abnormal_odour": 2.0,    "burning_urination": 1.5, "pelvic_pain": 1.0,
    },
    "genital_ulcer": {
        "genital_sores": 4.0,    "genital_ulcers": 4.0,
        "painful_sores": 3.0,    "skin_rash": 1.5, "swollen_lymph_nodes": 2.0,
    },
    "lower_abdominal_pain": {
        "pelvic_pain": 3.0,       "lower_abdominal_pain": 3.5,
        "fever": 2.5,             "vaginal_discharge": 1.5, "painful_intercourse": 2.0,
    },
    "scrotal_swelling": {
        "scrotal_swelling": 4.0,  "testicular_pain": 3.5,
        "fever": 2.0,             "nausea": 1.0,
    },
}

RISK_FACTOR_WEIGHTS = {
    "multiple_partners": 0.8, "unprotected_sex": 0.7, "previous_sti": 0.9,
    "partner_sti": 1.2, "sex_worker_contact": 1.0,
    "inconsistent_condom": 0.5, "new_partner_3months": 0.6, "no_risk_factors": -0.3,
}


def run_ml_model(symptoms, risk_factors, demographics):
    scores = {}
    for syndrome, weights in SYMPTOM_WEIGHTS.items():
        score = sum(weights.get(s, 0.0) for s in symptoms)
        score += sum(RISK_FACTOR_WEIGHTS.get(rf, 0.0) for rf in risk_factors) * 0.4
        sex = demographics.get("sex", "unknown")
        if syndrome == "lower_abdominal_pain" and sex == "male":   score *= 0.1
        if syndrome == "vaginal_discharge"     and sex == "male":   score *= 0.05
        if syndrome == "scrotal_swelling"      and sex == "female": score *= 0.0
        if syndrome == "urethral_discharge"    and sex == "female": score *= 0.3
        scores[syndrome] = max(0.0, score)

    total = sum(scores.values()) + 1e-9
    probs = {k: round(v / total, 4) for k, v in scores.items()}
    top_syndrome, top_score = max(scores.items(), key=lambda x: x[1])
    risk_prob = min(0.99, top_score / 8.0)
    probs["low_risk"] = round(max(0.0, 1.0 - risk_prob * 1.5), 4)

    feature_importance = sorted(
        [{"feature": s.replace("_", " ").title(),
          "importance": round(SYMPTOM_WEIGHTS[top_syndrome].get(s, 0.0) / 4.0, 3)}
         for s in symptoms if SYMPTOM_WEIGHTS.get(top_syndrome, {}).get(s, 0) > 0],
        key=lambda x: x["importance"], reverse=True
    )[:5]

    return {
        "predicted_syndrome":     top_syndrome,
        "risk_probability":       round(risk_prob, 3),
        "syndrome_probabilities": probs,
        "feature_importance":     feature_importance,
        "confidence": "high" if risk_prob > 0.65 else "moderate" if risk_prob > 0.35 else "low",
        "model_version": "v1.2.0-eswatini",
    }


def apply_clinical_rules(ml_result, symptoms, demographics):
    syndrome  = ml_result["predicted_syndrome"]
    risk_prob = ml_result["risk_probability"]
    guideline = TREATMENT_GUIDELINES.get(syndrome, TREATMENT_GUIDELINES["low_risk"])
    clinician = guideline.get("clinician_required", False)
    flags     = []

    if risk_prob < 0.2:
        syndrome  = "low_risk"
        guideline = TREATMENT_GUIDELINES["low_risk"]

    if "fever" in symptoms and risk_prob > 0.5:
        flags.append("Fever present — consider systemic infection. Clinician review recommended.")
        clinician = True

    if demographics.get("pregnant"):
        flags.append("Pregnancy noted — some antibiotics contraindicated. Clinician review required.")
        clinician = True
        guideline = dict(guideline)
        guideline["first_line"] = [m for m in guideline["first_line"] if "Doxycycline" not in m["drug"]]

    if int(demographics.get("age", 25)) < 16:
        flags.append("Patient under 16 — mandatory clinician review and safeguarding check.")
        clinician = True

    if demographics.get("hiv_positive"):
        flags.append("HIV positive — consider extended treatment. Refer to ART clinic.")
        flags.append("Check drug interactions with current ARV regimen before dispensing.")

    urgency = "urgent" if (clinician or risk_prob > 0.8) else "moderate" if risk_prob > 0.5 else "routine"

    return {
        "syndrome": syndrome, "condition_name": guideline["condition"],
        "icd10_code": guideline["icd10"],
        "recommended_treatment": {"first_line": guideline["first_line"], "alternative": guideline["alternative"]},
        "clinical_notes": guideline["notes"], "safety_flags": flags,
        "clinician_required": clinician, "urgency_level": urgency,
        "follow_up_days": guideline["follow_up_days"],
        "partner_notification": risk_prob > 0.3,
        "hiv_test_recommended": risk_prob > 0.4,
    }


# ─────────────────────────────────────────────────────────
# HELPER — save assessment to MySQL
# ─────────────────────────────────────────────────────────
def save_assessment(assessment_id, symptoms, risk_factors, demographics, ml, clinical):
    conn   = get_connection()
    cursor = conn.cursor()
    try:
        cursor.execute("""
            INSERT INTO assessments (
                assessment_id, symptoms, risk_factors,
                sex, age, pregnant, hiv_positive,
                predicted_syndrome, risk_probability, confidence,
                syndrome_probs, feature_importance, model_version,
                condition_name, icd10_code, urgency_level,
                clinician_required, partner_notification, hiv_test_recommended,
                follow_up_days, safety_flags, clinical_notes,
                treatment_first_line, treatment_alternative
            ) VALUES (
                %s, %s, %s,
                %s, %s, %s, %s,
                %s, %s, %s,
                %s, %s, %s,
                %s, %s, %s,
                %s, %s, %s,
                %s, %s, %s,
                %s, %s
            )
        """, (
            assessment_id,
            json.dumps(symptoms),
            json.dumps(risk_factors),
            demographics.get("sex"),
            demographics.get("age"),
            int(bool(demographics.get("pregnant"))),
            int(bool(demographics.get("hiv_positive"))),
            ml["predicted_syndrome"],
            ml["risk_probability"],
            ml["confidence"],
            json.dumps(ml["syndrome_probabilities"]),
            json.dumps(ml["feature_importance"]),
            ml["model_version"],
            clinical["condition_name"],
            clinical["icd10_code"],
            clinical["urgency_level"],
            int(clinical["clinician_required"]),
            int(clinical["partner_notification"]),
            int(clinical["hiv_test_recommended"]),
            clinical["follow_up_days"],
            json.dumps(clinical["safety_flags"]),
            clinical["clinical_notes"],
            json.dumps(clinical["recommended_treatment"]["first_line"]),
            json.dumps(clinical["recommended_treatment"]["alternative"]),
        ))
        conn.commit()
    finally:
        cursor.close()
        conn.close()


def get_assessment(assessment_id):
    conn   = get_connection()
    cursor = conn.cursor(dictionary=True)
    try:
        cursor.execute("SELECT * FROM assessments WHERE assessment_id = %s", (assessment_id,))
        row = cursor.fetchone()
        if not row:
            return None
        # Parse JSON fields
        for field in ["symptoms", "risk_factors", "syndrome_probs",
                      "feature_importance", "safety_flags",
                      "treatment_first_line", "treatment_alternative"]:
            if row.get(field):
                row[field] = json.loads(row[field])
        return row
    finally:
        cursor.close()
        conn.close()


def save_prescription(rx):
    conn   = get_connection()
    cursor = conn.cursor()
    try:
        cursor.execute("""
            INSERT INTO prescriptions (
                prescription_id, assessment_id, verification_code,
                valid_until, facility, clinician_id, patient_reference,
                condition_name, icd10_code, syndrome,
                medications, dispensing_instructions, follow_up_date,
                partner_notification_required, hiv_test_recommended
            ) VALUES (
                %s, %s, %s,
                %s, %s, %s, %s,
                %s, %s, %s,
                %s, %s, %s,
                %s, %s
            )
        """, (
            rx["prescription_id"], rx["assessment_id"], rx["verification_code"],
            rx["valid_until"], rx["facility"], rx["clinician_id"], rx["patient_reference"],
            rx["diagnosis"]["condition"], rx["diagnosis"]["icd10"], rx["diagnosis"].get("syndrome"),
            json.dumps(rx["medications"]), rx["dispensing_instructions"], rx["follow_up_date"],
            int(rx["partner_notification_required"]), int(rx["hiv_test_recommended"]),
        ))
        conn.commit()
    finally:
        cursor.close()
        conn.close()


def get_prescription(rx_id):
    conn   = get_connection()
    cursor = conn.cursor(dictionary=True)
    try:
        cursor.execute("SELECT * FROM prescriptions WHERE prescription_id = %s", (rx_id,))
        row = cursor.fetchone()
        if row and row.get("medications"):
            row["medications"] = json.loads(row["medications"])
        # Convert dates to strings
        for f in ["valid_until", "follow_up_date"]:
            if row and row.get(f):
                row[f] = str(row[f])
        for f in ["issued_at", "verified_at", "dispensed_at"]:
            if row and row.get(f):
                row[f] = str(row[f])
        return row
    finally:
        cursor.close()
        conn.close()


# ─────────────────────────────────────────────────────────
# API ROUTES
# ─────────────────────────────────────────────────────────

@app.route("/api/health", methods=["GET"])
def health_check():
    try:
        conn = get_connection()
        conn.close()
        db_status = "connected"
    except Exception as e:
        db_status = f"error: {e}"
    return jsonify({"status": "ok", "database": db_status, "version": "2.0.0-mysql"})


@app.route("/api/symptoms", methods=["GET"])
def get_symptoms():
    return jsonify({
        "categories": [
            {"id": "discharge", "label": "Discharge", "symptoms": [
                {"id": "urethral_discharge", "label": "Urethral / penile discharge"},
                {"id": "vaginal_discharge",  "label": "Vaginal discharge"},
                {"id": "abnormal_odour",     "label": "Abnormal genital odour"},
            ]},
            {"id": "pain", "label": "Pain & Discomfort", "symptoms": [
                {"id": "burning_urination",    "label": "Burning when urinating"},
                {"id": "painful_urination",    "label": "Painful urination"},
                {"id": "pelvic_pain",          "label": "Pelvic pain"},
                {"id": "lower_abdominal_pain", "label": "Lower abdominal pain"},
                {"id": "testicular_pain",      "label": "Testicular pain"},
                {"id": "painful_intercourse",  "label": "Pain during sex"},
            ]},
            {"id": "skin", "label": "Skin & Sores", "symptoms": [
                {"id": "genital_sores",       "label": "Sores on genitals"},
                {"id": "genital_ulcers",      "label": "Genital ulcers"},
                {"id": "painful_sores",       "label": "Painful sores"},
                {"id": "skin_rash",           "label": "Skin rash (genital area)"},
                {"id": "itching_vagina",      "label": "Vaginal itching"},
            ]},
            {"id": "other", "label": "Other Symptoms", "symptoms": [
                {"id": "swollen_lymph_nodes", "label": "Swollen lymph nodes"},
                {"id": "scrotal_swelling",    "label": "Scrotal swelling"},
                {"id": "fever",               "label": "Fever"},
                {"id": "nausea",              "label": "Nausea"},
            ]},
        ]
    })


@app.route("/api/risk-factors", methods=["GET"])
def get_risk_factors():
    return jsonify({"risk_factors": [
        {"id": "multiple_partners",   "label": "Multiple sexual partners"},
        {"id": "unprotected_sex",     "label": "Unprotected sex (no condom)"},
        {"id": "previous_sti",        "label": "Previous STI diagnosis"},
        {"id": "partner_sti",         "label": "Partner diagnosed with STI"},
        {"id": "inconsistent_condom", "label": "Inconsistent condom use"},
        {"id": "new_partner_3months", "label": "New partner in last 3 months"},
        {"id": "no_risk_factors",     "label": "None of the above"},
    ]})


@app.route("/api/assess", methods=["POST"])
def assess():
    data = request.get_json()
    if not data:
        return jsonify({"error": "No data provided"}), 400

    symptoms     = data.get("symptoms", [])
    risk_factors = data.get("risk_factors", [])
    demographics = data.get("demographics", {})

    if not symptoms:
        return jsonify({"error": "At least one symptom is required"}), 400

    ml_result       = run_ml_model(symptoms, risk_factors, demographics)
    clinical_result = apply_clinical_rules(ml_result, symptoms, demographics)
    assessment_id   = str(uuid.uuid4())[:8].upper()

    try:
        save_assessment(assessment_id, symptoms, risk_factors, demographics, ml_result, clinical_result)
    except Exception as e:
        return jsonify({"error": f"Database error: {str(e)}"}), 500

    return jsonify({
        "assessment_id":          assessment_id,
        "risk_probability":       ml_result["risk_probability"],
        "confidence":             ml_result["confidence"],
        "predicted_condition":    clinical_result["condition_name"],
        "syndrome":               clinical_result["syndrome"],
        "urgency":                clinical_result["urgency_level"],
        "treatment":              clinical_result["recommended_treatment"],
        "clinical_notes":         clinical_result["clinical_notes"],
        "safety_flags":           clinical_result["safety_flags"],
        "clinician_required":     clinical_result["clinician_required"],
        "partner_notification":   clinical_result["partner_notification"],
        "hiv_test_recommended":   clinical_result["hiv_test_recommended"],
        "follow_up_days":         clinical_result["follow_up_days"],
        "icd10":                  clinical_result["icd10_code"],
        "feature_importance":     ml_result["feature_importance"],
        "syndrome_probabilities": ml_result["syndrome_probabilities"],
    })


@app.route("/api/prescription", methods=["POST"])
def generate_prescription():
    data          = request.get_json()
    assessment_id = data.get("assessment_id")
    patient_info  = data.get("patient_info", {})
    clinician_id  = data.get("clinician_id", "SELF_SERVICE")
    facility      = data.get("facility", "E-Health Portal — Eswatini")

    assessment = get_assessment(assessment_id)
    if not assessment:
        return jsonify({"error": "Assessment not found"}), 404

    if assessment["clinician_required"] and clinician_id == "SELF_SERVICE":
        return jsonify({
            "error": "This case requires clinician review before a prescription can be issued.",
            "action": "Please visit your nearest health facility.",
        }), 403

    rx_id       = "RX-" + str(uuid.uuid4())[:8].upper()
    valid_until = (datetime.now() + timedelta(days=PRESCRIPTION_VALID_DAYS)).strftime("%Y-%m-%d")
    verify_code = hashlib.md5(
        f"{rx_id}{assessment_id}{datetime.now().date()}".encode()
    ).hexdigest()[:6].upper()
    follow_up   = (datetime.now() + timedelta(days=assessment["follow_up_days"])).strftime("%Y-%m-%d")

    rx = {
        "prescription_id":   rx_id,
        "assessment_id":     assessment_id,
        "verification_code": verify_code,
        "valid_until":       valid_until,
        "issued_at":         datetime.now().isoformat(),
        "facility":          facility,
        "clinician_id":      clinician_id,
        "patient_reference": patient_info.get("reference", "ANONYMOUS"),
        "diagnosis": {
            "condition": assessment["condition_name"],
            "icd10":     assessment["icd10_code"],
            "syndrome":  assessment["predicted_syndrome"],
        },
        "medications":                    assessment["treatment_first_line"],
        "dispensing_instructions":        assessment["clinical_notes"],
        "follow_up_date":                 follow_up,
        "partner_notification_required":  bool(assessment["partner_notification"]),
        "hiv_test_recommended":           bool(assessment["hiv_test_recommended"]),
        "status": "active",
    }

    try:
        save_prescription(rx)
    except Exception as e:
        return jsonify({"error": f"Database error: {str(e)}"}), 500

    return jsonify(rx)


@app.route("/api/prescription/<rx_id>/verify", methods=["POST"])
def verify_prescription(rx_id):
    data = request.get_json()
    code = data.get("verification_code", "")
    rx   = get_prescription(rx_id)

    if not rx:
        return jsonify({"valid": False, "message": "Prescription not found"}), 404
    if rx["verification_code"] != code:
        return jsonify({"valid": False, "message": "Invalid verification code"}), 400
    if rx["status"] == "dispensed":
        return jsonify({"valid": False, "message": "Prescription already dispensed"}), 400
    if datetime.now().strftime("%Y-%m-%d") > rx["valid_until"]:
        return jsonify({"valid": False, "message": "Prescription has expired"}), 400

    # Mark as verified in DB
    conn   = get_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(
            "UPDATE prescriptions SET pharmacy_verified=1, verified_at=NOW() WHERE prescription_id=%s",
            (rx_id,)
        )
        conn.commit()
    finally:
        cursor.close()
        conn.close()

    return jsonify({"valid": True, "message": "Prescription verified successfully", "prescription": rx})


@app.route("/api/prescription/<rx_id>/dispense", methods=["POST"])
def dispense_prescription(rx_id):
    rx = get_prescription(rx_id)
    if not rx:
        return jsonify({"error": "Prescription not found"}), 404

    conn   = get_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(
            "UPDATE prescriptions SET status='dispensed', dispensed_at=NOW() WHERE prescription_id=%s",
            (rx_id,)
        )
        conn.commit()
    finally:
        cursor.close()
        conn.close()

    return jsonify({"message": "Prescription marked as dispensed", "prescription_id": rx_id})


@app.route("/api/stats", methods=["GET"])
def get_stats():
    conn   = get_connection()
    cursor = conn.cursor(dictionary=True)
    try:
        cursor.execute("SELECT COUNT(*) AS total FROM assessments")
        total = cursor.fetchone()["total"]

        cursor.execute("SELECT COUNT(*) AS cnt FROM assessments WHERE risk_probability > 0.6")
        high_risk = cursor.fetchone()["cnt"]

        cursor.execute("SELECT COUNT(*) AS cnt FROM prescriptions")
        total_rx = cursor.fetchone()["cnt"]

        cursor.execute("SELECT COUNT(*) AS cnt FROM prescriptions WHERE status='dispensed'")
        dispensed = cursor.fetchone()["cnt"]

        cursor.execute("""
            SELECT predicted_syndrome, COUNT(*) AS cnt
            FROM assessments GROUP BY predicted_syndrome
        """)
        syndrome_breakdown = {row["predicted_syndrome"]: row["cnt"] for row in cursor.fetchall()}

    finally:
        cursor.close()
        conn.close()

    return jsonify({
        "total_assessments":   total,
        "high_risk_cases":     high_risk,
        "total_prescriptions": total_rx,
        "dispensed":           dispensed,
        "syndrome_breakdown":  syndrome_breakdown,
    })


if __name__ == "__main__":
    print("=" * 55)
    print("  STI Symptom Checker API — Eswatini e-Health")
    print("  MySQL Edition")
    print(f"  Running on http://localhost:{PORT}")
    print("=" * 55)
    app.run(debug=DEBUG, port=PORT)
