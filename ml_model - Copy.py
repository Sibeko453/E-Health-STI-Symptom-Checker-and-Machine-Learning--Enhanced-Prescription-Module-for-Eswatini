"""
ml_model.py — STI Risk Classification Model Training
Trains Logistic Regression, Decision Tree, and Random Forest
Evaluates with Accuracy, Precision, Recall as per research proposal
Run: python ml_model.py
"""

import numpy as np
import pandas as pd
from sklearn.linear_model    import LogisticRegression
from sklearn.tree            import DecisionTreeClassifier
from sklearn.ensemble        import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics         import (accuracy_score, precision_score,
                                     recall_score, classification_report)
import pickle
import json
import warnings
warnings.filterwarnings("ignore")

FEATURE_COLS = [
    "urethral_discharge", "penile_discharge", "vaginal_discharge",
    "burning_urination", "painful_urination", "pelvic_pain",
    "lower_abdominal_pain", "genital_sores", "genital_ulcers",
    "painful_sores", "skin_rash", "swollen_lymph_nodes",
    "itching_vagina", "scrotal_swelling", "fever", "nausea",
    "testicular_pain", "painful_intercourse", "abnormal_odour",
    "multiple_partners", "unprotected_sex", "previous_sti",
    "partner_sti", "hiv_positive",
    "age_group", "sex_female",
]

LABELS = [
    "urethral_discharge_syndrome",
    "vaginal_discharge_syndrome",
    "genital_ulcer_disease",
    "pelvic_inflammatory_disease",
    "epididymo_orchitis",
    "low_risk",
]


def generate_synthetic_dataset(n_samples=2000, seed=42):
    rng = np.random.default_rng(seed)
    rows = []

    def noisy(val):
        return int(rng.random() < val)

    for _ in range(n_samples):
        label = rng.choice(LABELS, p=[0.22, 0.28, 0.15, 0.12, 0.08, 0.15])
        sex_f = int(label in ["vaginal_discharge_syndrome", "pelvic_inflammatory_disease"])
        if rng.random() < 0.12:
            sex_f = 1 - sex_f
        age_g = int(rng.choice([0, 1, 2], p=[0.2, 0.6, 0.2]))
        r = {"label": label, "sex_female": sex_f, "age_group": age_g}

        if label == "urethral_discharge_syndrome":
            r.update({
                "urethral_discharge": noisy(0.90), "penile_discharge": noisy(0.85),
                "burning_urination": noisy(0.65),  "painful_urination": noisy(0.55),
                "testicular_pain": noisy(0.20),    "vaginal_discharge": 0,
                "genital_sores": 0,                "pelvic_pain": 0,
                "lower_abdominal_pain": 0,         "genital_ulcers": 0,
                "painful_sores": 0,                "skin_rash": noisy(0.10),
                "swollen_lymph_nodes": noisy(0.15),"itching_vagina": 0,
                "scrotal_swelling": 0,             "fever": noisy(0.15),
                "nausea": noisy(0.10),             "painful_intercourse": noisy(0.25),
                "abnormal_odour": noisy(0.20),
            })
        elif label == "vaginal_discharge_syndrome":
            r.update({
                "vaginal_discharge": noisy(0.92),  "itching_vagina": noisy(0.78),
                "abnormal_odour": noisy(0.65),     "burning_urination": noisy(0.45),
                "painful_intercourse": noisy(0.35),"pelvic_pain": noisy(0.25),
                "urethral_discharge": 0,           "penile_discharge": 0,
                "genital_sores": noisy(0.10),      "genital_ulcers": 0,
                "painful_sores": 0,                "skin_rash": noisy(0.10),
                "swollen_lymph_nodes": noisy(0.10),"scrotal_swelling": 0,
                "lower_abdominal_pain": noisy(0.20),"fever": noisy(0.10),
                "nausea": noisy(0.08),             "testicular_pain": 0,
                "painful_urination": noisy(0.30),
            })
        elif label == "genital_ulcer_disease":
            r.update({
                "genital_sores": noisy(0.95),      "genital_ulcers": noisy(0.90),
                "painful_sores": noisy(0.80),      "swollen_lymph_nodes": noisy(0.60),
                "skin_rash": noisy(0.45),          "fever": noisy(0.35),
                "urethral_discharge": noisy(0.15), "vaginal_discharge": noisy(0.15),
                "burning_urination": noisy(0.20),  "itching_vagina": noisy(0.30),
                "pelvic_pain": 0,                  "lower_abdominal_pain": 0,
                "penile_discharge": 0,             "scrotal_swelling": 0,
                "nausea": noisy(0.20),             "painful_intercourse": noisy(0.55),
                "testicular_pain": noisy(0.10),    "painful_urination": noisy(0.25),
                "abnormal_odour": noisy(0.10),
            })
        elif label == "pelvic_inflammatory_disease":
            r.update({
                "pelvic_pain": noisy(0.95),        "lower_abdominal_pain": noisy(0.92),
                "fever": noisy(0.70),              "vaginal_discharge": noisy(0.60),
                "painful_intercourse": noisy(0.65),"nausea": noisy(0.45),
                "burning_urination": noisy(0.25),  "swollen_lymph_nodes": noisy(0.20),
                "urethral_discharge": 0,           "penile_discharge": 0,
                "genital_sores": noisy(0.05),      "genital_ulcers": 0,
                "painful_sores": 0,                "skin_rash": noisy(0.05),
                "itching_vagina": noisy(0.30),     "scrotal_swelling": 0,
                "testicular_pain": 0,              "painful_urination": noisy(0.30),
                "abnormal_odour": noisy(0.25),
            })
        elif label == "epididymo_orchitis":
            r.update({
                "scrotal_swelling": noisy(0.95),   "testicular_pain": noisy(0.92),
                "fever": noisy(0.65),              "nausea": noisy(0.40),
                "urethral_discharge": noisy(0.30), "burning_urination": noisy(0.35),
                "swollen_lymph_nodes": noisy(0.25),"penile_discharge": noisy(0.25),
                "vaginal_discharge": 0,            "pelvic_pain": 0,
                "lower_abdominal_pain": noisy(0.20),"genital_sores": 0,
                "genital_ulcers": 0,               "painful_sores": 0,
                "skin_rash": noisy(0.10),          "itching_vagina": 0,
                "painful_intercourse": noisy(0.20),"painful_urination": noisy(0.30),
                "abnormal_odour": 0,
            })
        else:  # low_risk
            r.update({k: int(rng.random() < 0.04) for k in [
                "urethral_discharge","penile_discharge","vaginal_discharge",
                "burning_urination","painful_urination","pelvic_pain",
                "lower_abdominal_pain","genital_sores","genital_ulcers",
                "painful_sores","skin_rash","swollen_lymph_nodes",
                "itching_vagina","scrotal_swelling","fever","nausea",
                "testicular_pain","painful_intercourse","abnormal_odour",
            ]})

        r["multiple_partners"] = int(rng.random() < (0.6 if label != "low_risk" else 0.2))
        r["unprotected_sex"]   = int(rng.random() < (0.7 if label != "low_risk" else 0.15))
        r["previous_sti"]      = int(rng.random() < (0.4 if label != "low_risk" else 0.1))
        r["partner_sti"]       = int(rng.random() < (0.35 if label != "low_risk" else 0.05))
        r["hiv_positive"]      = int(rng.random() < 0.15)
        rows.append(r)

    return pd.DataFrame(rows)


def train_and_evaluate():
    print("=" * 60)
    print("  STI RISK CLASSIFICATION — MODEL TRAINING")
    print("  Eswatini E-Health System  |  v1.0")
    print("=" * 60)

    print("\n[1/4] Generating synthetic dataset (n=2000)...")
    df = generate_synthetic_dataset()
    print(f"      Class distribution:\n{df['label'].value_counts().to_string()}")

    from sklearn.preprocessing import LabelEncoder
    X  = df[FEATURE_COLS].values
    le = LabelEncoder()
    y  = le.fit_transform(df["label"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    print(f"\n      Train: {len(X_train)} samples | Test: {len(X_test)} samples")

    models = {
        "Logistic Regression": LogisticRegression(max_iter=500, random_state=42),
        "Decision Tree":       DecisionTreeClassifier(max_depth=8, random_state=42),
        "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
    }

    results   = {}
    best_name = None
    best_f1   = 0

    print("\n[2/4] Training and evaluating models...")
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc  = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec  = recall_score(y_test, y_pred,    average="weighted", zero_division=0)
        f1   = 2 * prec * rec / (prec + rec + 1e-9)
        cv   = cross_val_score(model, X, y, cv=5, scoring="accuracy").mean()
        results[name] = {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "cv_accuracy": cv}
        if f1 > best_f1:
            best_f1   = f1
            best_name = name
            best_model = model

    print("\n[3/4] Results:")
    print("-" * 65)
    print(f"  {'Model':<25} {'Accuracy':>9} {'Precision':>10} {'Recall':>8} {'F1':>8}")
    print("-" * 65)
    for name, r in results.items():
        star = " ★" if name == best_name else ""
        print(f"  {name:<25} {r['accuracy']:>9.3f} {r['precision']:>10.3f} {r['recall']:>8.3f} {r['f1']:>8.3f}{star}")
    print("-" * 65)
    print(f"\n  Best model: {best_name}  (F1 = {best_f1:.3f})")

    print(f"\n[4/4] Saving model...")
    with open("sti_model.pkl", "wb") as f:
        pickle.dump({"model": best_model, "label_encoder": le, "features": FEATURE_COLS}, f)
    with open("model_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("      Saved: sti_model.pkl")
    print("      Saved: model_results.json")
    print("\n  Training complete.")
    print("=" * 60)


if __name__ == "__main__":
    train_and_evaluate()
