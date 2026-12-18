from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    balanced_accuracy_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE = Path(r"C:\Users\dell\Desktop\MEDGUARD\Data")

FICHIER_DATA = (
    BASE / "NHAMCS2011_preparation"
    / "NHAMCS2011_MedGuard_prepare.csv"
)

DOSSIER_SORTIE = BASE / "nouveau_modele_nhamcs"
DOSSIER_SORTIE.mkdir(parents=True, exist_ok=True)

VARIABLES = [
    "age",
    "systolic_bp",
    "diastolic_bp",
    "heart_rate",
    "respiratory_rate",
    "temperature_c",
    "spo2",
    "gcs_total",
    "pain_score"
]

CIBLE = "urgence"

# ============================================================
# 2. CHARGEMENT DES DONNEES
# ============================================================

print("\n===== CHARGEMENT DES DONNEES =====")

df = pd.read_csv(
    FICHIER_DATA,
    sep=None,
    engine="python"
)

df.columns = df.columns.str.strip()

X = df[VARIABLES].copy()
y = df[CIBLE].astype(int)

for col in VARIABLES:
    X[col] = pd.to_numeric(X[col], errors="coerce")

print("Dimensions :", df.shape)

print("\nRépartition des classes :")
print(y.value_counts())

# ============================================================
# 3. DIVISION TRAIN / VALIDATION / TEST
# ============================================================

print("\n===== DIVISION DES DONNEES =====")

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("Train :", X_train.shape)
print("Validation :", X_val.shape)
print("Test :", X_test.shape)

# ============================================================
# 4. CALCUL DU POIDS DE LA CLASSE URGENTE
# ============================================================

nombre_non_urgent = int((y_train == 0).sum())
nombre_urgent = int((y_train == 1).sum())

poids_urgent = nombre_non_urgent / nombre_urgent

print("\n===== PONDERATION DES CLASSES =====")
print("Patients non urgents :", nombre_non_urgent)
print("Patients urgents :", nombre_urgent)
print("Scale_pos_weight :", round(poids_urgent, 3))

# ============================================================
# 5. MODELE XGBOOST
# ============================================================

xgb = XGBClassifier(
    n_estimators=400,
    max_depth=3,
    learning_rate=0.03,
    min_child_weight=5,
    subsample=0.85,
    colsample_bytree=0.85,
    reg_alpha=0.5,
    reg_lambda=5,
    scale_pos_weight=poids_urgent,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)

modele = Pipeline(steps=[
    ("imputation", SimpleImputer(strategy="median")),
    ("xgboost", xgb)
])

# ============================================================
# 6. ENTRAINEMENT
# ============================================================

print("\n===== ENTRAINEMENT XGBOOST =====")

modele.fit(X_train, y_train)

print("Entraînement terminé.")

# ============================================================
# 7. AJUSTEMENT DU SEUIL SUR VALIDATION
# ============================================================

print("\n===== AJUSTEMENT DU SEUIL =====")

prob_val = modele.predict_proba(X_val)[:, 1]

seuils = np.arange(0.05, 0.81, 0.01)

meilleur_seuil = 0.50
meilleur_f2 = -1

for seuil in seuils:

    pred_val = (prob_val >= seuil).astype(int)

    score_f2 = fbeta_score(
        y_val,
        pred_val,
        beta=2,
        zero_division=0
    )

    if score_f2 > meilleur_f2:
        meilleur_f2 = score_f2
        meilleur_seuil = float(seuil)

print("Seuil sélectionné :", round(meilleur_seuil, 3))
print("F2-score validation :", round(meilleur_f2, 4))

pred_val_final = (
    prob_val >= meilleur_seuil
).astype(int)

print("\nRésultats validation :")
print("Recall :", recall_score(y_val, pred_val_final))
print("Precision :", precision_score(
    y_val, pred_val_final, zero_division=0
))
print("F1-score :", f1_score(
    y_val, pred_val_final, zero_division=0
))

# ============================================================
# 8. EVALUATION FINALE SUR TEST
# ============================================================

print("\n===== EVALUATION FINALE TEST =====")

prob_test = modele.predict_proba(X_test)[:, 1]

pred_test = (
    prob_test >= meilleur_seuil
).astype(int)

matrice = confusion_matrix(y_test, pred_test)

tn, fp, fn, tp = matrice.ravel()

specificite = tn / (tn + fp) if (tn + fp) > 0 else 0

resultats = {
    "modele": "XGBoost NHAMCS2011",
    "seuil": meilleur_seuil,
    "nombre_patients": len(y_test),
    "accuracy": accuracy_score(y_test, pred_test),
    "precision": precision_score(
        y_test, pred_test, zero_division=0
    ),
    "recall_urgent": recall_score(
        y_test, pred_test, zero_division=0
    ),
    "f1_score": f1_score(
        y_test, pred_test, zero_division=0
    ),
    "f2_score": fbeta_score(
        y_test, pred_test, beta=2, zero_division=0
    ),
    "specificite": specificite,
    "balanced_accuracy": balanced_accuracy_score(
        y_test, pred_test
    ),
    "roc_auc": roc_auc_score(y_test, prob_test),
    "pr_auc": average_precision_score(y_test, prob_test),
    "TN": int(tn),
    "FP": int(fp),
    "FN": int(fn),
    "TP": int(tp)
}

for nom, valeur in resultats.items():
    print(f"{nom} : {valeur}")

print("\nMatrice de confusion :")
print(matrice)

print("\nRapport de classification :")
print(classification_report(
    y_test,
    pred_test,
    target_names=["Non urgent", "Urgent"],
    zero_division=0
))

# ============================================================
# 9. SAUVEGARDE
# ============================================================

joblib.dump(
    modele,
    DOSSIER_SORTIE / "xgboost_nhamcs.pkl"
)

pd.DataFrame([resultats]).to_csv(
    DOSSIER_SORTIE / "resultats_test.csv",
    index=False
)

pd.DataFrame({
    "urgence_reelle": y_test,
    "probabilite_urgence": prob_test,
    "urgence_predite": pred_test
}).to_csv(
    DOSSIER_SORTIE / "predictions_test.csv",
    index=False
)

configuration = {
    "modele": "XGBoost",
    "variables": VARIABLES,
    "source": "NHAMCS2011",
    "scale_pos_weight": float(poids_urgent),
    "seuil": float(meilleur_seuil),
    "methode_selection_seuil": "F2-score sur validation",
    "repartition": {
        "train": 0.70,
        "validation": 0.15,
        "test": 0.15
    }
}

with open(
    DOSSIER_SORTIE / "configuration.json",
    "w",
    encoding="utf-8"
) as fichier:
    json.dump(
        configuration,
        fichier,
        indent=4,
        ensure_ascii=False
    )

print("\n===== ENTRAINEMENT ET EVALUATION TERMINES =====")
print("Résultats enregistrés dans :", DOSSIER_SORTIE)