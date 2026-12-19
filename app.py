from pathlib import Path
import streamlit as st
import pandas as pd
import joblib
import json
from datetime import datetime
st.write("TEST APP STARTED")
st.write("Python file:", __file__)
st.write("Files:", [f.name for f in Path(__file__).resolve().parent.iterdir()])
# =====================================================
# 1. CONFIGURATION
# =====================================================


BASE_DIR = Path(___file___).resolve().parent

MODEL_PATH = BASE_DIR / "xgboost_nhamcs.pkl"

@st.cache_resource
def charger_modele():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Modèle introuvable : {MODEL_PATH}")
    return joblib.load(MODEL_PATH)
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "xgboost_nhamcs.pkl"

SEUIL = 0.42

@st.cache_resource
def charger_modele():
    print("Chemin recherche :", MODEL_PATH)
    print("Fichier existe :", MODEL_PATH.exists())

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)

try:
    modele = charger_modele()
except Exception as e:
    st.error("Erreur de chargement du modèle")
    st.exception(e)
    st.stop()
# =====================================================
# 2. STYLE CSS
# =====================================================

st.markdown("""
<style>

.stApp {
    background-color: #F3F6FB;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #102A43, #164E72);
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #12304A;
    margin-bottom: 5px;
}

.subtitle {
    color: #64748B;
    font-size: 15px;
    margin-bottom: 25px;
}

.section-title {
    color: #12304A;
    font-size: 23px;
    font-weight: 700;
    margin-top: 15px;
}

.metric-card {
    background: white;
    padding: 22px;
    border-radius: 14px;
    border-left: 5px solid #1597BB;
    box-shadow: 0 3px 12px rgba(0,0,0,0.05);
    min-height: 120px;
}

.metric-label {
    color: #64748B;
    font-size: 14px;
}

.metric-value {
    color: #12304A;
    font-size: 28px;
    font-weight: 800;
    margin-top: 8px;
}

.info-card {
    background: white;
    padding: 20px;
    border-radius: 14px;
    box-shadow: 0 3px 12px rgba(0,0,0,0.05);
}

div.stButton > button {
    background-color: #087EA4;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 10px 22px;
    font-weight: 700;
}

div.stButton > button:hover {
    background-color: #075D7A;
    color: white;
}

div[data-testid="stFormSubmitButton"] button {
    background-color: #087EA4;
    color: white;
    border-radius: 9px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# 3. CHARGEMENT DU MODELE
# =====================================================

@st.cache_resource
def charger_modele():
    return joblib.load(MODEL_PATH)

if not MODEL_PATH.exists():
    st.error("Le fichier du modèle XGBoost est introuvable.")
    st.stop()

try:
    modele = charger_modele()
except Exception as erreur:
    st.error(f"Erreur de chargement du modèle : {erreur}")
    st.stop()

# =====================================================
# 4. INITIALISATION DE L'HISTORIQUE
# =====================================================

if "historique" not in st.session_state:
    st.session_state.historique = []

# =====================================================
# 5. SIDEBAR ET NAVIGATION
# =====================================================

with st.sidebar:
    st.markdown("# 🏥 MEDGUARD")
    st.caption("AI Emergency Triage System")
    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Tableau de bord",
            "Nouveau patient",
            "Historique",
            "Évaluation du modèle",
            "À propos du modèle"
        ]
    )

    st.divider()
    st.markdown("### État du système")
    st.success("Modèle XGBoost chargé")
    st.info("Seuil de décision : 0.42")

    st.caption("Prototype académique - 2026")

# =====================================================
# 6. TABLEAU DE BORD
# =====================================================

if page == "Tableau de bord":

    st.markdown('<div class="main-title">Tableau de bord</div>',
                unsafe_allow_html=True)

    st.markdown(
        '<div class="subtitle">Vue globale du système intelligent de triage médical</div>',
        unsafe_allow_html=True
    )

    total = len(st.session_state.historique)
    urgents = sum(
        p["Classe"] == "Urgent"
        for p in st.session_state.historique
    )
    non_urgents = total - urgents

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Patients évalués</div>
            <div class="metric-value">{total}</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Patients urgents</div>
            <div class="metric-value" style="color:#DC4545">{urgents}</div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Patients non urgents</div>
            <div class="metric-value" style="color:#15966A">{non_urgents}</div>
        </div>
        """, unsafe_allow_html=True)

    with c4:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Seuil de décision</div>
            <div class="metric-value">42 %</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-title">Activité du système</div>',
                unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="info-card">', unsafe_allow_html=True)
        st.subheader("Répartition des patients")

        if total > 0:
            repartition = pd.DataFrame({
                "Catégorie": ["Urgents", "Non urgents"],
                "Nombre": [urgents, non_urgents]
            })
            st.bar_chart(
                repartition.set_index("Catégorie"),
                color="#1597BB"
            )
        else:
            st.info("Aucune prédiction enregistrée pour le moment.")

        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="info-card">', unsafe_allow_html=True)
        st.subheader("Informations du modèle")

        st.write("**Algorithme :** XGBoost")
        st.write("**Base externe :** NHAMCS 2011")
        st.write("**Nombre de variables :** 10")
        st.write("**Seuil :** 0.42")
        st.write("**Type :** Classification binaire")

        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">Dernières évaluations</div>',
                unsafe_allow_html=True)

    if total > 0:
        tableau = pd.DataFrame(st.session_state.historique)
        st.dataframe(tableau.tail(5), use_container_width=True)
    else:
        st.info("Les nouvelles évaluations apparaîtront ici.")

# =====================================================
# 7. NOUVEAU PATIENT
# =====================================================

elif page == "Nouveau patient":

    st.markdown('<div class="main-title">Évaluation d’un nouveau patient</div>',
                unsafe_allow_html=True)

    st.markdown(
        '<div class="subtitle">Saisir les paramètres cliniques pour obtenir une estimation du niveau d’urgence.</div>',
        unsafe_allow_html=True
    )

    with st.form("patient_form"):

        st.subheader("Informations générales")

        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input(
                "Âge (années)", 0, 120, 35
            )

            sex = st.selectbox(
                "Sexe",
                ["F", "M"],
                format_func=lambda x: "Femme" if x == "F" else "Homme"
            )

            pain_score = st.number_input(
                "Score de douleur", 0, 10, 0
            )

            gcs_total = st.number_input(
                "Score GCS", 3, 15, 15
            )

            systolic_bp = st.number_input(
                "Pression artérielle systolique (mmHg)",
                0, 300, 120
            )

        with col2:
            diastolic_bp = st.number_input(
                "Pression artérielle diastolique (mmHg)",
                0, 200, 80
            )

            heart_rate = st.number_input(
                "Fréquence cardiaque (bpm)",
                0, 250, 80
            )

            respiratory_rate = st.number_input(
                "Fréquence respiratoire (cycles/min)",
                0, 100, 18
            )

            temperature_c = st.number_input(
                "Température (°C)",
                25.0, 45.0, 37.0
            )

            spo2 = st.number_input(
                "Saturation en oxygène (%)",
                0, 100, 98
            )

        submitted = st.form_submit_button(
            "Lancer l'évaluation"
        )

    if submitted:

        donnees = pd.DataFrame([{
            "age": age,
            "sex": sex,
            "systolic_bp": systolic_bp,
            "diastolic_bp": diastolic_bp,
            "heart_rate": heart_rate,
            "respiratory_rate": respiratory_rate,
            "temperature_c": temperature_c,
            "spo2": spo2,
            "pain_score": pain_score,
            "gcs_total": gcs_total
        }])

        try:
            probabilite = float(
                modele.predict_proba(donnees)[0][1]
            )

            prediction = int(probabilite >= SEUIL)

            classe = "Urgent" if prediction == 1 else "Non urgent"

            st.divider()
            st.subheader("Résultat de la classification")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Probabilité estimée d'urgence",
                    f"{probabilite * 100:.2f}%"
                )

            with col2:
                st.metric(
                    "Seuil de décision",
                    f"{SEUIL * 100:.0f}%"
                )

            st.progress(probabilite)

            if prediction == 1:
                st.error("🔴 PATIENT CLASSÉ URGENT")
            else:
                st.success("🟢 PATIENT CLASSÉ NON URGENT")

            st.warning(
                "Cette classification est une estimation expérimentale. "
                "Elle ne remplace jamais le jugement du personnel médical."
            )

            nouveau = {
                "Date": datetime.now().strftime("%d/%m/%Y %H:%M"),
                "Âge": age,
                "Sexe": sex,
                "Probabilité": round(probabilite * 100, 2),
                "Classe": classe
            }

            st.session_state.historique.append(nouveau)

        except Exception as erreur:
            st.error(f"Erreur pendant la prédiction : {erreur}")

# =====================================================
# 8. HISTORIQUE
# =====================================================

elif page == "Historique":

    st.markdown('<div class="main-title">Historique des patients</div>',
                unsafe_allow_html=True)

    if st.session_state.historique:

        historique_df = pd.DataFrame(
            st.session_state.historique
        )

        st.dataframe(
            historique_df,
            use_container_width=True
        )

        fichier = historique_df.to_csv(
            index=False
        ).encode("utf-8-sig")

        st.download_button(
            "Télécharger l'historique CSV",
            data=fichier,
            file_name="historique_medguard.csv",
            mime="text/csv"
        )

        if st.button("Effacer l'historique"):
            st.session_state.historique = []
            st.rerun()

    else:
        st.info("Aucun patient évalué pour le moment.")

# =====================================================
# 9. EVALUATION DU MODELE
# =====================================================

elif page == "Évaluation du modèle":

    st.markdown('<div class="main-title">Évaluation des performances</div>',
                unsafe_allow_html=True)

    st.markdown(
        '<div class="subtitle">Résultats du modèle XGBoost sur le jeu de test externe NHAMCS.</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3, col4 = st.columns(4)

    indicateurs = [
        ("Accuracy", "50.43%"),
        ("Recall urgent", "68.06%"),
        ("F1-score", "25.01%"),
        ("ROC-AUC", "62.86%")
    ]

    for colonne, (nom, valeur) in zip(
        [col1, col2, col3, col4], indicateurs
    ):
        with colonne:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">{nom}</div>
                <div class="metric-value">{valeur}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown('<div class="section-title">Matrice de confusion</div>',
                unsafe_allow_html=True)

    matrice = pd.DataFrame(
        [[1913, 2073], [176, 375]],
        index=["Réel non urgent", "Réel urgent"],
        columns=["Prédit non urgent", "Prédit urgent"]
    )

    st.dataframe(
        matrice.style.background_gradient(cmap="Blues"),
        use_container_width=True
    )

    st.caption(
        "Résultats du test externe avec le seuil de décision 0.42."
    )

    st.warning(
        "Les performances restent limitées, notamment en précision. "
        "Le modèle est expérimental et ne doit pas être utilisé "
        "pour prendre seul une décision médicale."
    )

# =====================================================
# 10. A PROPOS DU MODELE
# =====================================================

elif page == "À propos du modèle":

    st.markdown('<div class="main-title">À propos de MEDGUARD</div>',
                unsafe_allow_html=True)

    st.markdown("""
    <div class="info-card">
        <h3 style="color:#087EA4;">MEDGUARD - AI Emergency Triage</h3>
        <p>
        MEDGUARD est un prototype académique basé sur
        l'intelligence artificielle pour aider à la
        priorisation initiale des patients aux urgences.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Architecture du modèle")

    st.write("**Algorithme :** XGBoost")
    st.write("**Base de données :** NHAMCS 2011")
    st.write("**Type de problème :** Classification binaire")
    st.write("**Seuil de décision :** 0.42")

    st.markdown("### Variables utilisées")

    variables = [
        "age",
        "sex",
        "systolic_bp",
        "diastolic_bp",
        "heart_rate",
        "respiratory_rate",
        "temperature_c",
        "spo2",
        "pain_score",
        "gcs_total"
    ]

    st.write(variables)

    st.info(
        "MEDGUARD est un outil de démonstration académique. "
        "Toute décision de triage doit être validée par un professionnel de santé."
    )

# =====================================================
# 11. FOOTER
# =====================================================

st.divider()

st.markdown(
    "<center style='color:#64748B;'>MEDGUARD © 2026 | "
    "Système intelligent de priorisation des urgences</center>",
    unsafe_allow_html=True
)
