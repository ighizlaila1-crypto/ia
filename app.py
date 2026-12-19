from pathlib import Path
from datetime import datetime

import streamlit as st
import pandas as pd
import joblib


# ============================================================
# 1. CONFIGURATION GENERALE
# ============================================================

st.set_page_config(
    page_title="MEDGUARD",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR
    / "Data"
    / "nouveau_modele_nhamcs"
    / "xgboost_nhamcs.pkl"
)

SEUIL = 0.42

VARIABLES_MODELE = [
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


# ============================================================
# 2. STYLE DE L'APPLICATION - THEME MEDGUARD
# ============================================================

st.markdown("""
<style>

/* Arriere-plan general */
.stApp {
    background-color: #F2F6FC;
}

/* Zone principale */
.main .block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Barre laterale */
[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #0B1F3A 0%,
        #123D68 100%
    );
}

/* Texte de la barre laterale */
[data-testid="stSidebar"] * {
    color: #FFFFFF;
}

/* Titres */
h1 {
    color: #103B66 !important;
    font-weight: 800 !important;
}

h2, h3 {
    color: #17558A !important;
    font-weight: 700 !important;
}

/* Texte general */
p, label {
    color: #334155;
}

/* Cartes statistiques */
div[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #D9E5F2;
    padding: 20px;
    border-radius: 14px;
    box-shadow: 0 4px 12px rgba(15, 50, 90, 0.06);
}

/* Valeurs des statistiques */
div[data-testid="stMetricValue"] {
    color: #1266A8;
    font-weight: 800;
}

/* Formulaire */
div[data-testid="stForm"] {
    background-color: #FFFFFF;
    padding: 25px;
    border-radius: 16px;
    border: 1px solid #DCE6F1;
}

/* Champs de saisie */
div[data-baseweb="input"] > div,
div[data-baseweb="select"] > div {
    background-color: #FFFFFF;
    border-radius: 8px;
    border-color: #C7D7E8;
}

/* Boutons */
div.stButton > button,
div[data-testid="stFormSubmitButton"] button {
    background: linear-gradient(
        90deg,
        #1266A8,
        #1685D4
    );
    color: #FFFFFF;
    border: none;
    border-radius: 9px;
    padding: 10px 18px;
    font-weight: 700;
    transition: 0.2s;
}

/* Survol des boutons */
div.stButton > button:hover,
div[data-testid="stFormSubmitButton"] button:hover {
    background: #0B4778;
    color: #FFFFFF;
    border: none;
}

/* Tableaux */
div[data-testid="stDataFrame"] {
    border: 1px solid #D9E5F2;
    border-radius: 12px;
    overflow: hidden;
}

/* Separateurs */
hr {
    border-color: #D8E3EF;
}

/* Messages */
div[data-testid="stAlert"] {
    border-radius: 10px;
}

/* Navigation */
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    color: #FFFFFF !important;
    font-weight: 600;
}

/* Pied de page */
footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. CHARGEMENT DU MODELE
# ============================================================

@st.cache_resource
def charger_modele():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Modèle introuvable : {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


try:
    modele = charger_modele()

except Exception as e:
    st.error("Impossible de charger le modèle XGBoost.")
    st.code(str(e))
    st.stop()


# ============================================================
# 4. INITIALISATION DE L'HISTORIQUE
# ============================================================

if "historique" not in st.session_state:
    st.session_state.historique = []


# ============================================================
# 5. FONCTION DE PREDICTION
# ============================================================

def realiser_prediction(donnees):

    df_patient = pd.DataFrame(
        [donnees],
        columns=VARIABLES_MODELE
    )

    if list(df_patient.columns) != VARIABLES_MODELE:
        raise ValueError(
            "Les variables transmises au modèle sont incorrectes."
        )

    probabilites = modele.predict_proba(df_patient)[0]

    classes = list(modele.classes_)

    if 1 not in classes:
        raise ValueError(
            "La classe 1 (Urgent) est absente du modèle."
        )

    index_urgent = classes.index(1)

    probabilite_urgence = float(
        probabilites[index_urgent]
    )

    if probabilite_urgence >= SEUIL:
        resultat = "Urgent"
    else:
        resultat = "Non urgent"

    return resultat, probabilite_urgence


# ============================================================
# 6. MENU DE NAVIGATION
# ============================================================

st.sidebar.title("🏥 MEDGUARD")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Nouveau patient",
        "Historique des patients"
    ],
    key="navigation_medguard"
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "Système intelligent de priorisation initiale "
    "des patients aux urgences."
)


# ============================================================
# 7. PAGE DASHBOARD
# ============================================================

if page == "Dashboard":

    st.title("🏥 MEDGUARD")

    st.subheader(
        "Système intelligent de priorisation des patients"
    )

    st.markdown(
        """
        Bienvenue dans **MEDGUARD**.

        Cette application permet de saisir les informations
        initiales d'un patient, d'estimer son niveau d'urgence
        et de consulter la liste des patients enregistrés.
        """
    )

    st.divider()

    nombre_total = len(st.session_state.historique)

    nombre_urgents = sum(
        1 for p in st.session_state.historique
        if p["Résultat"] == "Urgent"
    )

    nombre_non_urgents = sum(
        1 for p in st.session_state.historique
        if p["Résultat"] == "Non urgent"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total des patients",
        nombre_total
    )

    col2.metric(
        "Patients urgents",
        nombre_urgents
    )

    col3.metric(
        "Patients non urgents",
        nombre_non_urgents
    )

    st.divider()

    st.subheader("Fonctionnalités")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 🩺 Nouveau patient")

        st.write(
            "Saisir les informations générales et "
            "les paramètres physiologiques du patient."
        )

    with col2:
        st.markdown("### 📋 Historique")

        st.write(
            "Consulter les patients enregistrés et "
            "leur ordre de priorité estimé."
        )


# ============================================================
# 8. PAGE NOUVEAU PATIENT
# ============================================================

elif page == "Nouveau patient":

    st.title("🩺 Nouveau patient")

    st.write(
        "Veuillez remplir les informations du patient "
        "et ses paramètres physiologiques."
    )

    with st.form("formulaire_patient"):

        st.subheader("Informations générales")

        col1, col2, col3 = st.columns(3)

        with col1:
            patient_id = st.text_input(
                "ID Patient *",
                placeholder="Exemple : PAT-001"
            )

        with col2:
            age = st.number_input(
                "Âge",
                min_value=0,
                max_value=120,
                value=25,
                step=1
            )

        with col3:
            sexe = st.selectbox(
                "Sexe",
                ["Femme", "Homme"]
            )

        st.divider()

        st.subheader("Paramètres physiologiques")

        col1, col2, col3 = st.columns(3)

        with col1:
            systolic_bp = st.number_input(
                "Pression systolique (mmHg)",
                min_value=0.0,
                max_value=300.0,
                value=120.0,
                step=1.0
            )

            diastolic_bp = st.number_input(
                "Pression diastolique (mmHg)",
                min_value=0.0,
                max_value=200.0,
                value=80.0,
                step=1.0
            )

            heart_rate = st.number_input(
                "Fréquence cardiaque (bpm)",
                min_value=0.0,
                max_value=300.0,
                value=80.0,
                step=1.0
            )

        with col2:
            respiratory_rate = st.number_input(
                "Fréquence respiratoire (/min)",
                min_value=0.0,
                max_value=100.0,
                value=18.0,
                step=1.0
            )

            temperature_c = st.number_input(
                "Température (°C)",
                min_value=25.0,
                max_value=45.0,
                value=37.0,
                step=0.1
            )

            spo2 = st.number_input(
                "Saturation en oxygène (%)",
                min_value=0.0,
                max_value=100.0,
                value=98.0,
                step=1.0
            )

        with col3:
            gcs_total = st.number_input(
                "GCS Total",
                min_value=3,
                max_value=15,
                value=15,
                step=1
            )

            pain_score = st.number_input(
                "Pain Score",
                min_value=0.0,
                max_value=10.0,
                value=0.0,
                step=1.0
            )

        st.divider()

        bouton_analyser = st.form_submit_button(
            "Analyser et enregistrer le patient",
            use_container_width=True
        )

    if bouton_analyser:

        if not patient_id.strip():

            st.error(
                "Veuillez saisir l'identifiant du patient."
            )

        else:

            ids_existants = [
                p["ID Patient"]
                for p in st.session_state.historique
            ]

            if patient_id.strip() in ids_existants:

                st.error(
                    "Cet identifiant existe déjà dans l'historique."
                )

            elif (
                systolic_bp == 0
                or diastolic_bp == 0
                or heart_rate == 0
                or respiratory_rate == 0
                or spo2 == 0
            ):

                st.error(
                    "Veuillez vérifier les paramètres physiologiques."
                )

            else:

                donnees = {
                    "age": age,
                    "systolic_bp": systolic_bp,
                    "diastolic_bp": diastolic_bp,
                    "heart_rate": heart_rate,
                    "respiratory_rate": respiratory_rate,
                    "temperature_c": temperature_c,
                    "spo2": spo2,
                    "gcs_total": gcs_total,
                    "pain_score": pain_score
                }

                try:

                    resultat, probabilite = realiser_prediction(
                        donnees
                    )

                    nouveau_patient = {
                        "ID Patient": patient_id.strip(),
                        "Date": datetime.now().strftime(
                            "%d/%m/%Y %H:%M"
                        ),
                        "Âge": age,
                        "Sexe": sexe,
                        "Pression systolique": systolic_bp,
                        "Pression diastolique": diastolic_bp,
                        "Fréquence cardiaque": heart_rate,
                        "Fréquence respiratoire": respiratory_rate,
                        "Température": temperature_c,
                        "SpO2": spo2,
                        "GCS Total": gcs_total,
                        "Pain Score": pain_score,
                        "Résultat": resultat,
                        "Probabilité urgence": round(
                            probabilite * 100, 2
                        )
                    }

                    st.session_state.historique.append(
                        nouveau_patient
                    )

                    st.success(
                        "Patient enregistré avec succès."
                    )

                    st.divider()

                    st.subheader("Résultat de l'analyse")

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "ID Patient",
                        patient_id.strip()
                    )

                    col2.metric(
                        "Probabilité d'urgence",
                        f"{probabilite * 100:.2f}%"
                    )

                    if resultat == "Urgent":

                        st.error(
                            "Résultat : URGENT"
                        )

                    else:

                        st.success(
                            "Résultat : NON URGENT"
                        )

                    st.info(
                        f"Seuil de décision utilisé : {SEUIL}"
                    )

                except Exception as e:

                    st.error(
                        "Une erreur est survenue pendant "
                        "la prédiction."
                    )

                    st.code(str(e))


# ============================================================
# 9. PAGE HISTORIQUE ET PRIORISATION
# ============================================================

elif page == "Historique des patients":

    st.title("📋 Historique des patients")

    st.write(
        "Liste des patients enregistrés, classés "
        "selon leur priorité estimée."
    )

    if len(st.session_state.historique) == 0:

        st.info(
            "Aucun patient enregistré pour le moment."
        )

    else:

        df_historique = pd.DataFrame(
            st.session_state.historique
        )

        nombre_total = len(df_historique)

        nombre_urgents = (
            df_historique["Résultat"] == "Urgent"
        ).sum()

        nombre_non_urgents = (
            df_historique["Résultat"] == "Non urgent"
        ).sum()

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total des patients",
            nombre_total
        )

        col2.metric(
            "Patients urgents",
            int(nombre_urgents)
        )

        col3.metric(
            "Patients non urgents",
            int(nombre_non_urgents)
        )

        st.divider()

        df_historique["Ordre priorité"] = (
            df_historique["Résultat"].map({
                "Urgent": 1,
                "Non urgent": 2
            })
        )

        df_historique = df_historique.sort_values(
            by=[
                "Ordre priorité",
                "Probabilité urgence"
            ],
            ascending=[
                True,
                False
            ]
        ).reset_index(drop=True)

        df_historique.insert(
            0,
            "Rang",
            range(1, len(df_historique) + 1)
        )

        st.subheader("Recherche d'un patient")

        recherche = st.text_input(
            "Rechercher par ID Patient",
            placeholder="Exemple : PAT-001"
        )

        df_affiche = df_historique.copy()

        if recherche.strip():

            df_affiche = df_affiche[
                df_affiche["ID Patient"].str.contains(
                    recherche.strip(),
                    case=False,
                    na=False
                )
            ]

        filtre = st.selectbox(
            "Filtrer par niveau de priorité",
            [
                "Tous les patients",
                "Urgent",
                "Non urgent"
            ],
            key="filtre_historique"
        )

        if filtre != "Tous les patients":

            df_affiche = df_affiche[
                df_affiche["Résultat"] == filtre
            ]

        st.divider()

        st.subheader("Classement et priorisation")

        colonnes_affichage = [
            "Rang",
            "ID Patient",
            "Date",
            "Âge",
            "Sexe",
            "Résultat",
            "Probabilité urgence"
        ]

        st.dataframe(
            df_affiche[colonnes_affichage],
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Le classement place les patients classés urgents "
            "en premier, puis les classe selon leur probabilité "
            "estimée d'urgence."
        )

        with st.expander(
            "Consulter les détails physiologiques des patients"
        ):

            st.dataframe(
                df_affiche.drop(
                    columns=["Ordre priorité"]
                ),
                use_container_width=True,
                hide_index=True
            )

        st.divider()

        st.subheader("Exportation des données")
# ====================================================
        # SUPPRESSION D'UN PATIENT
        # ====================================================

        st.divider()

        st.subheader("🗑️ Supprimer un patient")

        liste_ids = [
            p["ID Patient"]
            for p in st.session_state.historique
        ]

        patient_a_supprimer = st.selectbox(
            "Sélectionner le patient à supprimer",
            liste_ids,
            key="selection_suppression_patient"
        )

        if st.button(
            "Supprimer le patient sélectionné",
            key="btn_supprimer_patient",
            use_container_width=True
        ):

            st.session_state.historique = [
                p
                for p in st.session_state.historique
                if p["ID Patient"] != patient_a_supprimer
            ]

            st.success(
                f"Le patient {patient_a_supprimer} a été supprimé."
            )

            st.rerun()
        df_export = df_historique.drop(
            columns=["Ordre priorité"]
        )

        csv = df_export.to_csv(
            index=False
        ).encode("utf-8-sig")

        st.download_button(
            label="📥 Télécharger l'historique CSV",
            data=csv,
            file_name="historique_MEDGUARD.csv",
            mime="text/csv",
            use_container_width=True
        )

        st.divider()

        if st.button(
            "Effacer tout l'historique",
            type="secondary"
        ):

            st.session_state.historique = []

            st.success(
                "Historique effacé."
            )

            st.rerun()


# ============================================================
# 10. AVERTISSEMENT
# ============================================================

st.sidebar.markdown("---")

st.sidebar.caption(
    "MEDGUARD est un prototype académique. "
    "Les résultats du modèle ne remplacent pas "
    "l'évaluation d'un professionnel de santé."
)
