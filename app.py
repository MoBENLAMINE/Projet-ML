"""Application : durée de séjour prédite et intervalles calibrés, pour un patient.

Lancer (depuis le dossier projet-ml) :
    streamlit run app.py
Prérequis : models/modele_app.joblib (commande : python main.py deployer --jeu reel --jitter).
Outil pédagogique du projet ML (EMI 2026). Estimation statistique, pas un avis médical.
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.deploiement import CHEMIN, LIBELLES_AGE, charger, predire  # noqa: E402


@st.cache_resource
def modele():
    return charger()


st.set_page_config(page_title="Durée de séjour hospitalier", page_icon="🏥")
st.title("Durée de séjour hospitalier")
st.caption("Projet ML (EMI 2026). Estimation statistique à partir des informations connues à l'admission. "
           "Ce n'est pas un avis médical.")

art = modele()
if art is None:
    st.error(f"Modèle introuvable : {CHEMIN}. Lancer `python main.py deployer --jeu reel --jitter`.")
    st.stop()

cat = art["categories"]
st.subheader("Patient")
col1, col2 = st.columns(2)
with col1:
    age = st.selectbox("Tranche d'âge", range(10), format_func=lambda i: LIBELLES_AGE[i], index=6)
    gender = st.selectbox("Sexe", cat["gender"])
    race = st.selectbox("Origine (race)", cat["race"])
    admission_type = st.selectbox("Type d'admission (code)", cat["admission_type_id"])
with col2:
    admission_source = st.selectbox("Source d'admission (code)", cat["admission_source_id"])
    payer = st.selectbox("Assureur (code)", cat["payer_code"])
    specialite = st.selectbox("Spécialité du médecin admettant", cat["medical_specialty"])
    nb_out = st.number_input("Visites ambulatoires l'année précédente", 0, 50, 0)
    nb_urg = st.number_input("Passages aux urgences l'année précédente", 0, 50, 0)
    nb_hosp = st.number_input("Séjours hospitaliers l'année précédente", 0, 50, 0)

if st.button("Estimer la durée de séjour", type="primary"):
    patient = {"race": race, "gender": gender, "age": age, "admission_type_id": admission_type,
               "admission_source_id": admission_source, "payer_code": payer,
               "medical_specialty": specialite, "number_outpatient": nb_out,
               "number_emergency": nb_urg, "number_inpatient": nb_hosp}
    p = predire(art, patient)
    st.metric("Durée médiane estimée", f"{p['mediane']:.1f} jours")
    c80, c90 = st.columns(2)
    c80.metric("Intervalle 80 %", f"{p['lo80']:.1f} à {p['hi80']:.1f} jours")
    c90.metric("Intervalle 90 %", f"{p['lo90']:.1f} à {p['hi90']:.1f} jours")
    st.info("Un intervalle à 80 % signifie qu'en moyenne, sur l'ensemble des patients, environ 8 séjours sur 10 "
            "tombent dans cette plage. Cette garantie vaut pour l'ensemble des patients, pas pour un patient "
            "donné. Elle est vérifiée sur le jeu de test (voir le README).")
