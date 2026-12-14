"""Constantes partagées : une seule source de vérité."""
SEED = 42
QUANTILES = [0.05, 0.10, 0.50, 0.90, 0.95]
QCOLS = ["q05", "q10", "q50", "q90", "q95"]
# niveau d'intervalle -> (alpha, colonne basse, colonne haute)
NIVEAUX = {80: (0.20, "q10", "q90"), 90: (0.10, "q05", "q95")}

# Scénario A : uniquement ce qui est connu À L'ADMISSION (à valider à trois)
FEATURES_A = [
    "race", "gender", "age",
    "admission_type_id", "admission_source_id", "payer_code", "medical_specialty",
    "number_outpatient", "number_emergency", "number_inpatient",
]
FEATURES_SYNTH = ["A", "U", "K"]

# Jamais dans X : identifiants, cible, variables connues seulement après l'admission
INTERDITES = [
    "encounter_id", "patient_nbr", "time_in_hospital", "y",
    "num_lab_procedures", "num_procedures", "num_medications", "number_diagnoses",
    "diag_1", "diag_2", "diag_3", "max_glu_serum", "A1Cresult", "change",
    "diabetesMed", "discharge_disposition_id", "readmitted",
]


def bornes(jeu):
    """Bornes physiques de la cible. Réel et synthétique borné : 1 à 14 jours."""
    if jeu in ("reel_jitter", "synth_bornee_jitter"):
        return 0.5, 14.5
    if jeu in ("reel", "synth_bornee"):
        return 1.0, 14.0
    return 0.0, None
