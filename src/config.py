
"""Configuration of the DSPAP project : paths, calendar and common parameters."""

from pathlib import Path
import pandas as pd

# --- Chemins ---
ROOT = Path(__file__).resolve().parent.parent
BASEPATH = ROOT / "data"                     # CSV journaliers FCD
SIG_DIR = BASEPATH / "Lyon SIG"              # shapefile du réseau
CACHE_DIR = ROOT / "data_processed"          # cache parquet (à mettre dans le .gitignore)
FIG_DIR = ROOT / "figures"
RESULTATS_DIR = ROOT / "resultats"

# --- Format des fichiers FCD ---
COLONNES_FCD = ['deviceID', 'lat', 'lon', 'speed', 'heading', 'datetime', 'link_id']

# --- Calendrier ---
PERIODS = {
    "train":        ("2019-11-04", "2019-11-10"),   # vitesse libre apprise ici uniquement
    "nov_test":     ("2019-11-11", "2019-11-17"),
    "feb":          ("2020-02-03", "2020-02-09"),
    "mar_early":    ("2020-03-11", "2020-03-15"),
    "mar_lockdown": ("2020-03-16", "2020-03-24"),
}
HOLIDAYS = ["2019-11-11"]

JOURS = [d.strftime("%Y-%m-%d")
         for debut, fin in PERIODS.values()
         for d in pd.date_range(debut, fin)]
SEMAINE = [j for j in JOURS if pd.Timestamp(j).weekday() < 5 and j not in HOLIDAYS]
WEEKEND = [j for j in JOURS if pd.Timestamp(j).weekday() >= 5]

# --- Nettoyage ---
LAT_MIN, LAT_MAX, LON_MIN, LON_MAX = 45, 46.5, 4, 5.5   # à harmoniser avec le 01 (45.4-46.1 / 4.4-5.3)
V_MAX, DT_MIN, DT_MAX = 160, 3, 120                     # km/h, s, s
STOP_MAX_S = 300

# --- Agrégation ---
BIN = "15min"
MIN_OBS = 3                # (MIN_POINTS) points GPS minimum par case tronçon x quart d'heure

# --- Vitesse libre ---
FF_PCTL = 85               # (PERCENTILE_REF)
MIN_BINS = 20              # (MIN_QH_REF) cellules minimum par tronçon
MIN_BINS_FF = 6            # cellules de train minimum pour estimer la vitesse à vide d'un tronçon (section 4-5)
MIN_FF = 10                # (V_REF_MIN) km/h

# --- Congestion ---
THETA = 0.6
MIN_RUN = 2                # (DUREE_MIN_QH)
THETAS = [0.4, 0.5, 0.6, 0.7, 0.8]
PEAKS = {"morning": (7, 9.5), "evening": (16.5, 19)}

# --- Réseau et classement ---
CRS_METRIQUE = 2154        # Lambert-93, pour les longueurs en mètres
CAT_KMH = {1: 130, 2: 130, 3: 100, 4: 90, 5: 70, 6: 50, 7: 30, 8: 10}   # du 01
PERCENTILE_VMAX = 95
MIN_QH_VMAX = 20
MIN_QH_OBS_JOUR = 16

# --- Imputation ---
MAX_NAN_IMPUTATION = 12    # heures manquantes maximum par tronçon

COULEURS = {"train": "C0", "nov_test": "C1", "feb": "C2", "mar_early": "C3", "mar_lockdown": "C4"}



# --- Prévision (sections 4-5 du rapport) ---
RANDOM_STATE = 42                                    # une seule graine pour tout le notebook
TRAIN_SHARE = 0.75                                   # part des jours en train (découpage chronologique)
HORIZON = 2                                          # horizon principal : 2 pas = 30 min
HORIZONS = (1, 2, 4)                                 # 15, 30, 60 min
MAX_GAP_S, DIST_TO_LINK, MIN_PASSAGES = 900, 800, 5  # passage < 15 min, tronçons à < 800 m, >= 5 passages
K_GRAPH_NEIGHBORS = 3                                # nombre de voisins utilisés comme variables