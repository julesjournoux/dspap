"""Analyse de sensibilité de la définition de la congestion : seuil theta et durée minimale k.

Toutes les fonctions prennent `ref`, le panel des tronçons de référence (sortie de congestion.add_ratio,
filtrée sur ff_source == "own"), avec les colonnes link_id, date, bin, hour, period, day_type, ratio.
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src import config
from src import congestion as cg
from src.ranking import taux_congestion

PERIODES_NORMALES = ["train", "nov_test", "feb"]


def masques(ref):
    """Masques booléens utilisés par tous les critères.

    - normal : jours de semaine des périodes normales (train, nov_test, feb) ;
    - pic    : normal ET heure de pointe (config.PEAKS) ;
    - nuit   : normal ET 0 h - 5 h, où la congestion est très peu plausible ;
    - confi  : jours de semaine du confinement.
    """
    normal = ref.period.isin(PERIODES_NORMALES) & (ref.day_type == "weekday")
    en_pointe = (ref.hour.between(*config.PEAKS["morning"]) | ref.hour.between(*config.PEAKS["evening"]))
    pic = normal & en_pointe
    nuit = normal & (ref.hour < 5)
    confi = (ref.period == "mar_lockdown") & (ref.day_type == "weekday")
    return normal, pic, nuit, confi


def liens_communs(ref, min_cases=8):
    """Tronçons observés au moins min_cases quarts d'heure à la fois en période normale
    (jours de semaine) et pendant le confinement (jours de semaine)."""
    normal, _, _, confi = masques(ref)
    n_normal = ref[normal].groupby("link_id").size()
    n_confi = ref[confi].groupby("link_id").size()
    return n_normal[n_normal >= min_cases].index.intersection(n_confi[n_confi >= min_cases].index)


def criteres(ref, flag):
    """Les critères de qualité d'une étiquette de congestion `flag` (Series booléenne alignée sur ref)."""
    normal, pic, nuit, confi = masques(ref)
    communs = ref.link_id.isin(liens_communs(ref))
    df = ref.assign(congested=flag)
    a = taux_congestion(df[df.period == "train"])
    b = taux_congestion(df[df.period == "nov_test"])
    idx = a.index.intersection(b.index)
    part_normale_communs = flag[normal & communs].mean()
    return {
        "normal weekdays (%)": 100 * flag[normal].mean(),
        "peak (%)": 100 * flag[pic].mean(),
        "night (%)": 100 * flag[nuit].mean(),
        "lockdown / normal": (flag[confi & communs].mean() / part_normale_communs
                              if part_normale_communs > 0 else np.nan),
        "Spearman train-test": (spearmanr(a[idx], b[idx]).statistic
                                if len(idx) >= 10 and a[idx].nunique() > 1 and b[idx].nunique() > 1 else np.nan),
    }


def grille_sensibilite(ref, thetas=config.THETAS, ks=(1, 2, 3, 4)):
    """Un ligne par couple (theta, k) avec tous les critères. Relance label_panel pour chaque couple."""
    lignes = []
    for theta in thetas:
        for k in ks:
            flag = cg.label_panel(ref, theta, k)
            lignes.append({"theta": theta, "k": k, **criteres(ref, flag)})
    return pd.DataFrame(lignes)


def courbe_compromis(ref, thetas=np.round(np.arange(0.30, 0.951, 0.05), 2), k=config.MIN_RUN):
    """Pour chaque theta : part de cases congestionnées la nuit (fausses alertes probables)
    et aux heures de pointe, jours de semaine normaux."""
    _, pic, nuit, _ = masques(ref)
    lignes = []
    for theta in thetas:
        flag = cg.label_panel(ref, theta, k)
        lignes.append({"theta": theta, "night (%)": 100 * flag[nuit].mean(), "peak (%)": 100 * flag[pic].mean()})
    return pd.DataFrame(lignes)


def episodes_bruts(ref, theta=config.THETA):
    """Épisodes de ratio < theta SANS règle de durée : une ligne par suite de quarts d'heure consécutifs
    observés et lents, sur un même tronçon et un même jour (un quart d'heure manquant coupe l'épisode,
    comme dans congestion.label_congestion). Colonnes : link_id, date, period, day_type, debut (heure), longueur."""
    t = ref.loc[ref.ratio < theta, ["link_id", "date", "bin", "hour", "period", "day_type"]]
    t = t.sort_values(["link_id", "date", "bin"])
    prec = t.shift(1)
    nouveau = ((t.link_id != prec.link_id) | (t.date != prec.date)
               | ((t.bin - prec.bin) != pd.Timedelta(config.BIN)))
    numero = nouveau.cumsum()
    return t.groupby(numero).agg(
        link_id=("link_id", "first"), date=("date", "first"),
        period=("period", "first"), day_type=("day_type", "first"),
        debut=("hour", "first"), longueur=("bin", "size"),
    ).reset_index(drop=True)


def effet_couverture(ref, theta=config.THETA, ks=(1, 2, 3, 4), n_classes=3):
    """Part de cases congestionnées selon la couverture du (tronçon, jour), pour plusieurs k.
    La couverture = nombre de quarts d'heure observés ce jour-là, découpée en n_classes classes de même effectif.
    Renvoie aussi la part conservée par rapport à k = 1, pour voir quels tronçons la règle de durée pénalise."""
    normal, _, _, _ = masques(ref)
    r = ref[normal]
    couverture = r.groupby(["link_id", "date"]).bin.transform("size")
    noms = ["low", "medium", "high"] if n_classes == 3 else None
    classe = pd.qcut(couverture.rank(method="first"), n_classes, labels=noms)
    tab = pd.DataFrame({k: cg.label_panel(r, theta, k).groupby(classe, observed=True).mean() * 100 for k in ks})
    tab.index.name = "coverage of the (link, day)"
    tab.columns = [f"k = {k}" for k in ks]
    conserve = tab.div(tab.iloc[:, 0], axis=0) * 100
    return tab.round(2), conserve.round(0)


def robustesse_classement(ref, thetas=config.THETAS, k=config.MIN_RUN, theta_ref=config.THETA, n=50):
    """Recouvrement (indice de Jaccard) entre les n tronçons les plus congestionnés obtenus avec theta_ref
    et ceux obtenus avec chaque autre theta (jours de semaine normaux)."""
    normal, _, _, _ = masques(ref)
    r = ref[normal]
    tops = {}
    for theta in thetas:
        taux = taux_congestion(r.assign(congested=cg.label_panel(r, theta, k)))
        tops[theta] = set(taux.sort_values(ascending=False).head(n).index)
    base = tops[theta_ref]
    return pd.Series({t: len(base & s) / len(base | s) for t, s in tops.items()},
                     name=f"Jaccard with theta = {theta_ref} (top {n})").round(2)
