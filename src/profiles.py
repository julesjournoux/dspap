"""Profils de vitesse horaires (tronçon x heure), valeurs manquantes et imputation."""

import os

import pandas as pd

from src import config


def speed_profile(df, col="speed"):
    """Vitesse moyenne par tronçon (lignes) et par heure (colonnes 0-23)."""
    return df.groupby(["link_id", "hour"])[col].mean().unstack()


def nan_agrege(sp, jours):
    """Part de cases vides (%) par heure sur le profil moyen de plusieurs jours.
    Une case n'est vide que si le tronçon n'a été observé à cette heure aucun des jours."""
    profil_moyen = pd.concat([sp[d] for d in jours]).groupby(level=0).mean()
    return profil_moyen.isna().mean() * 100


def imputer_speed_profile(speed_profile, max_nan=config.MAX_NAN_IMPUTATION):
    """Garde les tronçons avec au plus max_nan heures manquantes, puis remplace chaque heure
    manquante par la vitesse moyenne du tronçon sur les heures observées du même jour.

    Renvoie (profil filtré avec NaN, profil filtré imputé).
    Même résultat que le SimpleImputer(strategy="mean") appliqué tronçon par tronçon, en plus rapide.
    """
    sub = speed_profile[speed_profile.isna().sum(axis=1) <= max_nan]
    imp = sub.T.fillna(sub.mean(axis=1)).T
    return sub, imp


def courbe_reseau(imp, stat="median"):
    """Vitesse du réseau par heure, à partir d'une matrice imputée (tronçons x heures)."""
    return imp.median() if stat == "median" else imp.mean()


def classer_links_imputation(sub, min_jours=0.8):
    """Tronçons présents (après filtre) dans au moins min_jours des jours,
    triés par nombre moyen d'heures imputées par jour. `sub` = {date: profil filtré}."""
    nan_par_jour = pd.concat([s.isna().sum(axis=1).rename(d) for d, s in sub.items()], axis=1)
    stats = pd.DataFrame({"jours_presents": nan_par_jour.notna().sum(axis=1),
                          "heures_imputees_moy": nan_par_jour.mean(axis=1)})
    stats = stats[stats["jours_presents"] >= min_jours * len(sub)]
    return stats.sort_values("heures_imputees_moy", ascending=False)


def fcd_impute_jour(fcd, imp, date):
    """Points GPS d'un jour avec la vitesse imputée de leur (tronçon, heure).

    - speed         : vitesse recalculée (peut être NaN) ;
    - speed_imputed : valeur du profil imputé ;
    - speed_imp     : speed si elle existe, sinon speed_imputed.
    Seuls les tronçons gardés par l'imputation sont conservés (jointure interne).
    """
    imp_long = imp.stack().rename("speed_imputed").reset_index()
    imp_long.columns = ["link_id", "hour", "speed_imputed"]
    df = fcd.merge(imp_long, on=["link_id", "hour"], how="inner")
    df["speed_imp"] = df["speed"].fillna(df["speed_imputed"])
    df["date"] = date
    return df


def sauver_csv(fcd, imp, jours, chemin):
    """Écrit UN SEUL csv en ajoutant les jours un par un (évite de tout garder en mémoire).
    `fcd` et `imp` sont des dictionnaires {date: DataFrame}."""
    if os.path.exists(chemin):
        os.remove(chemin)
    for d in jours:
        df = fcd_impute_jour(fcd[d], imp[d], d)
        df.to_csv(chemin, mode="a", header=not os.path.exists(chemin), index=False)
        print(f"{d} : {len(df)} lignes écrites")
