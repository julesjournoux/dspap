"""Classement des routes : vitesse maximale (partie A) et temps de congestion par jour (partie B).

Toutes les fonctions travaillent sur le `panel` de congestion.py (une ligne par tronçon x quart d'heure x jour,
colonnes link_id, date, bin, hour, period, day_type, med_speed, ff_speed, ff_source, ratio, congested),
pour que le classement repose sur la même définition de la congestion que le reste du projet.
"""

import pandas as pd

from src import config

MINUTES_PAR_CASE = pd.Timedelta(config.BIN).total_seconds() / 60     # 15 min


# ----------------------------------------------------------------------------------------------
# Partie A : vitesse maximale
# ----------------------------------------------------------------------------------------------
def plage_vitesse_autorisee(speed_cat):
    """Traduit la catégorie NAVTEQ en texte lisible. Le numéro devant garde l'ordre dans les tableaux."""
    plages = {1: "1) > 130 km/h", 2: "2) 101-130 km/h", 3: "3) 91-100 km/h", 4: "4) 71-90 km/h",
              5: "5) 51-70 km/h", 6: "6) 31-50 km/h", 7: "7) 11-30 km/h"}
    return plages.get(speed_cat, "8) < 11 km/h")


def classe_de_vitesse(v):
    """Range une vitesse (km/h) dans une classe. Mêmes bornes que les limitations françaises."""
    if pd.isna(v):
        return "non observée"
    elif v <= 30:
        return "1. <= 30 km/h"
    elif v <= 50:
        return "2. 31-50 km/h"
    elif v <= 70:
        return "3. 51-70 km/h"
    elif v <= 90:
        return "4. 71-90 km/h"
    elif v <= 110:
        return "5. 91-110 km/h"
    else:
        return "6. > 110 km/h"


def vitesse_max_pratiquee(panel, percentile=config.PERCENTILE_VMAX, min_qh=config.MIN_QH_VMAX, col="med_speed"):
    """Vitesse max pratiquée = percentile des vitesses par quart d'heure du tronçon, sur tous les jours.
    Seulement pour les tronçons observés au moins min_qh quarts d'heure."""
    g = panel.groupby("link_id")[col]
    vmax = pd.DataFrame({"vmax_pratiquee": g.quantile(percentile / 100), "nb_qh_observes": g.size()})
    return vmax[vmax["nb_qh_observes"] >= min_qh].reset_index()


def tableau_par_classe(routes, colonne_classe):
    """Nombre de tronçons, km et nombre de rues par classe de vitesse."""
    tab = routes.groupby(colonne_classe).agg(
        nb_troncons=("link_id", "size"),
        km=("longueur_m", lambda x: x.sum() / 1000),
        nb_rues=("rue", "nunique"),
    )
    tab["part_km_%"] = 100 * tab["km"] / tab["km"].sum()
    return tab.round(1)


def classement_rues_vmax(routes):
    """Une ligne par rue : médiane des vitesses max de ses tronçons (pas le max, trop sensible à un seul tronçon)."""
    rues = routes[routes.vmax_pratiquee.notna()].groupby("rue").agg(
        vmax_pratiquee=("vmax_pratiquee", "median"),
        nb_troncons=("link_id", "size"),
        km=("longueur_m", lambda x: x.sum() / 1000),
        vmax_autorisee=("vmax_autorisee", lambda x: x.mode().iloc[0]),   # catégorie la plus fréquente
    )
    rues["classe_vmax"] = rues["vmax_pratiquee"].apply(classe_de_vitesse)
    return rues.sort_values("vmax_pratiquee", ascending=False).round(1)


# ----------------------------------------------------------------------------------------------
# Partie B : temps de congestion
# ----------------------------------------------------------------------------------------------
def taux_congestion(panel, min_cases=8, col="congested"):
    """Part des quarts d'heure observés qui sont congestionnés, par tronçon (au moins min_cases observés)."""
    g = panel.groupby("link_id")[col].agg(["mean", "size"])
    return g[g["size"] >= min_cases]["mean"].rename("taux")


def temps_congestion_par_jour(panel, reseau, col="congested"):
    """Une ligne par (tronçon, jour) : quarts d'heure observés et congestionnés, en minutes et en part.
    `panel[col]` doit déjà contenir l'étiquette de congestion (congestion.label_panel)."""
    t = panel.merge(reseau[["link_id", "rue"]], on="link_id", how="left")
    par_jour = t.groupby(["link_id", "date"]).agg(
        rue=("rue", "first"),
        period=("period", "first"),
        day_type=("day_type", "first"),
        qh_observes=(col, "size"),
        qh_congestion=(col, "sum"),
        ratio_moyen=("ratio", "mean"),
    ).reset_index()
    par_jour["min_observees"] = par_jour["qh_observes"] * MINUTES_PAR_CASE
    par_jour["min_congestion"] = par_jour["qh_congestion"] * MINUTES_PAR_CASE
    par_jour["part_congestion_%"] = 100 * par_jour["qh_congestion"] / par_jour["qh_observes"]
    return par_jour


def classement_troncons(fiables, min_jours=2):
    """Classement des tronçons par minutes de congestion moyennes par jour,
    sur les jours de semaine hors confinement."""
    normal = fiables[(fiables.day_type == "weekday") & (fiables.period != "mar_lockdown")]
    tab = normal.groupby("link_id").agg(
        rue=("rue", "first"),
        nb_jours=("date", "nunique"),
        min_congestion_par_jour=("min_congestion", "mean"),
        min_observees_par_jour=("min_observees", "mean"),
        part_congestion_pct=("part_congestion_%", "mean"),
    )
    tab = tab[tab.nb_jours >= min_jours]           # au moins 2 jours pour parler de "moyenne par jour"
    tab = tab.sort_values("min_congestion_par_jour", ascending=False)
    tab["rang"] = range(1, len(tab) + 1)
    return tab.round(1)


def classement_rues(classement_t, reseau, min_troncons=2):
    """Classement des rues : moyenne des tronçons pondérée par leur longueur.
    `classement_t` doit contenir la colonne vmax_autorisee (jointe depuis la partie A)."""
    t = classement_t.join(reseau.set_index("link_id")["longueur_m"])
    t["poids_x_min"] = t["min_congestion_par_jour"] * t["longueur_m"]
    t["poids_x_part"] = t["part_congestion_pct"] * t["longueur_m"]
    rues = t.groupby("rue").agg(
        nb_troncons=("rue", "size"),
        km_classes=("longueur_m", lambda x: x.sum() / 1000),
        somme_poids_min=("poids_x_min", "sum"),
        somme_poids_part=("poids_x_part", "sum"),
        somme_longueur=("longueur_m", "sum"),
        vmax_autorisee=("vmax_autorisee", lambda x: x.mode().iloc[0]),
    )
    rues["min_congestion_par_jour"] = rues["somme_poids_min"] / rues["somme_longueur"]
    rues["part_congestion_pct"] = rues["somme_poids_part"] / rues["somme_longueur"]
    rues = rues[rues.nb_troncons >= min_troncons]
    rues = rues.drop(columns=["somme_poids_min", "somme_poids_part", "somme_longueur"])
    rues = rues.sort_values("min_congestion_par_jour", ascending=False)
    rues["rang"] = range(1, len(rues) + 1)
    return rues.round(1)


def tableau_jour_par_jour(fiables, reseau, rues_a_garder):
    """Une ligne par rue, une colonne par jour : minutes de congestion (moyenne pondérée par la longueur)."""
    t = fiables[fiables.rue.isin(rues_a_garder)].merge(reseau[["link_id", "longueur_m"]], on="link_id")
    t["poids_x_min"] = t["min_congestion"] * t["longueur_m"]
    g = t.groupby(["rue", "date"])[["poids_x_min", "longueur_m"]].sum()
    g["min_congestion"] = g["poids_x_min"] / g["longueur_m"]
    return g["min_congestion"].unstack("date").reindex(rues_a_garder).round(0)
