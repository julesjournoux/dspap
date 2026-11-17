def plage_vitesse_autorisee(speed_cat):
    # Traduit la catégorie NAVTEQ en texte lisible. Le numéro devant sert juste à garder l'ordre dans les tableaux.
    if speed_cat == 1:
        return "1) > 130 km/h"
    elif speed_cat == 2:
        return "2) 101-130 km/h"
    elif speed_cat == 3:
        return "3) 91-100 km/h"
    elif speed_cat == 4:
        return "4) 71-90 km/h"
    elif speed_cat == 5:
        return "5) 51-70 km/h"
    elif speed_cat == 6:
        return "6) 31-50 km/h"
    elif speed_cat == 7:
        return "7) 11-30 km/h"
    else:
        return "8) < 11 km/h"


def classe_de_vitesse(v):
    # Range une vitesse (km/h) dans une classe. Mêmes bornes que les limitations françaises.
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
    
def tableau_par_classe(routes, colonne_classe):
    tab = routes.groupby(colonne_classe).agg(
        nb_troncons=("link_id", "size"),
        km=("longueur_m", lambda x: x.sum() / 1000),
        nb_rues=("rue", "nunique"),
    )
    tab["part_km_%"] = 100 * tab["km"] / tab["km"].sum()
    return tab.round(1)
y

def vitesse_max_pratiquee(donnees, percentile, min_qh):
    resultats = []
    for link_id, cases in donnees.groupby("link_id"):
        nb = len(cases)
        if nb >= min_qh:
            vmax = np.percentile(cases["vitesse_moy"], percentile)
            resultats.append({"link_id": link_id, "vmax_pratiquee": vmax, "nb_qh_observes": nb})
    return pd.DataFrame(resultats)

def classement_rues_vmax(routes):
    rues = routes[routes.vmax_pratiquee.notna()].groupby("rue").agg(
        vmax_pratiquee=("vmax_pratiquee", "median"),
        nb_troncons=("link_id", "size"),
        km=("longueur_m", lambda x: x.sum() / 1000),
        vmax_autorisee=("vmax_autorisee", lambda x: x.mode().iloc[0]),   # catégorie la plus fréquente
    )
    rues["classe_vmax"] = rues["vmax_pratiquee"].apply(classe_de_vitesse)
    rues = rues.sort_values("vmax_pratiquee", ascending=False)
    return rues.round(1)

def temps_congestion_par_jour(cases, theta, duree_min_qh):
    cases = cases.copy()
    cases["congestion"] = garder_episodes_longs(cases.assign(c=marquer_congestion(cases, theta)), "c", duree_min_qh)
    par_jour = cases.groupby(["link_id", "date"]).agg(
        rue=("rue", "first"),
        periode=("periode", "first"),
        type_jour=("type_jour", "first"),
        qh_observes=("congestion", "size"),
        qh_congestion=("congestion", "sum"),
        indice_temps_moyen=("indice_temps", "mean"),
    ).reset_index()
    par_jour["min_observees"]  = par_jour["qh_observes"] * 15
    par_jour["min_congestion"] = par_jour["qh_congestion"] * 15
    par_jour["part_congestion_%"] = 100 * par_jour["qh_congestion"] / par_jour["qh_observes"]
    return par_jour, cases


def classement_troncons(fiables, min_jours=2):
    normal = fiables[(fiables.type_jour == "weekday") & (fiables.periode != "mar_lockdown")]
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
    t = classement_t.join(reseau.set_index("link_id")["longueur_m"])
    t["poids_x_min"]  = t["min_congestion_par_jour"] * t["longueur_m"]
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
    rues["part_congestion_pct"]     = rues["somme_poids_part"] / rues["somme_longueur"]
    rues = rues[rues.nb_troncons >= min_troncons]
    rues = rues.drop(columns=["somme_poids_min", "somme_poids_part", "somme_longueur"])
    rues = rues.sort_values("min_congestion_par_jour", ascending=False)
    rues["rang"] = range(1, len(rues) + 1)
    return rues.round(1)

def tableau_jour_par_jour(fiables, reseau, rues_a_garder):
    t = fiables[fiables.rue.isin(rues_a_garder)].merge(reseau[["link_id", "longueur_m"]], on="link_id")
    t["poids_x_min"] = t["min_congestion"] * t["longueur_m"]
    g = t.groupby(["rue", "date"])[["poids_x_min", "longueur_m"]].sum()
    g["min_congestion"] = g["poids_x_min"] / g["longueur_m"]
    tableau = g["min_congestion"].unstack("date").reindex(rues_a_garder)
    return tableau.round(0)