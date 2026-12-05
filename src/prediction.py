"""Prévision de la congestion à court terme : « ce tronçon sera-t-il congestionné dans 30 minutes ? »

Reproduit les sections 4-5 du rapport final (baselines, graphe des tronçons, arbres de décision) à partir du
`panel` de congestion.py : vitesse GPS brute, médiane par quart d'heure, vitesse à vide apprise sur les jours
d'entraînement, congestion = ratio < theta sans règle de durée minimale.
"""

import gc
import os
from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score)

from src import config
from src import congestion as cg

STEP = pd.Timedelta(config.BIN)


# ----------------------------------------------------------------------------------------------
# 1. Cellules et découpage train / test
# ----------------------------------------------------------------------------------------------
def preparer_cellules(panel, jours, theta=config.THETA, train_share=config.TRAIN_SHARE):
    """Cellules (tronçon x quart d'heure) pour les jours donnés, avec la définition du rapport (sections 4-5).

    - tronçons gardés : au moins `config.MIN_BINS` cellules sur l'ensemble des jours ;
    - découpage chronologique par jour entier : les premiers `train_share` des jours en train, le reste en test ;
    - vitesse à vide : percentile `config.FF_PCTL` des vitesses médianes des jours de TRAIN uniquement
      (pas de fuite vers le test), pour les tronçons ayant au moins `config.MIN_BINS_FF` cellules de train ;
    - `congested` : ratio < theta, sans règle de durée minimale -> sert de CIBLE et d'état actuel.
    `panel` doit contenir link_id, bin, date et med_speed (le ratio du panel n'est pas utilisé).
    """
    c = panel[panel.date.isin(jours)][["link_id", "bin", "date", "med_speed"]].copy()
    n_cells = c.groupby("link_id").bin.transform("size")
    c = c[n_cells >= config.MIN_BINS].copy()

    jours_c = sorted(c.date.unique())
    coupure = jours_c[int(len(jours_c) * train_share) - 1]
    c["split"] = np.where(c.date <= coupure, "train", "test")

    vitesses_train = c[c.split == "train"].groupby("link_id").med_speed
    vitesse_libre = vitesses_train.quantile(config.FF_PCTL / 100)[vitesses_train.size() >= config.MIN_BINS_FF]
    vitesse_libre = vitesse_libre[vitesse_libre > 0]          # vitesse nulle : ratio non défini
    c["ratio"] = c.med_speed / c.link_id.map(vitesse_libre)
    c = c.dropna(subset=["ratio"]).drop(columns="med_speed")
    c["congested"] = (c.ratio < theta).astype(int)
    c["slow"] = c["congested"]       # sans règle de durée, l'état à t et la cible à t coïncident
    return c.reset_index(drop=True), coupure


def reetiqueter(c, theta):
    """Recalcule la cible et l'état actuel pour un autre seuil theta (test de robustesse)."""
    c["congested"] = (c["ratio"] < theta).astype(int)
    c["slow"] = c["congested"]
    return c


# ----------------------------------------------------------------------------------------------
# 2. Graphe des tronçons et variables de voisinage
# ----------------------------------------------------------------------------------------------
def transitions_jour(chemin, max_gap_s=config.MAX_GAP_S):
    """Nombre de passages d'un tronçon A à un tronçon B (en moins de max_gap_s) pour un jour.
    Lecture légère : seulement les 3 colonnes utiles, identifiant du véhicule en catégorie."""
    pts = pd.read_csv(chemin, names=config.COLONNES_FCD, usecols=["deviceID", "datetime", "link_id"],
                      dtype={"deviceID": "category", "link_id": "int64"}, parse_dates=["datetime"])
    pts = pts.drop_duplicates(subset=["deviceID", "datetime"]).sort_values(["deviceID", "datetime"])
    par_vehicule = pts.groupby("deviceID", observed=True)
    suivant = par_vehicule.link_id.shift(-1)
    ecart_s = (par_vehicule.datetime.shift(-1) - pts.datetime).dt.total_seconds()
    passage = (pts.link_id != suivant) & (ecart_s <= max_gap_s)
    return (pd.DataFrame({"from_link": pts.link_id[passage].to_numpy(),
                          "to_link": suivant[passage].astype("int64").to_numpy()})
              .value_counts().rename("n_passages"))


def construire_graphe(jours, reseau, max_gap_s=config.MAX_GAP_S, dist_max=config.DIST_TO_LINK,
                      min_passages=config.MIN_PASSAGES, basepath=config.BASEPATH, cache_dir=config.CACHE_DIR):
    """Graphe orienté des tronçons : une flèche A -> B quand un véhicule passe de A à B en moins de max_gap_s.

    Construit à partir des points GPS des jours donnés (les jours d'entraînement seulement), lus un jour
    à la fois. Les passages comptés sont mis en cache dans cache_dir : seul le premier calcul est long.
    On garde les connexions courtes (centres des tronçons à moins de dist_max mètres, distance mesurée
    en Lambert-93) et assez fréquentes (au moins min_passages passages).
    Renvoie (graphe, tableau de toutes les connexions avant filtre).
    """
    fichier = Path(cache_dir) / f"connexions_{jours[0]}_{jours[-1]}_{len(jours)}j_gap{max_gap_s}.parquet"
    if fichier.exists():
        aretes = pd.read_parquet(fichier)
    else:
        comptes = None
        for d in jours:
            t = transitions_jour(os.path.join(basepath, f"{d}.csv"), max_gap_s)
            comptes = t if comptes is None else comptes.add(t, fill_value=0)
            gc.collect()                                   # libère la mémoire du jour avant le suivant
        aretes = comptes.astype("int64").reset_index()
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        aretes.to_parquet(fichier, index=False)

    centres = reseau.set_index("link_id").geometry.to_crs(epsg=config.CRS_METRIQUE).centroid
    centres = centres[~centres.index.duplicated()]                         # un centre par tronçon
    x, y = centres.x, centres.y
    aretes["dist_m"] = np.hypot(x.reindex(aretes.from_link).to_numpy() - x.reindex(aretes.to_link).to_numpy(),
                                y.reindex(aretes.from_link).to_numpy() - y.reindex(aretes.to_link).to_numpy())

    gardees = aretes[(aretes.dist_m <= dist_max) & (aretes.n_passages >= min_passages)]
    graphe = nx.from_pandas_edgelist(gardees, "from_link", "to_link",
                                     edge_attr="n_passages", create_using=nx.DiGraph)
    return graphe, aretes


def k_nearest_links(link_id, graph, k):
    """Les k voisins (amont et aval confondus) avec le plus de passages."""
    passages = {}
    for _, next_link, n in graph.out_edges(link_id, data="n_passages"):      # voisins aval
        passages[next_link] = passages.get(next_link, 0) + n
    for previous_link, _, n in graph.in_edges(link_id, data="n_passages"):   # voisins amont
        passages[previous_link] = passages.get(previous_link, 0) + n
    return sorted(passages, key=passages.get, reverse=True)[:k]


def ajouter_voisins(c, voisins, k, prefix="neighbor"):
    """Ajoute à `c` le ratio des k voisins au MÊME instant t (connu au moment de la prévision).
    NaN si le voisin n'est pas observé à cet instant. Renvoie la liste des colonnes créées."""
    cols = [f"{prefix}{r + 1}_ratio" for r in range(k)]
    ratio_lookup = c[["link_id", "bin", "ratio"]]
    for r, col in enumerate(cols):
        voisin_de = pd.Series({link: nb[r] for link, nb in voisins.items() if len(nb) > r},
                              name="neighbor", dtype="int64")
        tmp = c[["link_id", "bin"]].join(voisin_de, on="link_id")
        tmp = tmp.merge(ratio_lookup.rename(columns={"link_id": "neighbor", "ratio": col}),
                        on=["neighbor", "bin"], how="left")
        c[col] = tmp[col].to_numpy()
    return cols


# ----------------------------------------------------------------------------------------------
# 3. Jeu de données pour un horizon H
# ----------------------------------------------------------------------------------------------
def decaler(c, col, k, name):
    """Valeur de `col` k pas plus tard (k > 0) ou plus tôt (k < 0), alignée sur la ligne courante."""
    s = c[["link_id", "bin", col]].copy()
    s["bin"] = s["bin"] - k * STEP
    return s.rename(columns={col: name})


def ajouter_profil(train, test, m=5):
    """p_hist : taux de congestion habituel du tronçon à l'heure prédite, appris sur le train.
    Lissé vers la moyenne de la ville à cette heure (m pseudo-observations). Pour une ligne du train,
    calculé SANS le jour de la ligne (sinon il contiendrait sa propre cible)."""
    keys = ["link_id", "tgt_tod"]
    city = train.groupby("tgt_tod").y.mean().rename("p_city")
    total = train.groupby(keys).y.agg(s_all="sum", n_all="size")
    same_day = train.groupby(keys + ["date"]).y.agg(s_day="sum", n_day="size")

    tr = train.join(total, on=keys).join(same_day, on=keys + ["date"]).join(city, on="tgt_tod")
    s, n = tr.s_all - tr.s_day, tr.n_all - tr.n_day
    train["p_hist"] = ((s + m * tr.p_city) / (n + m)).to_numpy()

    te = test.join(total, on=keys).join(city, on="tgt_tod")
    prior = te.p_city.fillna(train.y.mean())
    test["p_hist"] = ((te.s_all.fillna(0) + m * prior) / (te.n_all.fillna(0) + m)).to_numpy()
    return train, test


def construire_dataset(c, H, n_lags=2):
    """Une ligne = un tronçon à l'instant t. Cible y = étiquette `congested` à t + H.
    Variables : ratio à t, t-15, t-30 min ; heure prédite et jour de semaine ; ratio des voisins à t
    (déjà dans c) ; profil historique p_hist. Une ligne n'est gardée que si sa cible existe."""
    d = c.merge(decaler(c, "congested", H, "y"), on=["link_id", "bin"])
    for k in range(1, n_lags + 1):
        d = d.merge(decaler(c, "ratio", -k, f"ratio_lag{k}"), on=["link_id", "bin"], how="left")
    target_time = d.bin + H * STEP
    d["tgt_tod"] = target_time.dt.hour + target_time.dt.minute / 60
    d["dow"] = d.bin.dt.dayofweek
    train, test = d[d.split == "train"].copy(), d[d.split == "test"].copy()
    return ajouter_profil(train, test)


# ----------------------------------------------------------------------------------------------
# 4. Modèle et évaluation
# ----------------------------------------------------------------------------------------------
def ajuster_arbre(df, feats, params, y=None, random_state=config.RANDOM_STATE):
    """Arbre de décision entraîné sur les colonnes `feats` (cible df.y, ou `y` si donné)."""
    model = DecisionTreeClassifier(random_state=random_state, **params)
    return model.fit(df[feats], df.y if y is None else y)


def evaluer(y_true, scores, threshold=0.5):
    """ROC-AUC sur les scores ; F1, précision, rappel et exactitude avec une alerte si score >= threshold."""
    rows = []
    for name, s in scores.items():
        s = np.asarray(s, dtype=float)
        y_pred = (s >= threshold).astype(int)
        rows.append({"model": name,
                     "ROC-AUC": roc_auc_score(y_true, s),
                     "F1": f1_score(y_true, y_pred, zero_division=0),
                     "precision": precision_score(y_true, y_pred, zero_division=0),
                     "recall": recall_score(y_true, y_pred, zero_division=0),
                     "accuracy": accuracy_score(y_true, y_pred)})
    return pd.DataFrame(rows).set_index("model").round(3)


def plot_confusion(y_true, scores, title, threshold=0.5):
    """Matrice de confusion en effectifs et en proportions par classe réelle."""
    y_pred = (np.asarray(scores, dtype=float) >= threshold).astype(int)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, display_labels=["free-flow", "congestion"],
                                            values_format=",", cmap="Blues", colorbar=False, ax=axes[0])
    axes[0].set_title("Counts")
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, display_labels=["free-flow", "congestion"],
                                            normalize="true", values_format=".2f", cmap="Blues",
                                            colorbar=False, ax=axes[1])
    axes[1].set_title("Proportions per true class")
    for ax in axes:
        ax.grid(False)
    fig.suptitle(f"{title} - threshold {threshold}")
    plt.tight_layout()
    plt.show()
