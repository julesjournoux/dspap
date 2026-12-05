"""Chargement et nettoyage des données FCD (points GPS), et lecture du réseau routier (SIG)."""

from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd

from src import config


def haversine(lat1, lon1, lat2, lon2):
    """
    slightly modified version of http://stackoverflow.com/a/29546836/2901002
    Calculate the great circle distance between two points on the earth in km.
    All (lat, lon) coordinates must have numeric dtypes and be of equal length.
    """
    earth_radius = 6371
    lat1, lon1, lat2, lon2 = np.radians([lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2.0) ** 2 + \
        np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2.0) ** 2
    return earth_radius * 2 * np.arcsin(np.sqrt(a))


def charger_jour(date, basepath=config.BASEPATH,
                 lat=(config.LAT_MIN, config.LAT_MAX), lon=(config.LON_MIN, config.LON_MAX),
                 v_max=config.V_MAX, dt_min=config.DT_MIN, dt_max=config.DT_MAX):
    """Charge un jour et recalcule la vitesse à partir des positions successives de chaque véhicule.

    - points hors de la zone (lat, lon) supprimés (positions GPS invalides) ;
    - doublons (même véhicule, même instant) supprimés ;
    - la colonne brute `speed` est renommée `speed_orig`, la nouvelle `speed` = distance / temps ;
    - vitesse mise à NaN si le pas de temps est < dt_min ou > dt_max (s), ou si elle dépasse v_max (km/h).
      Mettre l'un de ces seuils à None pour le désactiver.
    """
    df = pd.read_csv(Path(basepath) / f"{date}.csv", names=config.COLONNES_FCD)
    df["datetime"] = pd.to_datetime(df["datetime"])

    dans_zone = df["lat"].between(*lat) & df["lon"].between(*lon)
    df = df[dans_zone]
    df = df.drop_duplicates(subset=["deviceID", "datetime"])
    df = df.sort_values(["deviceID", "datetime"]).reset_index(drop=True)
    df["hour"] = df["datetime"].dt.hour
    df["weekday"] = df["datetime"].dt.weekday
    df = df.rename(columns={"speed": "speed_orig"})

    g = df.groupby("deviceID")
    lat_next, lon_next, time_next = g["lat"].shift(-1), g["lon"].shift(-1), g["datetime"].shift(-1)
    df["diff_time"] = (time_next - df["datetime"]).dt.total_seconds()
    df["diff_dist"] = 1000 * haversine(lat_next, lon_next, df["lat"], df["lon"])
    df["speed"] = 3.6 * df["diff_dist"] / df["diff_time"]

    mask = df["diff_time"] <= 0
    if dt_min is not None:
        mask |= df["diff_time"] < dt_min
    if dt_max is not None:
        mask |= df["diff_time"] > dt_max
    if v_max is not None:
        mask |= df["speed"] > v_max
    df.loc[mask, ["diff_time", "diff_dist", "speed"]] = np.nan
    return df


def charger_jours(dates, basepath=config.BASEPATH):
    """Charge plusieurs jours. Renvoie un dictionnaire {date: DataFrame}."""
    jours = {}
    for d in dates:
        if (Path(basepath) / f"{d}.csv").exists():
            jours[d] = charger_jour(d, basepath)
        else:
            print("Fichier manquant :", d)
    return jours


def charger_reseau(sig_dir=config.SIG_DIR):
    """Réseau routier (shapefile Lyon SIG) avec des noms de colonnes clairs.

    Colonnes : link_id, rue, func_class (1 = autoroute ... 5 = rue locale), speed_cat (NAVTEQ),
    nominal_kmh (borne haute de la catégorie), dir_travel, geometry, longueur_m.
    Ce tableau peut aussi être passé à congestion.estimate_free_flow et congestion_anim.animate_ratio.
    """
    sig = gpd.read_file(sig_dir)
    reseau = gpd.GeoDataFrame({
        "link_id":     sig["LINK_ID"].astype("int64"),
        "rue":         sig["ST_NAME"].fillna("(sans nom)"),
        "func_class":  sig["FUNC_CLASS"].astype(int),
        "speed_cat":   sig["SPEED_CAT"].astype(int),
        "dir_travel":  sig["DIR_TRAVEL"],
        "geometry":    sig["geometry"],
    }, crs=sig.crs)
    reseau["nominal_kmh"] = reseau["speed_cat"].map(config.CAT_KMH)
    # longueur en mètres : on projette en Lambert-93 puis on mesure
    reseau["longueur_m"] = reseau.to_crs(epsg=config.CRS_METRIQUE).length
    return reseau


def periode_de(date):
    """Nom de la période de config.PERIODS qui contient la date, ou None."""
    d = pd.Timestamp(date)
    for nom, (debut, fin) in config.PERIODS.items():
        if pd.Timestamp(debut) <= d <= pd.Timestamp(fin):
            return nom
    return None
