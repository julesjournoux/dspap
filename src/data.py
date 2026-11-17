def haversine(lat1, lon1, lat2, lon2):
    """
    slightly modified version: of http://stackoverflow.com/a/29546836/2901002
    Calculate the great circle distance between two points
    on the earth in km.
    All (lat, lon) coordinates must have numeric dtypes and be of equal length.
    """
    earth_radius=6371
    lat1, lon1, lat2, lon2 = np.radians([lat1, lon1, lat2, lon2])

    a = np.sin((lat2-lat1)/2.0)**2 + \
        np.cos(lat1) * np.cos(lat2) * np.sin((lon2-lon1)/2.0)**2
    return earth_radius * 2 * np.arcsin(np.sqrt(a))

def charger_jour(date):
    """Même traitement que le notebook d'origine, pour un seul jour."""
    df = pd.read_csv(f"{BASEPATH}\\{date}.csv", names=COLONNES_FCD)

    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.drop_duplicates(subset=["deviceID", "datetime"])        # réassigné cette fois
    df["hour"] = df["datetime"].dt.hour
    df["weekday"] = df["datetime"].dt.weekday
    df = df.sort_values(["deviceID", "datetime"]).reset_index(drop=True)

    df = df.rename(columns={"speed": "speed_orig"})

    g = df.groupby("deviceID")
    lat_next, lon_next, time_next = g["lat"].shift(-1), g["lon"].shift(-1), g["datetime"].shift(-1)

    df["diff_time"] = (time_next - df["datetime"]).dt.total_seconds()
    df["diff_dist"] = 1000 * haversine(lat_next, lon_next, df["lat"], df["lon"])
    df["speed"] = 3.6 * df["diff_dist"] / df["diff_time"]

    mask = df["diff_time"] <= 0
    if DT_MIN is not None: mask |= df["diff_time"] < DT_MIN
    if DT_MAX is not None: mask |= df["diff_time"] > DT_MAX
    if V_MAX is not None:  mask |= df["speed"] > V_MAX
    df.loc[mask, ["diff_time", "diff_dist", "speed"]] = np.nan
    return df


def charger_jours(dates):
    jours = {}
    for d in dates:
        if os.path.exists(f"{BASEPATH}\\{d}.csv"):
            jours[d] = charger_jour(d)
        else:
            print("Fichier manquant :", d)
    return jours

def chemin_jour(date):
    return os.path.join(BASEPATH, f"{date}.csv")


def charger_brut(date):
    """Chargement + préprocessing du notebook de base, pour un jour."""
    fcd = pd.read_csv(chemin_jour(date), names=COLONNES_FCD)
    fcd['datetime'] = pd.to_datetime(fcd['datetime'])
    fcd = fcd.drop_duplicates(subset=['deviceID', 'datetime'])
    fcd['hour'] = fcd['datetime'].dt.hour
    fcd['weekday'] = fcd['datetime'].dt.weekday
    fcd = fcd.sort_values(by=["deviceID", "datetime"]).reset_index(drop=True)
    return fcd


def charger_reseau(fcd_dir):
    # Lit le shapefile et garde les colonnes utiles, avec des noms clairs.
    sig = gpd.read_file(os.path.join(fcd_dir, "Lyon SIG"))
    reseau = gpd.GeoDataFrame({
        "link_id":    sig["LINK_ID"].astype("int64"),
        "rue":        sig["ST_NAME"].fillna("(sans nom)"),
        "func_class": sig["FUNC_CLASS"].astype(int),   # 1 = autoroute ... 5 = rue locale
        "speed_cat":  sig["SPEED_CAT"].astype(int),
        "geometry":   sig["geometry"],
    }, crs=sig.crs)
    # longueur en mètres : on projette en Lambert-93 (EPSG:2154) puis on mesure
    reseau["longueur_m"] = reseau.to_crs(epsg=2154).length
    return reseau


def moyenne_par_quart_heure(points):
    # points : un tableau avec une ligne par point GPS (colonnes link_id, datetime, speed, deviceID)
    points = points.copy()
    # on arrondit l'heure au quart d'heure inférieur : 08:07 -> 08:00, 08:22 -> 08:15
    points["quart_heure"] = points["datetime"].dt.floor("15min")
    table = points.groupby(["link_id", "quart_heure"]).agg(
        vitesse_moy=("speed", "mean"),
        vitesse_med=("speed", "median"),
        nb_points=("speed", "size"),
        nb_vehicules=("deviceID", "nunique"),
    ).reset_index()
    return table

def charger_un_jour(jour, fcd_dir, cache_dir):
    # Renvoie la table (tronçon x quart d'heure) d'un jour, depuis le cache si elle existe déjà.
    dossier = os.path.join(cache_dir, f"agg_moyenne_15min_stop{ARRET_MAX_S}")
    os.makedirs(dossier, exist_ok=True)
    fichier_cache = os.path.join(dossier, f"{jour}.parquet")

    if os.path.exists(fichier_cache):
        return pd.read_parquet(fichier_cache)

    points, _ = cg.load_day(os.path.join(fcd_dir, f"{jour}.csv"), stop_max_s=ARRET_MAX_S)
    table = moyenne_par_quart_heure(points)
    table.to_parquet(fichier_cache, index=False)
    return table


def charger_tous_les_jours(liste_jours, fcd_dir, cache_dir, min_points):
    morceaux = []
    for i, jour in enumerate(liste_jours):
        print(f"  {i + 1}/{len(liste_jours)}  {jour}", end="\r")
        table = charger_un_jour(jour, fcd_dir, cache_dir)
        table = table[table["nb_points"] >= min_points].copy()   # on enlève les quarts d'heure trop pauvres
        table["date"] = jour
        morceaux.append(table)
    donnees = pd.concat(morceaux, ignore_index=True)
    # informations de calendrier (fonctions du module du groupe)
    donnees["periode"]   = donnees["date"].map(cg.period_of)      # train, nov_test, feb, mar_early, mar_lockdown
    donnees["type_jour"] = donnees["date"].map(cg.day_type)       # weekday, weekend, holiday
    donnees["heure"]     = donnees["quart_heure"].dt.hour + donnees["quart_heure"].dt.minute / 60
    return donnees