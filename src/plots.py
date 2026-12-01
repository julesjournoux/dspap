"""Graphiques réutilisés dans le main. Les données arrivent en paramètre (dictionnaires {date: DataFrame})."""

import matplotlib.pyplot as plt
import pandas as pd


def plot_top_edges(fcd, speed_profile, n=5, ax=None, titre=None):
    """Profil de vitesse des n tronçons les plus représentés dans le fcd d'un jour."""
    top = fcd["link_id"].value_counts().index[:n]
    speed_profile[speed_profile.index.isin(top)].T.plot(legend=True, ax=ax, title=titre)


def plot_edge_tous_jours(edge, sp, jours_semaine, jours_weekend):
    """Profils de vitesse d'un tronçon pour chaque jour, semaine à gauche, week-end à droite.
    `sp` = {date: profil (tronçons x heures)}."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4), sharey=True)
    for ax, jours, titre in [(axes[0], jours_semaine, "Weekdays"), (axes[1], jours_weekend, "Weekends")]:
        for d in jours:
            if edge in sp[d].index:                       # le tronçon peut être absent certains jours
                ax.plot(sp[d].columns, sp[d].loc[edge], marker="o", ms=3, alpha=.8, label=d)
        ax.set_title(f"Link {edge} - {titre}")
        ax.set_xlim(0, 23)
        ax.set_xlabel("Hour")
        ax.grid(alpha=.3)
        ax.legend(fontsize=7, ncol=2)
    axes[0].set_ylabel("Speed (km/h)")
    plt.tight_layout()
    plt.show()


def plot_speed_profile(sp_semaine, sp_weekend):
    """Vitesse médiane du réseau par heure, semaine vs week-end."""
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(sp_semaine.columns, sp_semaine.median(), lw=2.5, label="Weekdays")
    ax.plot(sp_weekend.columns, sp_weekend.median(), lw=2.5, label="Weekends")
    ax.set_xlim(0, 23)
    ax.set_xlabel("Hour")
    ax.set_ylabel("Median network speed (km/h)")
    ax.grid(alpha=.3)
    ax.legend()
    plt.tight_layout()
    plt.show()


def plot_edge_avant_apres(edge, sub, imp, jours_semaine, jours_weekend):
    """Un tronçon : profils journaliers avant imputation (gris) et moyenne après imputation (rouge).
    La taille des ronds bleus = part des jours où l'heure a été imputée."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), sharey=True)
    for ax, jours, titre in [(axes[0], jours_semaine, "Weekdays"), (axes[1], jours_weekend, "Weekends")]:
        jours = [d for d in jours if edge in sub[d].index]
        if not jours:
            ax.set_title(f"Link {edge} - {titre} (not kept on any day)")
            continue
        avant = [sub[d].loc[edge].rename(d) for d in jours]
        for k, s in enumerate(avant):
            ax.plot(s.index, s.values, color="gray", alpha=.5, lw=1, marker="o", ms=3,
                    label="Days before imputation (gaps = NaN)" if k == 0 else None)
        apres = pd.concat([imp[d].loc[edge] for d in jours], axis=1).mean(axis=1)
        ax.plot(apres.index, apres.values, color="crimson", lw=2.5, marker="o", ms=4,
                label="Mean after imputation")
        part_imputee = pd.concat(avant, axis=1).isna().mean(axis=1)
        h = part_imputee[part_imputee > 0]
        ax.scatter(h.index, apres.loc[h.index], s=40 + 160 * h.values, facecolors="none",
                   edgecolors="royalblue", lw=1.5, zorder=5, label="Imputed hour (size = % of days)")
        ax.set_title(f"Link {edge} - {titre} ({len(jours)} days)")
        ax.set_xlim(0, 23); ax.set_xlabel("Hour"); ax.grid(alpha=.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Speed (km/h)")
    plt.tight_layout()
    plt.show()


def plot_avant_apres(edge, sub, imp, jours_semaine, jours_weekend):
    """Un tronçon, grille 2 x 2 : avant imputation en haut (trous visibles), après en bas
    (ronds = observé, croix = imputé). Semaine à gauche, week-end à droite."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 8), sharex=True, sharey=True)
    cmap = plt.cm.tab20
    for col, (jours, titre) in enumerate([(jours_semaine, "Weekdays"), (jours_weekend, "Weekends")]):
        ax_av, ax_ap = axes[0, col], axes[1, col]
        n_manquants = 0
        for k, d in enumerate(jours):
            if edge not in sub[d].index:                  # tronçon non gardé ce jour-là
                continue
            avant, apres = sub[d].loc[edge], imp[d].loc[edge]
            manquant = avant.isna()
            n_manquants += int(manquant.sum())
            c = cmap(k % 20)
            ax_av.plot(avant.index, avant.values, marker="o", ms=3, color=c, alpha=.85, label=d)
            ax_ap.plot(apres.index, apres.values, color=c, alpha=.5, lw=1)
            ax_ap.plot(apres.index[~manquant], apres[~manquant], "o", ms=3, color=c)
            ax_ap.plot(apres.index[manquant], apres[manquant], "x", ms=8, mew=1.8, color=c)
        ax_av.set_title(f"Link {edge} - {titre} - BEFORE imputation (gaps = missing data)")
        ax_ap.set_title(f"Link {edge} - {titre} - AFTER imputation (x = imputed, {n_manquants} in total)")
        if ax_av.lines:
            ax_av.legend(fontsize=7, ncol=3)
        for ax in (ax_av, ax_ap):
            ax.set_xlim(0, 23); ax.grid(alpha=.3)
        ax_ap.set_xlabel("Hour")
    axes[0, 0].set_ylabel("Speed (km/h)")
    axes[1, 0].set_ylabel("Speed (km/h)")
    plt.tight_layout()
    plt.show()


def plot_carte(reseau, valeurs, ax, titre="", cmap="RdYlGn_r", vmin=None, vmax=None, label=""):
    """Carte du réseau : tous les tronçons en gris, ceux présents dans `valeurs` colorés.
    `valeurs` = Series indexée par link_id (numérique ou catégorielle)."""
    geo = reseau[["link_id", "geometry"]].set_index("link_id")
    geo.plot(ax=ax, color="#dddddd", linewidth=0.3)
    g = geo.join(valeurs.rename("valeur"), how="inner")
    if len(g):
        numerique = pd.api.types.is_numeric_dtype(g["valeur"])
        kwds = {"label": label, "shrink": 0.6} if numerique else {"fontsize": 8, "loc": "lower right"}
        g.plot(ax=ax, column="valeur", cmap=cmap, vmin=vmin, vmax=vmax, linewidth=1.0,
               legend=True, legend_kwds=kwds)
    ax.set_title(titre)
    ax.set_axis_off()
