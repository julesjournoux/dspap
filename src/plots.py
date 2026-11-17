import matplotlib.pyplot as plt
import pandas as pd

def plot_top_edges(fcd, speed_profile, n=5, ax=None, titre=None):
    #plot les 5 edges les plus représentés dans le fcd donné, avec leur profil de vitesse
    
    all_edges = list(fcd["edge_id"].value_counts().index)
    top = all_edges[:n]
    speed_profile[speed_profile.index.isin(top)].T.plot(legend=True, ax=ax, title=titre)

def plot_edge_tous_jours(edge, noms_sp_semaine, noms_sp_weekend):
    # plot les profils de vitesse pour un edge donné, pour tous les jours de semaine et de week-end
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 4), sharey=True)

    for ax, noms, titre in [(axes[0], noms_sp_semaine, "Semaine"),
                            (axes[1], noms_sp_weekend, "Week-end")]:
        for ns in noms:
            sp = globals()[ns]
            if edge in sp.index:                              # l'edge peut être absent certains jours
                ax.plot(sp.columns, sp.loc[edge], marker="o", ms=3, alpha=.8,
                        label=ns[3:].replace("_", "-"))       # sp_2019_11_04 -> 2019-11-04
        ax.set_title(f"Edge {edge} - {titre}")
        ax.set_xlim(0, 23)
        ax.set_xlabel("Heure")
        ax.grid(alpha=.3)
        ax.legend(fontsize=7, ncol=2)

    axes[0].set_ylabel("Vitesse (km/h)")
    plt.tight_layout()
    plt.show()


def courbe_reseau(nom_imp, stat="median"):
    imp = globals()[nom_imp]            # matrice imputée du jour (edges x heures)
    return imp.median() if stat == "median" else imp.mean()

def plot_speed_profile(sp_semaine, sp_weekend):

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(sp_semaine.columns, sp_semaine.median(), lw=2.5, label="Semaine")
    ax.plot(sp_weekend.columns, sp_weekend.median(), lw=2.5, label="Week-end")
    ax.set_xlim(0, 23)
    ax.set_xlabel("Heure")
    ax.set_ylabel("Vitesse médiane du réseau (km/h)")
    ax.grid(alpha=.3)
    ax.legend()
    plt.tight_layout()
    plt.show()


def plot_edge_avant_apres(edge, noms_sub_semaine, noms_imp_semaine, noms_sub_weekend, noms_imp_weekend):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), sharey=True)

    for ax, noms_sub, noms_imp, titre in [(axes[0], noms_sub_semaine, noms_imp_semaine, "Semaine"),
                                          (axes[1], noms_sub_weekend, noms_imp_weekend, "Week-end")]:
        # 1) avant imputation : un profil par jour (les trous = heures sans donnée)
        avant = [globals()[n].loc[edge].rename(n) for n in noms_sub if edge in globals()[n].index]
        for k, s in enumerate(avant):
            ax.plot(s.index, s.values, color="gray", alpha=.5, lw=1, marker="o", ms=3,
                    label="Jours avant imputation (trous = NaN)" if k == 0 else None)

        # 2) après imputation : moyenne des jours (comme le plot_edge final)
        apres = pd.concat([globals()[n].loc[edge] for n in noms_imp if edge in globals()[n].index], axis=1).mean(axis=1)
        ax.plot(apres.index, apres.values, color="crimson", lw=2.5, marker="o", ms=4,
                label="Moyenne après imputation")

        # 3) heures imputées : taille du rond = part des jours où l'heure a été imputée
        part_imputee = pd.concat(avant, axis=1).isna().mean(axis=1)
        h = part_imputee[part_imputee > 0]
        ax.scatter(h.index, apres.loc[h.index], s=40 + 160 * h.values, facecolors="none",
                   edgecolors="royalblue", lw=1.5, zorder=5, label="Heure imputée (taille = % de jours)")

        ax.set_title(f"Edge {edge} - {titre} ({len(avant)} jours)")
        ax.set_xlim(0, 23); ax.set_xlabel("Heure"); ax.grid(alpha=.3)
        ax.legend(fontsize=8)