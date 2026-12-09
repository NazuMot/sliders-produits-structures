"""6 - Twin-Win."""

import math
import numpy as np
import streamlit as st

import moteur as M
import graphiques as G
from moteur import S0


def affiche(m):
    bandeau_modele, marge, nominal, r, trajectoires = m.bandeau_modele, m.marge, m.nominal, m.r, m.trajectoires
    defauts, recovery, spread = m.defauts, m.recovery, m.spread

    st.title("Twin-Win", help="**Ce que c'est.** Le client gagne à la hausse ET à la baisse modérée, tant que la barrière\ntient.\n\n**Comment c'est construit.** Tracker plus achat d'un put down-and-out. Le put transforme la\nbaisse en gain, et s'évapore si la barrière casse.\n\n**Pourquoi un client l'achète.** Il pense que le marché va bouger sans savoir dans quel sens,\nmais sans krach.\n\n**Le point dangereux.** Entre la barrière et le niveau initial, le client gagne. Sous la\nbarrière, il perd d'un coup toute cette zone de gain. La discontinuité est brutale : c'est\nle profil le plus difficile à bien expliquer à un client.")
    st.caption("Gagne à la hausse ET à la baisse modérée, tant que la barrière tient.")
    G.en_30_secondes(
        "La hausse du sous-jacent, et aussi un gain sur une baisse modérée, tant que la "
        "barrière n'est jamais touchée.",
        "Si la barrière casse, le gain sur la baisse disparaît d'un coup et le client perd "
        "comme le sous-jacent. C'est le profil le plus brutal à expliquer.",
        "Un client qui attend du mouvement sans savoir dans quel sens, mais pas de krach.")
    bandeau_modele()

    c1, c2 = st.columns(2)
    T = c1.slider("Maturité (années)", 0.5, 4.0, 2.0, 0.25, key="tw_maturite", bind="query-params")
    bar = c2.slider("Barrière (% du spot)", 50, 90, 65, 5, key="tw_barriere", bind="query-params")

    ch, sg = trajectoires(T, bar / 100)
    ST = ch[:, -1].astype(np.float64)
    p_no = M.proba_non_touche(ch, bar / 100 * S0, sg, T)
    perf_st = ST / S0 - 1

    # risque emetteur : en cas de defaut avant l'echeance, le client ne touche que
    # le recouvrement (meme regle que le BRC)
    tau = defauts(len(ch), T)

    def flux_twin(pb):
        haut = np.where(perf_st >= 0, nominal * (1 + perf_st),
                        nominal * (1 + pb * (-perf_st)))
        bas = nominal * ST / S0
        return M.avec_defaut(math.exp(-r * T) * (p_no * haut + (1 - p_no) * bas),
                             tau, T, r, nominal, recovery)

    def pv_twin(pb):
        if tau is None:
            haut = np.where(perf_st >= 0, nominal * (1 + perf_st),
                            nominal * (1 + pb * (-perf_st)))
            bas = nominal * ST / S0
            return math.exp(-r * T) * (p_no * haut + (1 - p_no) * bas).mean()
        return flux_twin(pb).mean()

    lo, hi, cible = 0.0, 3.0, nominal * (1.0 - marge * T)
    for _ in range(40):
        mid = (lo + hi) / 2
        hi, lo = (mid, lo) if pv_twin(mid) > cible else (hi, mid)
    part_bas = lo
    precision = M.precision_mc(flux_twin(part_bas),
                               (pv_twin(part_bas + 0.005) - pv_twin(part_bas - 0.005)) / 0.01)

    m = st.columns(3)
    m[0].metric("Participation à la baisse", f"{part_bas*100:,.0f}%")
    m[1].metric("Participation à la hausse", "100%")
    m[2].metric("Proba de toucher", f"{(1-p_no.mean())*100:,.1f}%")
    G.precision(precision * 100, "pt")
    if spread > 0:
        st.caption(f"Risque émetteur inclus : spread {spread} bp, recouvrement "
                   f"{recovery*100:,.0f} %. Si la banque fait défaut, le client ne récupère "
                   "que le recouvrement : la participation à la baisse monte pour le payer.")

    spots = np.linspace(30, 200, 500)
    perf = spots / S0 - 1
    intact = np.where(perf >= 0, nominal * (1 + perf),
                      nominal * (1 + part_bas * (-perf)))
    direct = nominal * spots / S0
    y_bar = np.interp(bar / 100 * S0, spots, intact)
    graphe = G.payoff(
        spots, intact, direct, nominal, "Si la barrière a tenu",
        titre="La baisse rapporte, jusqu'à la barrière",
        sous_titre=f"Entre {bar/100*S0:,.0f} et {S0:,.0f} le client gagne. Sous la "
                   "barrière il perd d'un coup toute cette zone.",
        niveaux=[(bar / 100 * S0, f"barrière  {bar/100*S0:,.0f}"),
                 (S0, f"départ  {S0:,.0f}")],
        label_direct="Si la barrière a cassé (ou détention directe)",
        echantillon=ST, seuil_densite=bar / 100 * S0,
        notes=[(bar / 100 * S0, y_bar, "chute brutale\nsi la barrière casse", G.PERTE, 10, -10)],
        legende_zones=True)
    G.affiche(graphe)
    d = round((100 - bar) / 2)
    G.en_clair(
        f"Pour {G.eur(nominal)} investis sur {G.duree(T)} : si le sous-jacent ne passe jamais "
        f"sous {bar/100*S0:,.0f}, une baisse de {d} % rapporte "
        f"{G.eur(nominal * (1 + part_bas * d / 100))} et une hausse de {d} % "
        f"{G.eur(nominal * (1 + d / 100))}. Si la barrière casse, la même baisse de {d} % fait "
        f"perdre : le client récupère {G.eur(nominal * (1 - d / 100))}.")

    st.info(
        "**Décomposition** : tracker plus achat d'un put down-and-out. Le put transforme "
        "la baisse en gain et s'évapore si la barrière casse.\n\n"
        "**Le point à ne jamais laisser passer** : entre la barrière et le niveau initial, "
        "le client gagne. Sous la barrière, il perd d'un coup toute cette zone de gain. "
        "La discontinuité est brutale : le profil le plus dangereux à mal expliquer.")
