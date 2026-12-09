"""2 - Capital Protection."""

import math
import numpy as np
import streamlit as st

import moteur as M
import graphiques as G
from moteur import S0


def affiche(m):
    bandeau_modele, marge, nominal, q = m.bandeau_modele, m.marge, m.nominal, m.q
    r, skew, spread, trajectoires, vol_atm = m.r, m.skew, m.spread, m.trajectoires, m.vol_atm

    st.title("Capital Protection Certificate", help="**Ce que c'est.** Le client récupère au minimum son capital à l'échéance, et participe à une\npartie de la hausse.\n\n**Comment c'est construit.** Une obligation zéro-coupon qui reconstitue le capital, plus un\ncall avec ce qui reste du budget.\n\n**Le mécanisme clé.** La participation n'est pas choisie, elle est calculée. La banque place\njuste ce qu'il faut pour rembourser le nominal ; ce qui reste achète des options. Plus les\ntaux sont hauts, plus ce reste est gros, plus la participation monte.\n\n**Pourquoi un client l'achète.** Vue haussière, mais refus de risquer le capital.\n\n**Ce qu'il faut tester.** Baisse les taux dans la barre latérale et regarde la participation\ns'effondrer. C'est exactement pourquoi ces produits ont quasiment disparu entre 2015 et\n2021, avant de revenir avec la remontée des taux.")
    st.caption("La participation n'est pas un choix commercial. C'est un reste de budget.")
    G.en_30_secondes(
        "Une part de la hausse du sous-jacent (la participation), sans risquer son capital "
        "à l'échéance.",
        "De ne toucher qu'une partie de la hausse, parfois plafonnée, et rien si le marché "
        "baisse. La garantie ne vaut qu'à l'échéance, et tant que la banque ne fait pas "
        "faillite.",
        "Un client qui croit à la hausse mais refuse de perdre son capital.")
    bandeau_modele()

    c1, c2, c3 = st.columns(3)
    T = c1.slider("Maturité (années)", 1.0, 10.0, 5.0, 0.5,
                  help="Paramètre clé : plus c'est long, moins la banque doit mettre de "
                       "côté, donc plus le budget option est gros.",
                       key="cp_maturite", bind="query-params")
    protection = c2.slider("Niveau de protection (%)", 80, 100, 100, 5,
                           help="90% = le client accepte de perdre 10% maximum. Chaque "
                                "point abandonne remonte la participation.",
                                key="cp_protection", bind="query-params")
    cap = c3.slider("Cap sur la hausse (%)", 110, 300, 300, 10,
                    help="Capper vend un call de strike haut, ce qui libère du budget.",
                    key="cp_cap", bind="query-params")

    # le spread emetteur reduit le cout de la garantie : la banque actualise
    # a son propre taux de financement
    r_fin = r + spread / 10000.0
    zc = protection / 100 * math.exp(-r_fin * T)
    budget = 1.0 - zc - marge * T
    # sous Bates : prix du modele en formule fermee (le smile compte) ;
    # sous Black-Scholes + skew : vol au strike de chaque call
    bates = m.params_bates

    def call_spread(t):
        return max((M.call_modele(S0, S0, T, t, q, vol_atm, skew, bates)
                    - M.call_modele(S0, cap / 100 * S0, T, t, q, vol_atm, skew, bates)) / S0,
                   1e-9)

    cout = call_spread(r)
    part = max(budget / cout, 0.0)

    m = st.columns(4)
    m[0].metric("Coût de la garantie", f"{zc*nominal:,.0f}")
    m[1].metric("Budget option", f"{budget*nominal:,.0f}")
    m[2].metric("Coût du call spread", f"{cout*nominal:,.0f}")
    m[3].metric("Participation offerte", f"{part*100:,.0f}%")

    if part < 0.35:
        st.error("Participation sous 35% : invendable. Baisse la protection, allonge la "
                 "maturité, ou mets un cap.")
    elif part > 1.0:
        st.success("Participation au-dessus de 100% : configuration de taux favorable.")

    if spread > 0:
        st.caption(f"La garantie est actualisée au taux de financement de la banque "
                   f"({r*100:,.2f}% + {spread} bp), pas au taux sans risque. C'est ce qui "
                   "permet à un émetteur moins bien noté d'offrir une meilleure "
                   "participation — au prix d'un risque de crédit que le client porte.")

    spots = np.linspace(30, 220, 500)
    perf = np.minimum(spots / S0 - 1, cap / 100 - 1)
    pay = nominal * (protection / 100 + part * np.maximum(perf, 0))
    direct = nominal * spots / S0
    niv = [(S0, f"départ  {S0:,.0f}")]
    if cap < 300:
        niv.append((cap / 100 * S0, f"cap  {cap:,.0f}"))
    graphe = G.payoff(
        spots, pay, direct, nominal, "Ce que touche le client",
        titre=f"Plancher à {protection}% du nominal, {part*100:,.0f}% de la hausse",
        sous_titre="Le client est protégé à la baisse et abandonne une partie de la "
                   "hausse : c'est le même arbitrage vu des deux côtés",
        niveaux=niv,
        echantillon=trajectoires(T, 1.0)[0][:, -1],
        niveaux_h=[(nominal * protection / 100,
                    f"plancher  {nominal*protection/100:,.0f}", G.GAIN)],
        legende_zones=True)
    G.affiche(graphe)
    hausse = min(0.3, cap / 100 - 1)
    G.en_clair(
        f"Pour {G.eur(nominal)} investis sur {G.duree(T)} : le client récupère au moins "
        f"{G.eur(nominal * protection / 100)} à l'échéance, même si le marché s'effondre. Si le "
        f"sous-jacent monte de 30 %, il récupère {G.eur(nominal * (protection / 100 + part * hausse))}, "
        f"contre {G.eur(nominal * 1.3)} en direct.")

    st.subheader("Sensibilité aux taux")
    lignes = []
    for t in [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06]:
        z = protection / 100 * math.exp(-(t + spread / 10000.0) * T)
        b = 1 - z - marge * T
        c_ = call_spread(t)
        lignes.append({"Taux": f"{t*100:.0f}%", "Mis de côté": f"{z*nominal:,.0f}",
                       "Budget option": f"{b*nominal:,.0f}",
                       "Participation": f"{max(b/c_, 0)*100:,.0f}%"})
    st.table(lignes)

    st.info(
        "**Le mécanisme** : la banque doit rembourser le nominal à l'échéance. Elle place "
        "juste ce qu'il faut pour y arriver. Ce qui reste achète un call.\n\n"
        "**A savoir dire en entretien** : taux hauts = capital garanti vendable. Taux à "
        "zéro = participation ridicule, le marché bascule vers BRC et autocalls. "
        "Mouvement observé entre 2015 et 2021, puis l'inverse depuis.")
