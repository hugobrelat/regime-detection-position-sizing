import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm


def note_melange3(p, r):
    """Moins la log-vraisemblance d'un mélange de 3 gaussiennes de même moyenne."""
    w1, w2, s1, s2, s3 = p
    w3 = 1 - w1 - w2
    mu_r = r.mean()
    if w3 <= 0:
        return 1e6
    log1 = np.log(w1) + norm.logpdf(r, mu_r, s1)
    log2 = np.log(w2) + norm.logpdf(r, mu_r, s2)
    log3 = np.log(w3) + norm.logpdf(r, mu_r, s3)
    return -np.logaddexp(np.logaddexp(log1, log2), log3).sum()


def estimer_hmm3(r):
    """HMM 3 régimes (calme, normal, crise).

    Vols par mélange gaussien, puis matrice de transition comptée sur les régimes
    de la vol 21 jours (seuils = milieux géométriques des vols des régimes).
    Renvoie poids, sigmas journaliers, matrice de transition et moyenne.
    """
    mu_r = r.mean()
    res = minimize(note_melange3, x0=[0.4, 0.5, 0.005, 0.011, 0.03], args=(r,),
                   bounds=[(0.01, 0.98), (0.01, 0.98), (0.001, 0.98), (0.001, 0.98), (0.001, 0.98)],
                   method="L-BFGS-B")
    w1, w2, s1, s2, s3 = res.x
    w3 = 1 - w1 - w2
    sigma3 = np.array([s1, s2, s3])

    s_ann = sigma3 * np.sqrt(252)
    seuil_bas = np.sqrt(s_ann[0] * s_ann[1])
    seuil_haut = np.sqrt(s_ann[1] * s_ann[2])
    vol21 = pd.Series(r).rolling(21).std().dropna().values * np.sqrt(252)
    regime = np.where(vol21 < seuil_bas, 0, np.where(vol21 < seuil_haut, 1, 2))

    compte = np.zeros((3, 3))
    for t in range(1, len(regime)):
        compte[regime[t-1], regime[t]] += 1
    proba = compte / compte.sum(axis=1, keepdims=True)

    return np.array([w1, w2, w3]), sigma3, proba, mu_r


def update(p_hier, r, transition_matrix, mu, sigmas):
    """Une étape du filtre forward : probabilités des régimes après le rendement r."""
    prior = p_hier @ transition_matrix
    post = prior * norm.pdf(r, mu, sigmas)
    return post / post.sum()


def p_crise_hmm_wf(logrets, debut=2003, fin=2026):
    """Probabilité du régime de crise pour demain, en walk-forward (ré-estimation annuelle)."""
    morceaux = []
    for an in range(debut, fin + 1):
        poids, sig, proba_an, mu_an = estimer_hmm3(logrets.loc[:str(an - 1)].values)

        r_jusqua = logrets.loc[:str(an)]
        filtre = np.zeros((len(r_jusqua), 3))
        p = poids
        for t in range(len(r_jusqua)):
            filtre[t] = update(p, r_jusqua.iloc[t], proba_an, mu_an, sig)
            p = filtre[t]

        p_demain = filtre @ proba_an
        p_crise = pd.Series(p_demain[:, 2], index=r_jusqua.index)
        morceaux.append(p_crise.loc[str(an)])

    return pd.concat(morceaux)
