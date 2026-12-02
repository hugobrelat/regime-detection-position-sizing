import numpy as np
from scipy.stats import kurtosis, norm, skew

GAMMA = 0.5772


def _denominateur(pnl, sr):
    g3 = skew(pnl)
    g4 = kurtosis(pnl, fisher=False)
    return np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2)


def psr(pnl, sr_ref=0.0):
    """Probabilistic Sharpe Ratio : P(vrai Sharpe > sr_ref), Sharpe journaliers."""
    sr = pnl.mean() / pnl.std()
    T = len(pnl)
    return norm.cdf((sr - sr_ref) * np.sqrt(T - 1) / _denominateur(pnl, sr))


def sr0(sharpes_ann):
    """Meilleur Sharpe journalier attendu par chance parmi N essais."""
    sharpes_jour = np.asarray(sharpes_ann) / np.sqrt(252)
    N = len(sharpes_jour)
    V = sharpes_jour.var()
    return np.sqrt(V) * ((1 - GAMMA) * norm.ppf(1 - 1/N) + GAMMA * norm.ppf(1 - 1/(N * np.e)))


def dsr(pnl, sharpes_ann):
    """Deflated Sharpe Ratio (Bailey & López de Prado) : PSR avec SR0 comme barre."""
    return psr(pnl, sr0(sharpes_ann))
