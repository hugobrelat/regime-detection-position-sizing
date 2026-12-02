import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
from scipy.stats import t as student


def prevision_ewma(logrets, lam=0.94):
    """Vol EWMA annualisée (RiskMetrics)."""
    r = logrets.values
    var = np.zeros(len(r))
    var[0] = r[:21].var()
    for t in range(1, len(r)):
        var[t] = lam * var[t-1] + (1 - lam) * r[t] ** 2
    return pd.Series(np.sqrt(var) * np.sqrt(252), index=logrets.index)


def garch_var(params, r):
    """Variance GARCH(1,1) jour par jour."""
    omega, alpha, beta = params
    var = np.zeros(len(r))
    var[0] = r[:21].var()
    for t in range(1, len(r)):
        var[t] = omega + alpha * r[t] ** 2 + beta * var[t-1]
    return var


def note_garch(params, r):
    """Moins la log-vraisemblance du GARCH(1,1)."""
    omega, alpha, beta = params
    if alpha + beta >= 1:
        return 1e10
    v = garch_var(params, r)
    log_lik = norm.logpdf(r[1:], r.mean(), np.sqrt(v[:-1]))
    return -log_lik.sum()


def estimer_garch(r):
    """Paramètres (omega, alpha, beta) par maximum de vraisemblance."""
    res = minimize(note_garch, x0=[1e-6, 0.08, 0.9], args=(r,),
                   bounds=[(1e-8, 1e-4), (0.001, 0.5), (0.5, 0.999)], method="L-BFGS-B")
    return res.x


def prevision_garch_wf(logrets, debut=2003, fin=2026):
    """Vol GARCH annualisée en walk-forward : ré-estimation chaque année sur le passé."""
    morceaux = []
    for an in range(debut, fin + 1):
        params = estimer_garch(logrets.loc[:str(an - 1)].values)
        r_jusqua = logrets.loc[:str(an)]
        v = pd.Series(garch_var(params, r_jusqua.values), index=r_jusqua.index)
        morceaux.append(v.loc[str(an)])
    return np.sqrt(pd.concat(morceaux)) * np.sqrt(252)


def predictive(x, alpha, beta):
    """Densité prédictive Student de chaque longueur de run (prior Normal-Inverse-Gamma)."""
    return student.pdf(x, df=2 * alpha, loc=0, scale=np.sqrt(beta / alpha))


def prevision_bocpd(logrets, H=1/250, a0=1, b0=0.0001):
    """Vol BOCPD annualisée (Adams & MacKay 2007) : moyenne des variances des runs."""
    r = logrets.values
    T = len(r)

    p_run = np.array([1.0])
    alpha = np.array([a0])
    beta = np.array([b0])
    var = np.zeros(T)

    for t in range(T):
        x = r[t]
        pred = predictive(x, alpha, beta)

        croissance = p_run * pred * (1 - H)
        rupture = (p_run * pred * H).sum()

        p_run = np.concatenate([[rupture], croissance])
        p_run = p_run / p_run.sum()

        alpha = np.concatenate([[a0], alpha + 0.5])
        beta = np.concatenate([[b0], beta + x ** 2 / 2])

        var[t] = (p_run * beta / alpha).sum()

    return pd.Series(np.sqrt(var) * np.sqrt(252), index=logrets.index)


def evaluer(df, reel="real"):
    """Biais, RMSE et MAE de chaque prévision, en log du ratio prévue / réalisée."""
    lignes = []
    for nom in df.columns.drop(reel):
        erreur = np.log(df[nom] / df[reel])
        lignes.append({"prévision": nom,
                       "biais": erreur.mean(),
                       "RMSE": np.sqrt((erreur ** 2).mean()),
                       "MAE": erreur.abs().mean()})
    return pd.DataFrame(lignes).set_index("prévision").sort_values("RMSE").round(3)
