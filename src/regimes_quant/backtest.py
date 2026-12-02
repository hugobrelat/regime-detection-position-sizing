import numpy as np
import pandas as pd


def run_backtest(weights, returns, rf=None, cost_bps=2.0):
    """Backtest quotidien : poids décidés en t, appliqués au rendement de t+1.

    Le cash rapporte rf et la position au-dessus de 1 est empruntée à rf.
    Coûts proportionnels au turnover, en points de base.
    """
    if rf is None:
        rf = pd.Series(0.0, index=returns.index)

    position = weights.shift(1).fillna(0.0)
    turnover = position.diff().abs().fillna(0.0)
    cost = turnover * cost_bps / 10000
    pnl = position * returns + (1 - position) * rf - cost
    equity = (1 + pnl).cumprod()
    return pd.DataFrame({"position": position, "pnl": pnl, "equity": equity,
                         "turnover": turnover, "cost": cost, "rf": rf})


def summary(bt, nom="stratégie"):
    """CAGR, vol, Sharpe (en excès de rf), drawdown max et turnover annuel."""
    pnl = bt["pnl"]
    n_years = len(pnl) / 252

    cagr = bt["equity"].iloc[-1] ** (1 / n_years) - 1
    vol = pnl.std() * np.sqrt(252)
    excess = pnl - bt["rf"]
    sharpe = excess.mean() / excess.std() * np.sqrt(252)
    dd = bt["equity"] / bt["equity"].cummax() - 1
    turnover = bt["turnover"].mean() * 252
    return pd.DataFrame({"CAGR": cagr, "Vol": vol, "Sharpe": sharpe,
                         "MaxDD": dd.min(), "turnover": turnover}, index=[nom])


def vol_target(vol_prevue, cible=0.1, plafond=1.5):
    """Poids = cible / vol prévue, plafonné."""
    return (cible / vol_prevue).clip(upper=plafond).fillna(0)


def hysteresis(p_stress, seuil_haut, seuil_bas):
    """Drapeau 0/1 : passe à 1 au-dessus de seuil_haut, revient à 0 sous seuil_bas."""
    etat = 0
    etats = []
    for p in p_stress.values:
        if etat == 0 and p > seuil_haut:
            etat = 1
        elif etat == 1 and p < seuil_bas:
            etat = 0
        etats.append(etat)
    return pd.Series(etats, index=p_stress.index)
