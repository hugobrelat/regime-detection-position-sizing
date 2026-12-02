import numpy as np
import yfinance as yf


def telecharger(ticker, debut="1993-01-01"):
    """Rendements simples et log-rendements quotidiens d'un ticker Yahoo Finance."""
    prix = yf.download(tickers=ticker, start=debut, auto_adjust=True,
                       multi_level_index=False, progress=False)["Close"].dropna()
    rets = (prix / prix.shift(1) - 1).dropna()
    logrets = np.log(prix / prix.shift(1)).dropna()
    return rets, logrets


def taux_sans_risque(index, debut="1993-01-01"):
    """Taux journalier des T-bills 3 mois (^IRX), connu la veille, aligné sur index."""
    irx = yf.download(tickers="^IRX", start=debut, auto_adjust=True,
                      multi_level_index=False, progress=False)["Close"]
    rf = irx.reindex(index).ffill() / 252 / 100
    return rf.shift(1).fillna(0)
