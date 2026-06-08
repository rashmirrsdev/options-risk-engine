"""
Risk metrics: VaR (historical and parametric) and stress scenario analysis.
"""

import numpy as np
import pandas as pd
from scipy.stats import norm


# ── Value at Risk ────────────────────────────────────────────────────────────

def historical_var(daily_pnl: np.ndarray, confidence: float = 0.95) -> float:
    """Historical simulation VaR.

    Parameters
    ----------
    daily_pnl   : 1-D array of daily portfolio P&L values
    confidence  : VaR confidence level (default 95%)

    Returns
    -------
    Negative float — the loss not exceeded with `confidence` probability.
    """
    return float(np.percentile(daily_pnl, (1 - confidence) * 100))


def parametric_var(net_delta: float, spot: float, annual_vol: float,
                   confidence: float = 0.95, horizon_days: int = 1) -> float:
    """Delta-normal parametric VaR.

    Uses the linear (Delta) approximation: P&L ≈ Delta × ΔS.
    Does NOT capture Gamma (non-linearity) — treat as a lower bound.

    Parameters
    ----------
    net_delta    : Portfolio net Delta (shares equivalent)
    spot         : Representative underlying spot price
    annual_vol   : Annualised volatility (decimal, e.g. 0.20)
    confidence   : VaR confidence level
    horizon_days : Holding period in trading days
    """
    daily_vol = annual_vol / np.sqrt(252)
    z = norm.ppf(1 - confidence)
    return net_delta * spot * daily_vol * z * np.sqrt(horizon_days)


def simulate_daily_pnl(net_delta: float, spot: float, annual_vol: float,
                       n_days: int = 252, seed: int = 42) -> np.ndarray:
    """Simulate daily P&L using Delta approximation for historical VaR demo.

    In production this would use actual realised P&L history.
    Here we generate a synthetic 1-year P&L series for illustration.
    """
    rng = np.random.default_rng(seed)
    daily_vol = annual_vol / np.sqrt(252)
    spot_moves = rng.normal(0, daily_vol * spot, size=n_days)
    return net_delta * spot_moves


# ── Stress Scenarios ─────────────────────────────────────────────────────────

def stress_scenarios(portfolio_greeks: pd.Series,
                     spot: float,
                     base_vol: float) -> pd.DataFrame:
    """First-order stress P&L estimates using Delta and Vega.

    Each scenario is a named shock. P&L is approximate (Delta × ΔS + Vega × Δσ).
    Gamma contribution is excluded — note this understates loss for short Gamma books.

    Parameters
    ----------
    portfolio_greeks : Series with keys 'delta', 'gamma', 'vega', 'theta'
    spot             : Representative portfolio spot price
    base_vol         : Current implied vol level (decimal)
    """
    d = portfolio_greeks['delta']
    v = portfolio_greeks['vega']
    th = portfolio_greeks['theta']

    scenarios = {
        'Spot +5%':          d * spot * 0.05,
        'Spot +10%':         d * spot * 0.10,
        'Spot -5%':          d * spot * -0.05,
        'Spot -10%':         d * spot * -0.10,
        'Vol +20% (abs)':    v * base_vol * 0.20 * 100,
        'Vol -20% (abs)':    v * base_vol * -0.20 * 100,
        'Time decay 1 day':  th * 1,
        'Time decay 5 days': th * 5,
        'Spot -10% + Vol +30%': (d * spot * -0.10) + (v * base_vol * 0.30 * 100),
        'Spot +10% + Vol -20%': (d * spot * 0.10) + (v * base_vol * -0.20 * 100),
    }

    df = pd.DataFrame(list(scenarios.items()), columns=['Scenario', 'Estimated P&L'])
    df['Direction'] = df['Estimated P&L'].apply(lambda x: 'Gain' if x >= 0 else 'Loss')
    return df.sort_values('Estimated P&L')
