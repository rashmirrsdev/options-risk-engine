"""
Options portfolio aggregation.

Loads a portfolio of positions and computes per-position and
portfolio-level Greeks, scaled by quantity and lot size.
"""

import pandas as pd
import numpy as np
from .bsm import all_greeks

GREEKS = ['price', 'delta', 'gamma', 'vega', 'theta', 'rho']


def load_portfolio(csv_path: str) -> pd.DataFrame:
    """Load positions from CSV and compute scaled Greeks."""
    df = pd.read_csv(csv_path)
    _validate(df)

    greeks_rows = df.apply(
        lambda r: all_greeks(r['spot'], r['strike'], r['T'], r['r'], r['sigma'], r['option_type']),
        axis=1,
        result_type='expand'
    )
    df = pd.concat([df, greeks_rows], axis=1)

    # Scale to actual exposure: greek × qty × lot_size
    for g in GREEKS:
        df[f'net_{g}'] = df[g] * df['qty'] * df['lot_size']

    return df


def portfolio_greeks(df: pd.DataFrame) -> pd.Series:
    """Net portfolio-level Greeks (sum across all positions)."""
    net_cols = [f'net_{g}' for g in GREEKS]
    totals = df[net_cols].sum()
    totals.index = GREEKS
    return totals


def position_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per-position Greeks table for display."""
    cols = ['ticker', 'strike', 'expiry_label', 'option_type', 'qty', 'lot_size',
            'net_price', 'net_delta', 'net_gamma', 'net_vega', 'net_theta', 'net_rho']
    return df[cols].copy()


def delta_concentration(df: pd.DataFrame, threshold: float = 0.20) -> pd.DataFrame:
    """Flag positions whose absolute Delta exceeds `threshold` share of total portfolio Delta."""
    total_delta = df['net_delta'].abs().sum()
    df = df.copy()
    df['delta_share'] = df['net_delta'].abs() / (total_delta + 1e-10)
    flagged = df[df['delta_share'] > threshold]
    return flagged[['ticker', 'strike', 'expiry_label', 'option_type',
                     'net_delta', 'delta_share']].copy()


def gamma_concentration_near_expiry(df: pd.DataFrame,
                                     t_threshold: float = 7/365) -> pd.DataFrame:
    """Flag positions with high Gamma and fewer than `t_threshold` years to expiry.
    Short Gamma near expiry is a pin risk — spot can rapidly cross the strike.
    """
    at_risk = df[(df['T'] <= t_threshold) & (df['net_gamma'].abs() > 0)]
    return at_risk[['ticker', 'strike', 'expiry_label', 'option_type',
                    'T', 'net_gamma', 'net_delta']].copy()


def _validate(df: pd.DataFrame) -> None:
    required = {'ticker', 'strike', 'T', 'spot', 'sigma', 'r', 'option_type', 'qty', 'lot_size'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Portfolio CSV missing columns: {missing}")
    if not df['option_type'].isin(['call', 'put']).all():
        raise ValueError("option_type must be 'call' or 'put'")
    if (df['T'] <= 0).any():
        raise ValueError("Time to expiry T must be > 0")
