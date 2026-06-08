"""
Black-Scholes-Merton pricing model and Greeks computation.

All functions follow standard BSM assumptions:
  - European options only
  - Continuous dividend yield ignored (set q=0)
  - Constant volatility and risk-free rate over option life
  - T in years, sigma as annualised decimal (e.g. 0.20 for 20%)

Greeks are per unit (single option, no quantity scaling).
Vega and Rho are expressed per 1% move in vol/rate respectively.
Theta is expressed per calendar day.
"""

import numpy as np
from scipy.stats import norm


def _d1(S: float, K: float, T: float, r: float, sigma: float) -> float:
    return (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))


def _d2(S: float, K: float, T: float, r: float, sigma: float) -> float:
    return _d1(S, K, T, r, sigma) - sigma * np.sqrt(T)


def bsm_price(S: float, K: float, T: float, r: float, sigma: float,
              option_type: str = 'call') -> float:
    """Theoretical option price under BSM."""
    d1 = _d1(S, K, T, r, sigma)
    d2 = _d2(S, K, T, r, sigma)
    if option_type == 'call':
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def delta(S: float, K: float, T: float, r: float, sigma: float,
          option_type: str = 'call') -> float:
    """Rate of change of option price with respect to underlying price (dV/dS)."""
    d1 = _d1(S, K, T, r, sigma)
    if option_type == 'call':
        return norm.cdf(d1)
    return norm.cdf(d1) - 1.0


def gamma(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """Rate of change of Delta with respect to underlying price (d²V/dS²).
    Same for calls and puts.
    """
    d1 = _d1(S, K, T, r, sigma)
    return norm.pdf(d1) / (S * sigma * np.sqrt(T))


def vega(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """Sensitivity to a 1% change in implied volatility (dV/dσ ÷ 100).
    Same for calls and puts.
    """
    d1 = _d1(S, K, T, r, sigma)
    return S * norm.pdf(d1) * np.sqrt(T) / 100.0


def theta(S: float, K: float, T: float, r: float, sigma: float,
          option_type: str = 'call') -> float:
    """Time decay per calendar day (dV/dt ÷ 365)."""
    d1 = _d1(S, K, T, r, sigma)
    d2 = _d2(S, K, T, r, sigma)
    decay_term = -(S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T))
    if option_type == 'call':
        return (decay_term - r * K * np.exp(-r * T) * norm.cdf(d2)) / 365.0
    return (decay_term + r * K * np.exp(-r * T) * norm.cdf(-d2)) / 365.0


def rho(S: float, K: float, T: float, r: float, sigma: float,
        option_type: str = 'call') -> float:
    """Sensitivity to a 1% change in risk-free rate (dV/dr ÷ 100)."""
    d2 = _d2(S, K, T, r, sigma)
    if option_type == 'call':
        return K * T * np.exp(-r * T) * norm.cdf(d2) / 100.0
    return -K * T * np.exp(-r * T) * norm.cdf(-d2) / 100.0


def all_greeks(S: float, K: float, T: float, r: float, sigma: float,
               option_type: str = 'call') -> dict:
    """Return all Greeks and price in a single dict."""
    return {
        'price': bsm_price(S, K, T, r, sigma, option_type),
        'delta': delta(S, K, T, r, sigma, option_type),
        'gamma': gamma(S, K, T, r, sigma),
        'vega':  vega(S, K, T, r, sigma),
        'theta': theta(S, K, T, r, sigma, option_type),
        'rho':   rho(S, K, T, r, sigma, option_type),
    }
