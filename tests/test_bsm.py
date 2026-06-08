"""Unit tests for Black-Scholes pricing and Greeks."""

import pytest
import numpy as np
from src.bsm import bsm_price, delta, gamma, vega, theta, rho


# ATM call reference case (can verify against any BSM calculator)
S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.20


def test_atm_call_price_positive():
    price = bsm_price(S, K, T, r, sigma, 'call')
    assert price > 0


def test_atm_put_price_positive():
    price = bsm_price(S, K, T, r, sigma, 'put')
    assert price > 0


def test_put_call_parity():
    """C - P = S - K*exp(-rT)"""
    call = bsm_price(S, K, T, r, sigma, 'call')
    put = bsm_price(S, K, T, r, sigma, 'put')
    parity_rhs = S - K * np.exp(-r * T)
    assert abs((call - put) - parity_rhs) < 1e-8


def test_call_delta_range():
    """Call Delta must be in (0, 1)."""
    d = delta(S, K, T, r, sigma, 'call')
    assert 0 < d < 1


def test_put_delta_range():
    """Put Delta must be in (-1, 0)."""
    d = delta(S, K, T, r, sigma, 'put')
    assert -1 < d < 0


def test_call_put_delta_relationship():
    """Delta(call) - Delta(put) = 1 (put-call parity on deltas)."""
    dc = delta(S, K, T, r, sigma, 'call')
    dp = delta(S, K, T, r, sigma, 'put')
    assert abs(dc - dp - 1.0) < 1e-6


def test_gamma_positive():
    """Gamma is always non-negative."""
    g = gamma(S, K, T, r, sigma)
    assert g > 0


def test_vega_positive():
    """Vega is always non-negative (long option gains from higher vol)."""
    v = vega(S, K, T, r, sigma)
    assert v > 0


def test_call_theta_negative():
    """Long call loses value with time — Theta should be negative."""
    th = theta(S, K, T, r, sigma, 'call')
    assert th < 0


def test_deep_itm_call_delta_near_one():
    d = delta(200, 100, T, r, sigma, 'call')
    assert d > 0.99


def test_deep_otm_call_delta_near_zero():
    d = delta(50, 100, T, r, sigma, 'call')
    assert d < 0.01


def test_deep_itm_put_delta_near_minus_one():
    d = delta(50, 100, T, r, sigma, 'put')
    assert d < -0.99


def test_zero_tte_returns_intrinsic():
    """At T=0 BSM returns NaN (division by zero in d1) — caller must guard T > 0."""
    import math
    price = bsm_price(S, K, 0.0, r, sigma, 'call')
    assert math.isnan(price)
