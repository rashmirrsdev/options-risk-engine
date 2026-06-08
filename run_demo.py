"""
Options Risk Analytics Engine — Demo Script

Runs the full pipeline:
  1. Load sample portfolio
  2. Compute per-position and portfolio Greeks
  3. Compute VaR (historical + parametric)
  4. Run stress scenarios
  5. Flag risk concentrations
  6. Generate charts in ./output/

Usage:
    pip install -r requirements.txt
    python run_demo.py
"""

import os
import pandas as pd
import numpy as np

from src.portfolio import (load_portfolio, portfolio_greeks,
                           position_summary, delta_concentration,
                           gamma_concentration_near_expiry)
from src.risk_metrics import (historical_var, parametric_var,
                               simulate_daily_pnl, stress_scenarios)
from src.report import (plot_portfolio_greeks, plot_stress_scenarios,
                        plot_var_distribution, plot_greeks_heatmap,
                        print_risk_summary)

DATA_PATH = os.path.join('data', 'sample_portfolio.csv')

# ── 1. Load portfolio ────────────────────────────────────────────────────────
print('Loading portfolio...')
df = load_portfolio(DATA_PATH)

# ── 2. Position-level Greeks ─────────────────────────────────────────────────
print('\n--- Position-Level Greeks ---')
pos = position_summary(df)
pd.set_option('display.float_format', '{:,.2f}'.format)
pd.set_option('display.max_columns', 12)
pd.set_option('display.width', 120)
print(pos.to_string(index=False))

# ── 3. Portfolio Greeks ──────────────────────────────────────────────────────
port_greeks = portfolio_greeks(df)
print('\n--- Portfolio Net Greeks ---')
for greek, val in port_greeks.items():
    print(f'  {greek:<8}: {val:>14,.4f}')

# ── 4. VaR ──────────────────────────────────────────────────────────────────
# Use weighted average spot for parametric VaR
avg_spot = (df['spot'] * df['qty'].abs() * df['lot_size']).sum() / \
           (df['qty'].abs() * df['lot_size']).sum()
avg_vol  = (df['sigma'] * df['qty'].abs() * df['lot_size']).sum() / \
           (df['qty'].abs() * df['lot_size']).sum()

simulated_pnl = simulate_daily_pnl(port_greeks['delta'], avg_spot, avg_vol, n_days=252)
var_95_hist   = historical_var(simulated_pnl, confidence=0.95)
var_99_hist   = historical_var(simulated_pnl, confidence=0.99)
var_95_param  = parametric_var(port_greeks['delta'], avg_spot, avg_vol, confidence=0.95)

print(f'\n--- Value at Risk ---')
print(f'  Historical VaR 95% : ₹{var_95_hist:>12,.0f}')
print(f'  Historical VaR 99% : ₹{var_99_hist:>12,.0f}')
print(f'  Parametric VaR 95% : ₹{var_95_param:>12,.0f}')

# ── 5. Stress scenarios ──────────────────────────────────────────────────────
stress = stress_scenarios(port_greeks, avg_spot, avg_vol)
print('\n--- Stress Scenarios ---')
print(stress.to_string(index=False))

# ── 6. Risk flags ────────────────────────────────────────────────────────────
print('\n--- Delta Concentration Flags (>20% of portfolio delta) ---')
flags = delta_concentration(df, threshold=0.20)
if flags.empty:
    print('  No concentration flags.')
else:
    print(flags.to_string(index=False))

print('\n--- Gamma Concentration Near Expiry (<7 days) ---')
gamma_flags = gamma_concentration_near_expiry(df, t_threshold=7/365)
if gamma_flags.empty:
    print('  No near-expiry Gamma flags.')
else:
    print(gamma_flags.to_string(index=False))

# ── 7. Generate charts ───────────────────────────────────────────────────────
print('\nGenerating charts...')
p1 = plot_portfolio_greeks(port_greeks)
p2 = plot_stress_scenarios(stress)
p3 = plot_var_distribution(simulated_pnl, var_95_hist, var_99_hist)
p4 = plot_greeks_heatmap(df)

print_risk_summary(port_greeks, var_95_hist, var_95_param, stress)
print(f'Charts saved to:')
for p in [p1, p2, p3, p4]:
    print(f'  {p}')
