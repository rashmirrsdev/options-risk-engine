"""
Visualisation and reporting for the options risk engine.
Generates charts saved to PNG files (no interactive display required).
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

sns.set_theme(style='whitegrid', palette='muted')
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'output')


def _ensure_output():
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def plot_portfolio_greeks(portfolio_greeks: pd.Series, filename: str = 'greeks_bar.png'):
    """Horizontal bar chart of net portfolio Greeks."""
    _ensure_output()
    greeks = ['delta', 'gamma', 'vega', 'theta', 'rho']
    values = [portfolio_greeks[g] for g in greeks]
    colors = ['#2ecc71' if v >= 0 else '#e74c3c' for v in values]

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.barh(greeks, values, color=colors, edgecolor='white', height=0.5)
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_xlabel('Net Exposure (INR)')
    ax.set_title('Portfolio Greeks — Net Exposure', fontweight='bold', pad=12)
    for bar, val in zip(bars, values):
        ax.text(val + (max(abs(v) for v in values) * 0.01),
                bar.get_y() + bar.get_height() / 2,
                f'{val:,.0f}', va='center', fontsize=8)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_stress_scenarios(stress_df: pd.DataFrame, filename: str = 'stress_scenarios.png'):
    """Waterfall-style bar chart of stress scenario P&L."""
    _ensure_output()
    colors = ['#2ecc71' if x >= 0 else '#e74c3c' for x in stress_df['Estimated P&L']]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(stress_df['Scenario'], stress_df['Estimated P&L'],
            color=colors, edgecolor='white', height=0.6)
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_xlabel('Estimated P&L (INR)')
    ax.set_title('Stress Scenario Analysis — First-Order P&L Estimates', fontweight='bold', pad=12)
    gain_patch = mpatches.Patch(color='#2ecc71', label='Gain')
    loss_patch = mpatches.Patch(color='#e74c3c', label='Loss')
    ax.legend(handles=[gain_patch, loss_patch])
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_var_distribution(daily_pnl: np.ndarray, var_95: float, var_99: float,
                          filename: str = 'var_distribution.png'):
    """Histogram of simulated daily P&L with VaR thresholds marked."""
    _ensure_output()
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.hist(daily_pnl, bins=50, color='#3498db', alpha=0.7, edgecolor='white')
    ax.axvline(var_95, color='#e67e22', linewidth=1.5, linestyle='--',
               label=f'95% VaR: INR {var_95:,.0f}')
    ax.axvline(var_99, color='#e74c3c', linewidth=1.5, linestyle='--',
               label=f'99% VaR: INR {var_99:,.0f}')
    ax.set_xlabel('Daily P&L (INR)')
    ax.set_ylabel('Frequency')
    ax.set_title('Daily P&L Distribution — Historical VaR', fontweight='bold', pad=12)
    ax.legend()
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_greeks_heatmap(position_df: pd.DataFrame, filename: str = 'greeks_heatmap.png'):
    """Heatmap of per-position Greeks scaled by exposure."""
    _ensure_output()
    greek_cols = ['net_delta', 'net_gamma', 'net_vega', 'net_theta', 'net_rho']
    label_col = position_df.apply(
        lambda r: f"{r['ticker']} {r['strike']} {r['option_type'].upper()} ({r['expiry_label']})",
        axis=1
    )
    heat_df = position_df[greek_cols].copy()
    heat_df.index = label_col
    heat_df.columns = ['Delta', 'Gamma', 'Vega', 'Theta', 'Rho']

    # Normalise each column to [-1, 1] for colour scale
    norm_df = heat_df.div(heat_df.abs().max()).fillna(0)

    fig, ax = plt.subplots(figsize=(9, max(5, len(heat_df) * 0.55)))
    sns.heatmap(norm_df, annot=heat_df.map(lambda x: f'{x:,.0f}'),
                fmt='', cmap='RdYlGn', center=0, linewidths=0.5,
                ax=ax, cbar_kws={'label': 'Normalised exposure'})
    ax.set_title('Position-Level Greeks Heatmap (INR values annotated)', fontweight='bold', pad=12)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def print_risk_summary(portfolio_greeks: pd.Series,
                       var_95: float, var_95_param: float,
                       stress_df: pd.DataFrame) -> None:
    """Print a clean text summary to stdout."""
    sep = '─' * 55
    print(f'\n{sep}')
    print('  OPTIONS PORTFOLIO RISK SUMMARY')
    print(sep)
    print(f'  Net Delta  : {portfolio_greeks["delta"]:>12,.2f}')
    print(f'  Net Gamma  : {portfolio_greeks["gamma"]:>12,.4f}')
    print(f'  Net Vega   : {portfolio_greeks["vega"]:>12,.2f}  (per 1% vol)')
    print(f'  Net Theta  : {portfolio_greeks["theta"]:>12,.2f}  (per calendar day)')
    print(f'  Net Rho    : {portfolio_greeks["rho"]:>12,.4f}  (per 1% rate)')
    print(sep)
    print(f'  VaR 95% (historical)  : ₹{var_95:>12,.0f}')
    print(f'  VaR 95% (parametric)  : ₹{var_95_param:>12,.0f}')
    print(sep)
    worst = stress_df.iloc[0]
    best  = stress_df.iloc[-1]
    print(f'  Worst stress scenario : {worst["Scenario"]:<28} ₹{worst["Estimated P&L"]:>10,.0f}')
    print(f'  Best  stress scenario : {best["Scenario"]:<28} ₹{best["Estimated P&L"]:>10,.0f}')
    print(f'{sep}\n')
