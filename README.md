# Options Risk Analytics Engine

An end-to-end options risk monitoring tool built in Python.  
Computes Greeks, Value at Risk, and stress-test scenarios for multi-leg options portfolios using Black-Scholes-Merton pricing.

---

## What It Does

| Module | Capability |
|---|---|
| `src/bsm.py` | BSM pricing + all Greeks (Delta, Gamma, Vega, Theta, Rho) |
| `src/portfolio.py` | Loads a portfolio CSV, scales Greeks by qty × lot size, flags risk concentrations |
| `src/risk_metrics.py` | Historical VaR, parametric (delta-normal) VaR, 10-scenario stress testing |
| `src/report.py` | 4 charts: Greeks bar, stress waterfall, P&L distribution, position heatmap |

---

## Sample Output

**Portfolio Greeks (12-position NSE options book):**
```
Net Delta  :      1,679.42
Net Gamma  :        19.56
Net Vega   :      9,025.57   (per 1% vol move)
Net Theta  :     -3,131.17   (per calendar day)

VaR 95% (historical)  : INR -107,200
VaR 95% (parametric)  : INR -121,469

Worst stress scenario : Spot -10%   INR -566,756
```

**Risk Flags:**
```
HDFC 1700 CALL (20D) — Delta = 3,035 — 45% of portfolio Delta  [CONCENTRATION FLAG]
```

---

## Methodology

**Greeks** are computed via closed-form Black-Scholes-Merton:

```
Delta(call) = N(d1)                         where  d1 = [ln(S/K) + (r + σ²/2)T] / σ√T
Gamma       = N'(d1) / (S·σ·√T)
Vega        = S·N'(d1)·√T  / 100           (per 1% vol)
Theta(call) = [−S·N'(d1)·σ/2√T − r·K·e^{−rT}·N(d2)] / 365
Rho(call)   = K·T·e^{−rT}·N(d2) / 100     (per 1% rate)
```

**VaR:**
- *Historical*: percentile of simulated P&L distribution (delta approximation, 252 days)
- *Parametric*: Delta × S × σ_daily × z-score × √horizon

**Stress scenarios:** Delta × ΔS + Vega × Δσ for 10 named shocks (spot ±5/10%, vol ±20%, combined, time decay).

---

## Quick Start

```bash
git clone https://github.com/rashmirrsdev/options-risk-engine.git
cd options-risk-engine
pip install -r requirements.txt
python run_demo.py
```

Charts are saved to `./output/`.

---

## Portfolio CSV Format

```csv
ticker,strike,expiry_label,T,spot,sigma,r,option_type,qty,lot_size
NIFTY,24000,14D,0.0384,24200,0.14,0.065,call,5,50
RELIANCE,2800,20D,0.0548,2850,0.22,0.065,put,10,250
```

| Column | Description |
|---|---|
| `T` | Time to expiry in years (e.g. 14 days = 0.0384) |
| `sigma` | Implied volatility as decimal (e.g. 0.20 = 20%) |
| `r` | Risk-free rate as decimal |
| `qty` | Signed quantity — negative = short |
| `lot_size` | Exchange lot size for the underlying |

---

## Run Tests

```bash
python -m pytest tests/ -v
```

---

## Tech Stack

`Python 3.9+` · `NumPy` · `Pandas` · `SciPy` · `Matplotlib` · `Seaborn`
