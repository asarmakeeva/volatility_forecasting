# Volatility Forecasting: GARCH vs LSTM

Comprehensive comparison of classical GARCH and EGARCH models and deep learning LSTM for financial volatility forecasting.


## 🚀 Quick Start

```bash
# Install
pip install -r requirements.txt

# Or directly
python compare_garch_lstm.py SPY 2015-01-01 2025-11-20 or current
```

---

## 📁 Project Structure

```
vol-forecasting/
├── compare.py         # Main comparison script
├── data/
│   └── download.py
├── evaluate/
│   ├── diagnose_data.py
│   └── eval.py
├── figs/
├── models/
│   ├── baseline.py                 
│   ├── garch_model.py              
│   └── lstm.py 
├── notebooks/
│   ├── exploratory_data.ipynb  # ✓ Complete GARCH research
│   └── post_processing.ipunb
└── rsults/                         
```

**Try other assets:**
```bash
python compare.py --data data/QQQ.csv   
python compare.py --data data/SPY.csv
```

---

## 🔬 Methodology

- **Walk-forward validation** (expanding window, monthly refit)
- **Important lags**: [1, 2, 6, 11, 16] (from feature analysis)
- **Evaluation**: RMSE, MAE, QLIKE

---

## ⚙️ Configuration

```python
IMPORTANT_LAGS = [1, 2, 6, 11, 16]
GARCH_MODELS = ['garch', 'egarch']
LSTM_SEQ_LEN = 30
VOL_TARGET = 0.10
```

---

## 📚 Key Findings

## Volatility Forecasting: Multi-Model Comparison

### Models Evaluated
1. GARCH(1,1) - parametric volatility clustering
2. EGARCH(1,1) - asymmetric response to shocks  
3. Historical (20-day rolling) - naive baseline
4. LSTM - deep learning approach

### Key Findings

**High persistence dominates**: All models achieved ρ ≈ 0.95 correlation 
with realized volatility, matching naive persistence baseline (ρ = 0.9477). 
This reveals the fundamental challenge: volatility autocorrelation is so 
strong that sophisticated models struggle to add marginal value.

**Regime-dependent performance** (see Oct 2025 volatility spike):
- GARCH/EGARCH: Responsive to shocks but prone to overshooting
- LSTM/Historical: Conservative, missed regime transition entirely
- Neither approach balanced responsiveness with stability

**LSTM limitations**: Despite multivariate features (returns, volume, 
range indicators), the LSTM converged to a persistence-like strategy. 
Performance indistinguishable from 20-day rolling average suggests 
insufficient signal in features to overcome volatility's strong AR(1) 
component.

### Critical Insight
High correlation ≠ forecasting skill in volatile markets. Models should 
be evaluated on:
1. Directional accuracy during regime changes
2. Performance asymmetry (upside vs downside vol)  
3. Economic value (e.g., option pricing errors, portfolio allocation)

### Future Work
- Predict volatility changes (delta vol) rather than levels
- Hybrid approach: GARCH for normal periods, ML for regime detection
- Incorporate implied volatility (VIX) for forward-looking information

**Use GARCH when:**
- Limited data (< 2 years)
- Need interpretability
- Stable markets

**Use LSTM when:**
- Large dataset (3+ years)
- Regime changes frequent
- Multiple data sources
