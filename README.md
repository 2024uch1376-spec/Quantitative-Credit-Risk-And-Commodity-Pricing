# Quantitative Credit Risk & Commodity Pricing

An end-to-end quantitative finance and risk analytics pipeline built in Python (`NumPy`, `Pandas`, `Scikit-learn`, `SciPy`, `Matplotlib`), modeling consumer credit default exposure and seasonal commodity storage arbitrage.

## Modules

### 1. Loan Default Probability (PD) & Expected Loss Modeling
- **Models:** Calibrated Logistic Regression (`0.9299 ROC-AUC`, `0.0903 Brier Score`) and Random Forest (`0.9177 ROC-AUC`) on borrower debt, income, employment tenure, and FICO profiles.
- **Portfolio Risk Metric:** Computes Expected Loss ($\text{EL} = \text{PD} \times \text{EAD} \times (1 - R)$) across $10.36M in exposure at default.

### 2. FICO Score Quantization via Dynamic Programming
- **Algorithm:** Maximizes binomial log-likelihood $LL = \sum [k_i \ln(p_i) + (n_i - k_i)\ln(1 - p_i)]$ in $O(B \cdot M^2)$ time to discretize continuous FICO scores (`300–850`) into **5 optimal credit rating tiers** with monotonic default rates (`14.31%` in Tier 1 to `45.50%` in Tier 5).

### 3. Natural Gas Price Forecasting & Storage Contract Valuation
- **Forecasting:** Parametric linear-trend + sinusoidal seasonal regression extrapolating 12-month forward natural gas prices (`$/MMBtu`).
- **Contract Valuation:** Models cash flows, capacity limits, injection/withdrawal fees, and monthly storage costs across summer-to-winter arbitrage schedules.
