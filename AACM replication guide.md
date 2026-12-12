# AACM replication guide

Abrahams, Adrian, Crump and Moench (2016), "Decomposing Real and Nominal Yield Curves" (NY Fed SR 570).
Code: class `RealACM` in `pyacm/acm.py`, github.com/gusamarante/pyacm.

## At a glance

**Inputs**
- Nominal zero yields, 1–120m
- TIPS zero yields, 23–120m
- TIPS fitting errors
- Dealer volumes (FR2004)
- CPI-U, NSA
- Liquidity factor (built)

**Code fixes (Step 1)**
1. Month-end, not averages
2. Liquidity not demeaned
3. VAR with sample mean
4. Lag short rate, TIPS returns
5. Add 23m TIPS point
6. Liquidity-adjusted breakeven
7. GLS-weighted $\tilde\mu$

**Lag correction (Step 2)**
- Strip 3m nominal tail
- New tab of real yields
- No code change
- IRP still at 2y, 5y, 10y

---

## 1. Data shopping list

Five raw series plus one constructed series. Everything is estimated on **end-of-month** observations. Paper sample: 1999:01 to 2014:11 ($T=191$ months).

| # | Series | Source | What to extract | Maturities / span | Units and notes |
|---|---|---|---|---|---|
| 1 | Nominal zero-coupon Treasury yields | GSW (2007), Fed file `feds200628.csv` | Svensson parameters BETA0–3, TAU1–2; evaluate at every monthly maturity | 1–120m, consecutive; from 1998-12 | Cont. compounded, % (divide by 100). 1m = short rate; PCs use 3–120m |
| 2 | TIPS zero-coupon real yields | GSW (2010), Fed file `feds200805.csv` | Svensson parameters; evaluate at every monthly maturity | 23–120m; from 1999-01 | Cont. compounded, %. 23m only for the 24m return |
| 3 | Liquidity input A: TIPS fitting errors | Bond-level TIPS data (e.g. Bloomberg) + GSW TIPS curve | Daily mean *absolute* gap between observed and curve-fitted TIPS yields | Daily, 1999 on | Mean absolute error, not RMSE |
| 4 | Liquidity input B: dealer volumes | NY Fed FR2004 primary dealer statistics | Weekly transactions: nominal Treasuries (ex-TIPS) and TIPS | Weekly, 1999 on | Ratio nominal/TIPS, 13-week MA. Check the Jan-2022 reporting change |
| 5 | CPI-U, not seasonally adjusted | BLS CUUR0000SA0 or FRED CPIAUCNS | Monthly index level | From 1998-12 | Unlagged, as in the paper |

### Liquidity factor (constructed)

1. Standardise input A and input B (subtract mean, divide by standard deviation).
2. Take their equal-weighted average.
3. Shift so the minimum is zero. Illiquidity can then only raise yields.
4. Daily use: hold the weekly volume component constant within the week.

### Svensson zero-coupon yield (items 1 and 2)

For maturity $m$ in years:

$$
y(m)=\beta_0+\beta_1\,\frac{1-e^{-m/\tau_1}}{m/\tau_1}
+\beta_2\left(\frac{1-e^{-m/\tau_1}}{m/\tau_1}-e^{-m/\tau_1}\right)
+\beta_3\left(\frac{1-e^{-m/\tau_2}}{m/\tau_2}-e^{-m/\tau_2}\right)
$$

GSW exclude very short bills from the nominal fit, so 1–2m yields are extrapolated. The paper uses them anyway.

### Input workbook

| Sheet | Columns | Content |
|---|---|---|
| `nominal_eom` | 1, 2, …, 120 | Nominal zero yields, decimals, month-end rows |
| `tips_eom` | 23, 24, …, 120 | TIPS zero yields, decimals |
| `liquidity_eom` | liquidity | Constructed factor, minimum 0 |
| `cpi` | CPI | CPI-U NSA index level |
| `tips_lagadj_eom` | 23, 24, …, 120 | Step 2 only: lag-adjusted real yields (Section 3) |

Settings:

```python
n_factors_n=3, n_factors_r=2,
selected_maturities_n=[6, 12, 24, ..., 120], selected_maturities_r=[24, 36, ..., 120]
```

---

## 2. Code fixes (Step 1: replicate the paper)

Each fix shows the current code, then the replacement. Fixes 2 and 3 go together. All patches were applied to a copy of the repo and run end-to-end on its US sample data.

### Fix 1. End-of-month data, not monthly averages

The paper uses month-end observations. The class averages within each month, and its frequency check fails on recent pandas (which returns `'ME'`).

Current (`__init__`):
```python
self.curve_monthly = nominal_curve.resample('ME').mean()
self.tips_curve_monthly = real_curve.resample('ME').mean()
self.liquidity_monthly = liquidity.resample('ME').mean()
```
Fix:
```python
self.curve_monthly = nominal_curve.resample('ME').last()
self.tips_curve_monthly = real_curve.resample('ME').last()
self.liquidity_monthly = liquidity.resample('ME').last()
```
Current (`_assertions`):
```python
assert pd.infer_freq(nominal_curve_m.index) == 'M', \
```
Fix:
```python
assert pd.infer_freq(nominal_curve_m.index) in ('M', 'ME'), \
```

### Fix 2. Keep the liquidity factor anchored at zero

The factor has minimum zero so its yield contribution is a positive premium. Demeaning destroys this. Scale only.

Current (`_get_pcs`):
```python
liq_std = (liq_m - liq_m.mean()) / liq_m.std()
liq_d_std = (liq_d - liq_m.mean()) / liq_m.std()
```
Fix:
```python
liq_std = liq_m / liq_m.std()
liq_d_std = liq_d / liq_m.std()
```

### Fix 3. VAR with its sample mean

The paper sets $\mu_X$ to the sample mean. The code forces it to zero, which is wrong once Fix 2 is applied. The nominal recursion must then use $\tilde\mu=(I-\Phi)\mu_X-\lambda_0$, which returns $\tilde\mu$ when priced and the physical drift when $\lambda=0$.

Current (`_estimate_var`):
```python
X = self.pc_factors_m.T
T = X.shape[1]
X_lhs = X.values[:, 1:]    # X_{t+1}
X_rhs = np.vstack((np.ones((1, T - 1)), X.values[:, :-1]))  # [1; X_t]
var_coeffs = X_lhs @ np.linalg.pinv(X_rhs)
phi = var_coeffs[:, 1:]
mu_X = np.zeros((self.n_factors, 1))
var_coeffs[:, [0]] = 0
v = X_lhs - var_coeffs @ X_rhs
Sigma = v @ v.T / (T - 2)
```
Fix:
```python
X = self.pc_factors_m.T.values
mu_X = X.mean(axis=1, keepdims=True)          # sample mean, as in the paper
Xd = X - mu_X
X_lhs, X_rhs = Xd[:, 1:], Xd[:, :-1]
phi = X_lhs @ np.linalg.pinv(X_rhs)
v = X_lhs - phi @ X_rhs
Sigma = v @ v.T / v.shape[1]
```
Current (`_nominal_affine_coefficients`):
```python
mu_tilde = self.mu_X.flatten() - lambda0
```
Fix:
```python
mu_tilde = (np.eye(self.n_factors) - self.phi) @ self.mu_X.flatten() - lambda0
```

### Fix 4. Lag the short rate in TIPS excess returns

The return from $t$ to $t+1$ subtracts the rate known at $t$. Nominal returns already do this; TIPS returns use the rate at $t+1$.

Current (`_get_real_returns`):
```python
rf = self.curve_monthly.iloc[:, 0] / 12
```
Fix:
```python
rf = (self.curve_monthly.iloc[:, 0] / 12).shift(1)
```

### Fix 5. Supply a 23-month TIPS point (data fix)

The code zeroes the return of the shortest TIPS column. Start the TIPS curve at 23m and keep `selected_maturities_r = [24, ..., 120]`: the zeroed column is then the unused 23m. Optional: drop 23m before the real PCA in `_get_pcs` to match the paper's 24–120m cross-section.

### Fix 6. Liquidity-adjusted breakeven, expected inflation and IRP

The paper subtracts the liquidity components from both nominal and TIPS yields. The code subtracts only the real leg, with the wrong sign. The version below removes the liquidity loading from fitted and expected yields on both curves, so that breakeven = expected inflation + IRP holds exactly. The paper does not print this formula.

Current (`forward_rates_ts`):
```python
breakeven     = miy_n - miy_r
irp           = tp_n  - tp_r
liq_adj_be    = breakeven - liq_r
exp_inflation = liq_adj_be - irp
```
Fix:
```python
liqE_n = pd.Series(-dB_rn[liq_idx]   * X_d[:, liq_idx] / span, index=idx)
liqE_r = pd.Series(-dB_rn_r[liq_idx] * X_d[:, liq_idx] / span, index=idx)

breakeven     = miy_n - miy_r
liq_adj_be    = breakeven - (liq_n - liq_r)
exp_inflation = (rny_n - liqE_n) - (rny_r - liqE_r)
irp           = liq_adj_be - exp_inflation
```
Same fix for spot yields (add at the end of `__init__`):
```python
tips_cols = self.real_curve.columns
L = self.pc_factors_d.iloc[:, -1].values[:, None]      # liquidity factor, T x 1
mats_r = tips_cols.values / 12
liq_n  = -(L * self.B_n[tips_cols - 1, -1]) / mats_r
liqE_n = -(L * self.B_rn_n[tips_cols - 1, -1]) / mats_r
liq_r  = -(L * self.B_r[:, -1]) / mats_r
liqE_r = -(L * self.B_rn_r[:, -1]) / mats_r
self.liq_adj_be    = self.breakeven - (liq_n - liq_r)
self.exp_inflation = (self.rny_n[tips_cols] - liqE_n) - (self.rny_r - liqE_r)
self.irp           = self.liq_adj_be - self.exp_inflation
```
Apply the same lines in `forward_rates_cs` if used. Note: `rny_*` are physical-measure (expectations) yields, despite the name.

### Fix 7. GLS-weighted risk-neutral drift $\tilde\mu$

The paper estimates $\tilde\mu=-(\hat B'\hat\Sigma_e^{-1}\hat B)^{-1}\hat B'\hat\Sigma_e^{-1}(\hat\alpha+\tfrac12\hat\gamma)$, weighting by the return-error covariance as for $\tilde\Phi$. The code uses unweighted least squares. On the sample data this moves the average 10y IRP by about 14bp, so it matters.

Current (`_stacked_sur`):
```python
mu_tilde = inv(B_gls.T @ B_gls) @ (B_gls.T @ rhs)  # K,
```
Fix:
```python
mu_tilde = inv(B_gls.T @ Sigma_e_inv @ B_gls) @ (B_gls.T @ Sigma_e_inv @ rhs)  # K,
```

### Validation after the fixes

- **Fit.** With Fixes 1–7 on the repo's sample data, the 5y and 10y nominal yields fit with 3–5bp RMSE and TIPS with 5–9bp. The 20–25bp misfit seen in the unfixed code is gone.
- **Round trip.** Simulating data from the fixed model and re-estimating recovers the 10y nominal fit (3bp) and the 10y IRP dynamics (correlation 0.98); the IRP *level* comes back within about 15bp, the least precisely pinned part of any term structure model.
- **Against the paper.** Compare pricing errors with Table 9 and the 5y5y decomposition with Figure 7.

---

## 3. Indexation-lag correction (Step 2: data only)

| Step | What you do | Real-yield input | Validate against |
|---|---|---|---|
| 1. Replicate | Section 1 data + Section 2 fixes | Raw GSW TIPS yields (`tips_eom`) | AACM Table 9, Figure 7 |
| 2. Lag-corrected | Same data, code, settings; swap one tab | Lag-adjusted real yields (`tips_lagadj_eom`) | Step 1: report Step 2 − Step 1 |

### Why a TIPS yield is not a real yield

TIPS are indexed to CPI with a 3-month lag. A TIPS bought at $t$ and maturing at $t+h$ pays $P_{t+h-3}/P_{t-3}$: it is protected against inflation for its first $h-3$ months only, and over its last 3 months it is a fixed nominal claim, i.e. a 3-month bill. Grishchenko and Huang (2012, FEDS 2012-06) strip that nominal tail out. AACM ignores the lag (unlagged CPI; TIPS under 24m dropped).

### The conversion (Grishchenko–Huang, eq. 14)

For a real maturity of $\varepsilon$ months, use the TIPS yield at $h=\varepsilon+3$ (yields in decimals, maturities in months):

$$
\begin{aligned}
y^{R}_t(\varepsilon) &= \frac{h}{\varepsilon}\,y^{\mathrm{TIPS}}_t(h)-\frac{3}{\varepsilon}\,f_t(\varepsilon,3)+\frac{12}{\varepsilon}\,\omega_t(\varepsilon), \qquad h=\varepsilon+3\\
f_t(\varepsilon,3) &= \frac{h\,y_t(h)-\varepsilon\,y_t(\varepsilon)}{3} \qquad \text{(3-month nominal log forward from } \varepsilon \text{ to } h\text{)}\\
\omega_t(\varepsilon) &= \operatorname{Cov}_t\Big(q_{t+\varepsilon}(3),\;\textstyle\sum_{i=1}^{\varepsilon}\pi_{t+i}\Big) \qquad \text{(log 3m bill price at } t+\varepsilon \text{ vs cumulative inflation)}
\end{aligned}
$$

- **Nominal-tail term:** the main correction. It always lowers the real yield, since the nominal forward is well above the TIPS yield.
- **Covariance term $\omega$:** small and negative. GH Table 2: about 0.7bp at 57m and 3.9bp at 117m (annualised).

### Maturities: the IRP stays at 2y, 5y, 10y

GH fix the TIPS maturity and report real yields at 57, 81, 117m. Here we fix the *real* maturity on the grid the model needs and read the TIPS yield 3 months further out. Column 60 of the new tab is a true 60-month real yield. Breakevens and IRP therefore come out at 24, 60, 120 months as usual.

| Real maturity in the tab | TIPS yield used | Nominal yields for the forward |
|---|---|---|
| 23m (only for the 24m return) | 26m | 23m and 26m |
| 24m (2y) | 27m | 24m and 27m |
| 60m (5y) | 63m | 60m and 63m |
| 120m (10y) | 123m | 120m and 123m |

You need GSW TIPS and nominal yields out to 123 months for this tab; evaluate them from the Svensson parameters. The nominal tab fed to the model stays at 1–120m.

### How to build the tab

1. Take month-end GSW parameters for both curves.
2. For every $\varepsilon=23,\dots,120$: TIPS yield at $h=\varepsilon+3$, nominal yields at $\varepsilon$ and $h$.
3. Compute the forward and the real yield. Store in decimals, columns $=\varepsilon$.
4. $\omega$: set to zero (cost up to about 4bp at 10y), or estimate with GH's rolling 10-year VAR of inflation and the 3m bill log price (FRED DTB3 month-end; your GH guide recommends 1-month SA CPI and its corrected eq. 10).
5. Pass the tab as `real_curve`; keep `selected_maturities_r = [24, ..., 120]`.

Python (tested on dummy parameters):
```python
import numpy as np, pandas as pd

def svensson(m, p):
    """m: maturities in years; p: GSW parameters, rows = dates. Returns yields in % p.a."""
    b0, b1, b2, b3, t1, t2 = (p[c].values[:, None] for c in
                              ["BETA0", "BETA1", "BETA2", "BETA3", "TAU1", "TAU2"])
    x1, x2 = m[None, :] / t1, m[None, :] / t2
    f1, f2 = (1 - np.exp(-x1)) / x1, (1 - np.exp(-x2)) / x2
    return b0 + b1 * f1 + b2 * (f1 - np.exp(-x1)) + b3 * (f2 - np.exp(-x2))

def lag_adjusted_real_curve(nom_par, tips_par, eps=np.arange(23, 121), L=3, omega=None):
    """nom_par, tips_par: month-end GSW parameters, same dates. omega: DataFrame (dates x eps), decimals."""
    h = eps + L                                          # TIPS maturities used (26..123)
    y_tips_h = svensson(h / 12, tips_par)
    y_nom_h = svensson(h / 12, nom_par)
    y_nom_e = svensson(eps / 12, nom_par)
    fwd = (h * y_nom_h - eps * y_nom_e) / L              # 3m nominal log forward, % p.a.
    y_real = (h / eps) * y_tips_h - (L / eps) * fwd      # strip the nominal tail
    if omega is not None:
        y_real = y_real + (1200 / eps) * omega.values    # covariance correction
    return pd.DataFrame(y_real / 100, index=nom_par.index, columns=eps)   # decimals
```

### Implications

- **Real yields fall, breakevens rise:** about 16bp at 5y and 13bp at 10y on GH's 2000–2008 averages; larger at short maturities.
- **Not all of it goes to the IRP:** AACM re-estimates everything and splits the higher breakeven between expected inflation and IRP. Measure it as Step 2 − Step 1.
- **CPI stays unlagged in the code:** the tab now holds ideal real yields, which is exactly the bond AACM prices. Lagging inflation in the code as well would correct twice.
- **Liquidity factor unchanged:** it does not use this tab.
- **Departs from the paper by design:** validate Step 1 first, then treat Step 2 as a documented adjustment.
- **Short end:** the GSW TIPS curve is least reliable at short maturities; treat 2–3y with more caution than 5–10y.

### Is the Step 2 IRP exact?

It removes the main known bias in using TIPS yields as real yields, so it is better than Step 1, but not exact. What remains: $\omega$ if set to zero or estimated outside the model, the liquidity proxy, the TIPS deflation floor and CPI seasonality (modelled by neither AACM nor GH), and the usual imprecision of the IRP level in any term structure model (about 15bp in the round-trip test).
