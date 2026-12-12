# House Prices (Ames) — EDA & Model-Ready Preprocessing

A reproducible, leakage-safe pipeline that turns the raw Ames, Iowa housing data into a clean, fully numeric dataset that any regression model can consume.

**79 raw features → 237 model-ready columns · 0 missing values · every continuous feature below |skew| 0.75**

**Run it on Kaggle:** [House Prices – EDA & Preprocessing notebook](https://www.kaggle.com/code/mogemy004/house-prices-eda-preprocessing))

> The project stops at the point where a model would be plugged in. No model is trained here.

## Dataset

[House Prices – Advanced Regression Techniques (Kaggle)](https://www.kaggle.com/c/house-prices-advanced-regression-techniques) — 1,460 training rows, 1,459 test rows, 79 explanatory variables describing residential homes. Data files are not included in this repository; download them from Kaggle.

## Key insights from the EDA

- **Target is right-skewed** (skew 1.88): mean ≈ $181k vs median ≈ $163k. A `log1p` transform brings it to 0.12.
- **Price is driven by quality, living area and location.** `OverallQual` (r = 0.79) and `GrLivArea` (r = 0.71) are the strongest linear predictors; median price ranges from ≈ $88k (`MeadowV`) to ≈ $315k (`NridgHt`).
- **Only 2 real outliers.** IQR rules flag many extreme values, but most are legitimate large/expensive homes. Ids 524 and 1299 (4,000+ sq ft, top quality, sold far below trend — partial sales) are the true anomalies.
- **Redundant features** (|r| > 0.8): `GarageCars`–`GarageArea`, `YearBuilt`–`GarageYrBlt`, `GrLivArea`–`TotRmsAbvGrd`, `TotalBsmtSF`–`1stFlrSF`.
- **In this dataset `NA` usually means "feature absent"** (no pool, no garage, no basement), not "unknown".

  ## Visual highlights

**1. Skewed features** — `LotArea` (skew 12.2) is the extreme case, which motivates the transforms below.

![Feature distributions](images/distributions.png)

**2. Outliers** — only two of the four 4,000+ sq ft houses are inconsistent with the price trend.

![Outlier analysis](images/outliers.png)

**3. Target transformation** — `log1p` brings `SalePrice` skew from 1.88 to 0.12.

![SalePrice before and after log1p](images/target-log.png)

## Preprocessing pipeline

| # | Step | Why |
|---|------|-----|
| 1 | Remove 2 true outliers (on the raw price) | Inconsistent with the size/price trend |
| 2 | `log1p(SalePrice)` | Skew 1.88 → 0.12 |
| 3 | Drop `Utilities`, `GarageArea`, `GarageYrBlt` | Near-constant / redundant |
| 4 | Missing values: `"None"`/`0` for absent features, neighbourhood median for `LotFrontage`, train mode elsewhere | Separates "absent" from truly missing; covers 19 train columns plus 15 that are only missing in test |
| 5 | Ordinal encoding (19 columns) | Preserves quality order (Po < Fa < TA < Gd < Ex) |
| 6 | 11 engineered features (`TotalSF`, `TotalBath`, `HouseAge`, `RemodAge`, …) | Total usable space, age, amenities |
| 7 | `MSSubClass`, `MoSold`, `YrSold` → categorical | They are labels, not quantities |
| 8 | Zero-inflated columns (>85% zeros) → 0/1 flags | The skew comes from the spike at 0; no transform can fix it |
| 9 | Yeo-Johnson power transform on skewed continuous features | Reduces skew without over-correcting |
| 10 | One-hot encoding (26 nominal columns) | Fully numeric matrix |
| 11 | `StandardScaler` | Needed for linear / distance-based models |
| 12 | Automated validation | No NaN/inf, all numeric, identical train/test columns |

**Leakage safety:** every fitted statistic (imputation values, skew list, power transform, scaler) is computed on the training rows only and then applied to the test rows.

## Output

| File | Shape |
|------|-------|
| `X_train.csv` | 1,458 × 237 |
| `y_train.csv` | 1,458 (log1p of `SalePrice`) |
| `X_test.csv` | 1,459 × 237 |
| `test_ids.csv` | 1,459 |

## Using the output

```python
import numpy as np
import pandas as pd

X_train = pd.read_csv("X_train.csv")
y_train = pd.read_csv("y_train.csv").squeeze()
X_test = pd.read_csv("X_test.csv")

model.fit(X_train, y_train)               # train on log price
pred = np.expm1(model.predict(X_test))    # convert back to dollars
```

## How to run

1. Download `train.csv` and `test.csv` from Kaggle and put them in a `data/` folder next to the notebook (on Kaggle the path is detected automatically).
2. Install the requirements: `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`.
3. Open `house-prices-eda-preprocessing.ipynb` and run all cells. The model-ready files are saved to `processed/` (or `/kaggle/working` on Kaggle).

## Tools

Python · Pandas · NumPy · Scikit-learn · Matplotlib · Seaborn

## Author

**Gemy** — [GitHub](https://github.com/Gemy360)
