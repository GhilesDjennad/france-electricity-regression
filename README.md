# France Electricity Regression

Predicting France's daily electricity consumption from temperature, with a linear regression written **from scratch** (gradient descent in pure Python, then NumPy) and tested on real data from RTE.

## Key result

On days the model had never seen (January 2025 - September 2026), a **two-piece linear model** reduces the prediction error by **38%** compared to a single straight line:

| Model | RMSE on test days |
|---|---|
| One straight line for the whole year | 6.26 GW |
| **Two-piece model** (heating line below 15 °C, flat level above) | **3.86 GW** |

![Two-piece model vs one line](docs/images/two_piece_model.png)

## Motivation

This is a learning project. The goal was not to call a library, but to understand **how a model actually learns**:

- what a cost function is (MSE) and why errors are squared,
- how gradient descent finds the best parameters step by step,
- why the learning rate matters,
- how to evaluate a model honestly on data it has never seen.

Everything is implemented by hand first, then checked against scikit-learn.

## Data

| Data | Source | Period used |
|---|---|---|
| Electricity consumption (MW, every 30 min, mainland France excluding Corsica) | [Consommation quotidienne brute](https://www.data.gouv.fr/datasets/consommation-quotidienne-brute) - RTE, via Open Data Réseaux Énergies (ODRÉ) | 2018-01-01 → 2026-09-30 |
| Daily min / max / mean temperature per *département* | [Température quotidienne départementale](https://www.data.gouv.fr/datasets/5eb236728ad018f2f0fe1b9e) - data.gouv.fr | 2018-01-01 → 2026-09-30 |

Preparation (`src/prepare_data.py`):

1. keep only the electricity column and the local date (not the UTC timestamp, so late-evening values stay on the right day),
2. average the 48 half-hour values into one **daily mean consumption** (converted to GW),
3. average the ~96 *départements* into one **daily mean temperature**,
4. merge both on the date → **3,195 days**, saved to `data/processed/daily.csv`.

The raw files are not included in the repository (see [How to run](#how-to-run)).

## Approach

### 1. Linear regression from scratch

The model is a line: `consumption = a × temperature + b`.
Training minimises the **mean squared error (MSE)** with gradient descent:

```
repeat:
    predictions = a·x + b
    errors      = y − predictions
    b ← b + lr_b × mean(errors)
    a ← a + lr_a × mean(errors × x)
```

- `src/gradient_descent.py`: pure Python, with lists and loops, to see every step.
- `src/gradient_descent_numpy.py`: the same algorithm, vectorised with NumPy.
- `src/compare_sklearn.py`: scikit-learn's `LinearRegression` finds **exactly the same line** on a toy dataset (a = −2.1, b = 83.8).
- `tests/`: pytest checks that each function and the full training reproduce known results.

### 2. The data is not a straight line

![Daily consumption vs temperature](docs/images/raw_data.png)

Consumption drops steadily as temperature rises (electric heating) until about **15 °C**, then stays roughly flat. Above ~22 °C it rises again slightly (air conditioning).
A single straight line has to compromise: it is not steep enough in winter and keeps going down in summer when the real data does not.

### 3. When the learning rate explodes

The learning rates that worked on the toy dataset made training **diverge** on real data (parameters and MSE grew to infinity).
Reason: the gradient for `a` is `mean(errors × x)`. With a full year of temperatures (up to 30 °C), `x` is larger, so the same learning rate makes steps that jump over the minimum. Reducing `lr_a` from 0.01 to 0.005 fixed it.

### 4. Honest evaluation: train/test split in time

Days that follow each other are very similar, so a random split would leak information. The data is split **by date**:

- **train**: 2018 - 2024 (2,557 days)
- **test**: 2025 - September 2026 (638 days), only used for the final evaluation.

### 5. Models compared

| Model | Parameters learned on train | RMSE train | RMSE test |
|---|---|---|---|
| One line, all days | a = −1.38, b = 70.30 | 5.66 GW | 6.26 GW |
| One line, cold days only (< 15 °C) | a = −2.25, b = 77.73 | 4.87 GW | 4.27 GW |
| **Two-piece**: cold line below 15 °C, flat level above | cold line above + level = 43.52 GW | - | **3.86 GW** |

The "cold days" RMSEs are computed on cold days only; the other two models are evaluated on **all** test days.

Observations:

- **Train and test errors are close** for every model: with only 2 parameters, the models cannot memorise the training days, so they generalise well (no overfitting).
- On cold days, consumption increases by about **2.25 GW for each degree lost**, much more than the 1.38 GW suggested by the single line.
- The two pieces were trained **separately**, yet they meet almost exactly at 15 °C (44.0 GW vs 43.5 GW), which confirms the threshold.

## Limitations and next steps

- **Air conditioning**: above ~22 °C, the flat level underestimates consumption. A third piece could model it.
- **Smooth transition**: the real curve is rounded between 15 and 20 °C, not a sharp angle.
- **Other factors**: for the same temperature, consumption varies by several GW (weekends, holidays, 2020 lockdown, 2022 energy-saving period). Adding the **day of the week** as a second input (multiple linear regression) is the next step.
- **National temperature**: it is a simple average of *départements*, not weighted by population.

## Project structure

```
france-electricity-regression/
├── data/                       # not tracked by git
│   ├── raw/                    # downloaded files (consumption.csv, temperature.csv)
│   └── processed/              # daily.csv, produced by prepare_data.py
├── docs/
│   └── images/                 # figures used in this README
├── src/
│   ├── gradient_descent.py         # gradient descent in pure Python
│   ├── gradient_descent_numpy.py   # same algorithm with NumPy
│   ├── compare_sklearn.py          # comparison with scikit-learn
│   ├── prepare_data.py             # cleaning and merging the raw data
│   └── train_real_data.py          # train/test split, models and evaluation
├── tests/
│   └── test_gradient_descent.py
├── pytest.ini
└── requirements.txt
```

## How to run

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1        # Windows (PowerShell)
# source .venv/bin/activate       # Linux / macOS

# 2. Install dependencies
pip install -r requirements.txt
```

3. Download both datasets as **CSV** from the links in [Data](#data) and save them as:
   - `data/raw/consumption.csv`
   - `data/raw/temperature.csv`

   Also create the folders `data/processed/` and `docs/images/`.

```bash
# 4. Run the scripts
python src/gradient_descent.py        # toy example, pure Python
python src/compare_sklearn.py         # toy example vs scikit-learn
python src/prepare_data.py            # builds data/processed/daily.csv
python src/train_real_data.py         # trains and evaluates the models

# 5. Run the tests
pytest
```

## Author

Ghiles Djennad - [GitHub](https://github.com/GhilesDjennad)