# France Electricity Regression

Predicting France's daily electricity consumption from temperature and the day of the week, with linear regression written **from scratch** (gradient descent in pure Python, then NumPy) and tested on real data from RTE.

## Key result

On days the model had never seen (January 2025 – September 2026), the final model **halves the prediction error** compared to a single straight line:

| Model | RMSE on all test days |
|---|---|
| One straight line for the whole year | 6.26 GW |
| Two-piece model (heating line below 15 °C, flat level above) | 3.86 GW |
| **Two-piece model + weekend** | **3.10 GW** |

![Final model: temperature + weekend](docs/images/final_model.png)

## Motivation

This is a learning project. The goal was not to call a library, but to understand **how a model actually learns**:

- what a cost function is (MSE) and why errors are squared,
- how gradient descent finds the best parameters step by step,
- why the learning rate matters,
- how to evaluate a model honestly on data it has never seen,
- how a model with several inputs works (multiple linear regression).

Everything is implemented by hand first, then checked against scikit-learn.

## Data

| Data | Source | Period used |
|---|---|---|
| Electricity consumption (MW, every 30 min, mainland France excluding Corsica) | [Consommation quotidienne brute](https://www.data.gouv.fr/datasets/consommation-quotidienne-brute) – RTE, via Open Data Réseaux Énergies (ODRÉ) | 2018-01-01 → 2026-09-30 |
| Daily min / max / mean temperature per *département* | [Température quotidienne départementale](https://www.data.gouv.fr/datasets/5eb236728ad018f2f0fe1b9e) – data.gouv.fr | 2018-01-01 → 2026-09-30 |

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

- **train**: 2018 – 2024 (2,557 days)
- **test**: 2025 – September 2026 (638 days), only used for the final evaluation.

### 5. Two-piece model

Since a straight line only works on cold days, the model is split at 15 °C:

- **below 15 °C**: a line learned on cold days only,
- **15 °C and above**: a flat level, equal to the mean consumption of warm training days (the best flat line for the MSE is the mean).

![Two-piece model vs one line](docs/images/two_piece_model.png)

The two pieces were trained **separately**, yet they meet almost exactly at 15 °C (44.0 GW vs 43.5 GW), which confirms the threshold.

### 6. Adding a second input: the weekend

For the same temperature, consumption still varies by several GW. Part of it comes from weekends, when offices, factories and schools are closed. The cold-day model becomes a **multiple linear regression**:

```
consumption = a1 × temperature + a2 × is_weekend + b       (is_weekend = 1 on Saturday/Sunday, 0 otherwise)
```

Gradient descent works the same way: each parameter is updated with **its own input**.

```
a1 ← a1 + lr × mean(errors × temperature)
a2 ← a2 + lr × mean(errors × is_weekend)
b  ← b  + lr × mean(errors)
```

Learned on cold training days: `a1 = −2.27`, `a2 = −6.02`, `b = 79.61`.
At the same temperature, France consumes about **6 GW less on weekends**.

For warm days, the flat level is split in two: **45.14 GW** on weekdays and **39.58 GW** on weekends. The weekend effect learned separately in summer (−5.6 GW) is very close to the winter one (−6.0 GW).

### 7. Models compared

| Model | Parameters learned on train | RMSE train | RMSE test |
|---|---|---|---|
| One line, all days | a = −1.38, b = 70.30 | 5.66 GW | 6.26 GW |
| One line, cold days only (< 15 °C) | a = −2.25, b = 77.73 | 4.87 GW * | 4.27 GW * |
| Cold days + weekend | a1 = −2.27, a2 = −6.02, b = 79.61 | 4.05 GW * | 3.57 GW * |
| Two-piece | cold line + warm level 43.52 GW | – | 3.86 GW |
| **Two-piece + weekend (final)** | cold days + weekend model, warm levels 45.14 / 39.58 GW | – | **3.10 GW** |

\* computed on cold days only. The other models are evaluated on **all** days.

Observations:

- **Train and test errors are close** for every model: with only a few parameters, the models cannot memorise the training days, so they generalise well (no overfitting).
- On cold days, consumption increases by about **2.25 GW for each degree lost**, much more than the 1.38 GW suggested by the single line.
- Adding the weekend barely changes the temperature effect (−2.25 → −2.27): weekends happen in winter and summer alike, so the two inputs are independent.
- The error was halved **without any complex model**: only lines and averages, chosen to match the shape of the data.

## Limitations and next steps

- **Public holidays**: some weekdays (Christmas week, 1 January, 1 May…) behave like Sundays and sit far below the weekday curve. A third input `is_holiday` is the natural next step.
- **Air conditioning**: above ~22 °C, consumption rises again while the model stays flat. A third piece could model it.
- **Smooth transition**: the real curve is rounded between 15 and 20 °C, not a sharp angle.
- **Unusual periods**: the 2020 lockdown and the 2022 energy-saving period do not follow the usual behaviour.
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
│   ├── train_real_data.py          # train/test split, one-line and two-piece models
│   └── train_weekend.py            # multiple regression with the weekend + final model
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
python src/train_real_data.py         # one-line and two-piece models
python src/train_weekend.py           # weekend model and final model

# 5. Run the tests
pytest
```

## Author

Ghiles Djennad – [GitHub](https://github.com/GhilesDjennad)