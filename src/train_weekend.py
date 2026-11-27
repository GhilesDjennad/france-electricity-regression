import numpy as np
import pandas as pd

from gradient_descent_numpy import compute_errors, mse

THRESHOLD = 15
SPLIT_DATE = "2025-01-01"


def predict_multi(x1, x2, a1, a2, b):
    return a1 * x1 + a2 * x2 + b


def gradient_step_multi(x1, x2, y_true, a1, a2, b, lr_a1, lr_a2, lr_b):
    predictions = predict_multi(x1, x2, a1, a2, b)
    errors = compute_errors(y_true=y_true, y_pred=predictions)
    b += lr_b * np.mean(errors)
    a1 += lr_a1 * np.mean(errors * x1)
    a2 += lr_a2 * np.mean(errors * x2)
    return a1, a2, b


def train_multi(x1, x2, y_true, a1, a2, b, lr_a1, lr_a2, lr_b, n_steps):
    for i in range(n_steps):
        if i % 100 == 0:
            errors = compute_errors(y_true, predict_multi(x1, x2, a1, a2, b))
            print(f"Step {i}: a1 = {a1:.4f}, a2 = {a2:.4f}, b = {b:.4f}, MSE = {mse(errors):.4f}")
        a1, a2, b = gradient_step_multi(x1, x2, y_true, a1, a2, b, lr_a1, lr_a2, lr_b)
    return a1, a2, b


def rmse_multi(x1, x2, y_true, a1, a2, b):
    predictions = predict_multi(x1, x2, a1, a2, b)
    errors = compute_errors(y_true=y_true, y_pred=predictions)
    return np.sqrt(mse(errors))


if __name__ == "__main__":
    # 1. Load the data and create the weekend column
    df = pd.read_csv("data/processed/daily.csv", parse_dates=["date"])
    df["is_weekend"] = (df["date"].dt.day_of_week >= 5).astype(int)
    print(f"Share of weekend days: {df['is_weekend'].mean():.3f}")

    # 2. Train/test split in time, then keep cold days only
    train_df = df[df["date"] < SPLIT_DATE]
    test_df = df[df["date"] >= SPLIT_DATE]
    train_cold_df = train_df[train_df["temperature"] < THRESHOLD]
    test_cold_df = test_df[test_df["temperature"] < THRESHOLD]

    # 3. Inputs (x1, x2) and target (y) for train and test
    x1_train = train_cold_df["temperature"].to_numpy()
    x2_train = train_cold_df["is_weekend"].to_numpy()
    y_train = train_cold_df["consumption_gw"].to_numpy()

    x1_test = test_cold_df["temperature"].to_numpy()
    x2_test = test_cold_df["is_weekend"].to_numpy()
    y_test = test_cold_df["consumption_gw"].to_numpy()

    # 4. Training
    a1, a2, b = train_multi(x1=x1_train,
                            x2=x2_train,
                            y_true=y_train,
                            a1=0,
                            a2=0,
                            b=0,
                            lr_a1=0.005,
                            lr_a2=0.5,
                            lr_b=0.5,
                            n_steps=1000)

    # 5. Results
    print(f"Model: consumption = {a1:.2f}·temperature {a2:+.2f}·is_weekend {b:+.2f}")
    print(f"RMSE train (cold days): {rmse_multi(x1_train, x2_train, y_train, a1, a2, b):.2f} GW")
    print(f"RMSE test  (cold days): {rmse_multi(x1_test, x2_test, y_test, a1, a2, b):.2f} GW")