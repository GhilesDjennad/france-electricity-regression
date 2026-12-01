import numpy as np
import matplotlib.pyplot as plt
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


def predict_final(x1, x2, a1, a2, b, warm_weekday, warm_weekend, threshold):
    cold_predictions = predict_multi(x1, x2, a1, a2, b)
    warm_predictions = np.where(x2 == 1, warm_weekend, warm_weekday)
    return np.where(x1 < threshold, cold_predictions, warm_predictions)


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
    
    # 6. Warm days: one flat level for weekdays, one for weekends
    train_warm_df = train_df[train_df["temperature"] >= THRESHOLD]
    warm_weekday = train_warm_df[train_warm_df["is_weekend"] == 0]["consumption_gw"].mean()
    warm_weekend = train_warm_df[train_warm_df["is_weekend"] == 1]["consumption_gw"].mean()
    print(f"Warm level - weekday: {warm_weekday:.2f} GW, weekend: {warm_weekend:.2f} GW")

    # 7. Final model, evaluated on ALL test days
    x1_test_all = test_df["temperature"].to_numpy()
    x2_test_all = test_df["is_weekend"].to_numpy()
    y_test_all = test_df["consumption_gw"].to_numpy()

    final_predictions = predict_final(x1_test_all, x2_test_all, a1, a2, b,
                                      warm_weekday, warm_weekend, THRESHOLD)
    final_errors = compute_errors(y_true=y_test_all, y_pred=final_predictions)
    print(f"Final model - RMSE test (all days): {np.sqrt(mse(final_errors)):.2f} GW")

    # 8. Plot: weekdays and weekends separately
    weekday_mask = x2_test_all == 0
    weekend_mask = x2_test_all == 1
    plt.scatter(x1_test_all[weekday_mask], y_test_all[weekday_mask], s=5, alpha=0.4,
                color="tab:blue", label="Test weekdays")
    plt.scatter(x1_test_all[weekend_mask], y_test_all[weekend_mask], s=5, alpha=0.4,
                color="tab:orange", label="Test weekends")

    x_sorted = np.sort(x1_test_all)
    plt.plot(x_sorted, predict_final(x_sorted, np.zeros_like(x_sorted), a1, a2, b,
                                     warm_weekday, warm_weekend, THRESHOLD),
             color="tab:blue", label="Model - weekday")
    plt.plot(x_sorted, predict_final(x_sorted, np.ones_like(x_sorted), a1, a2, b,
                                     warm_weekday, warm_weekend, THRESHOLD),
             color="tab:orange", label="Model - weekend")
    plt.axvline(THRESHOLD, color="gray", linestyle=":", label=f"{THRESHOLD} °C threshold")
    plt.title("Final model: temperature + weekend (test days 2025-2026)")
    plt.xlabel("Average temperature (°C)")
    plt.ylabel("Average consumption (GW)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig("docs/images/final_model.png", dpi=150, bbox_inches="tight")
    plt.show()