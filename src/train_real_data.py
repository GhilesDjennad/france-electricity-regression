import numpy as np
import pandas as pd
from gradient_descent_numpy import train, predict, compute_errors, mse
import matplotlib.pyplot as plt

def rmse(x_values, y_true, a, b):
    predictions = predict(x_values = x_values, a = a, b = b)
    errors = compute_errors(y_true = y_true, y_pred = predictions)
    return np.sqrt(mse(errors=errors))

def predict_two_pieces(x_values, a_cold, b_cold, warm_level, threshold):
    cold_predictions = predict(x_values=x_values, a=a_cold, b=b_cold)
    return np.where(x_values < threshold, cold_predictions, warm_level)

df = pd.read_csv("data/processed/daily.csv", parse_dates=["date"])

train_df = df[df["date"] < "2025-01-01"]
print(train_df.shape)
test_df = df[df["date"] >= "2025-01-01"]
print(test_df.shape)

train_cold_df = train_df[train_df["temperature"] < 15]
test_cold_df = test_df[test_df["temperature"] < 15]
train_warm_df = train_df[train_df["temperature"] >= 15]

warm_level = train_warm_df["consumption_gw"].mean()
print(f"Warm level: {warm_level:.2f} GW")

x_train_cold = train_cold_df["temperature"].to_numpy()
y_train_cold = train_cold_df["consumption_gw"].to_numpy()
x_test_cold = test_cold_df["temperature"].to_numpy()
y_test_cold = test_cold_df["consumption_gw"].to_numpy()

a_cold, b_cold = train(x_values = x_train_cold,
                       y_true = y_train_cold,
                       a = 0,
                       b = 0,
                       lr_a = 0.005,
                       lr_b = 0.5,
                       n_steps = 1000)

print(f"Cold model - RMSE train: {rmse(x_train_cold, y_train_cold, a_cold, b_cold):.2f} GW")
print(f"Cold model - RMSE test:  {rmse(x_test_cold, y_test_cold, a_cold, b_cold):.2f} GW")

x_train = train_df["temperature"].to_numpy()
y_train = train_df["consumption_gw"].to_numpy()
x_test = test_df["temperature"].to_numpy()
y_test = test_df["consumption_gw"].to_numpy()

a, b = train(x_values = x_train,
             y_true = y_train,
             a = 0,
             b = 0,
             lr_a = 0.005,
             lr_b = 0.5,
             n_steps = 1000)

print(f"Model 1 - RMSE train: {rmse(x_train, y_train, a, b):.2f} GW")
print(f"Model 1 - RMSE test:  {rmse(x_test, y_test, a, b):.2f} GW")

# Two-piece model: evaluated on ALL test days
two_pieces_test = predict_two_pieces(x_test, a_cold, b_cold, warm_level, threshold=15)
two_pieces_errors = compute_errors(y_true=y_test, y_pred=two_pieces_test)
print(f"Two-piece model - RMSE test: {np.sqrt(mse(two_pieces_errors)):.2f} GW")

# Plot
x_sorted = np.sort(x_test)
plt.scatter(x_test, y_test, s=5, alpha=0.3, label="Test days")
plt.plot(x_sorted, predict(x_sorted, a, b), color="tab:red", label="Model 1 (one line)")
plt.plot(x_sorted, predict_two_pieces(x_sorted, a_cold, b_cold, warm_level, threshold=15),
         color="tab:green", label="Two-piece model")
plt.axvline(15, color="gray", linestyle=":", label="15 °C threshold")
plt.title("One line vs two-piece model (test days 2025-2026)")
plt.xlabel("Average temperature (°C)")
plt.ylabel("Average consumption (GW)")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("docs/images/two_piece_model.png", dpi=150, bbox_inches="tight")
plt.show()
