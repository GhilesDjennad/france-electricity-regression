import numpy as np
import pandas as pd
from gradient_descent_numpy import train, predict, compute_errors, mse
import matplotlib.pyplot as plt

def rmse(x_values, y_true, a, b):
    predictions = predict(x_values = x_values, a = a, b = b)
    errors = compute_errors(y_true = y_true, y_pred = predictions)
    return np.sqrt(mse(errors=errors))

df = pd.read_csv("data/processed/daily.csv", parse_dates=["date"])

train_df = df[df["date"] < "2025-01-01"]
print(train_df.shape)
test_df = df[df["date"] >= "2025-01-01"]
print(test_df.shape)

train_cold_df = train_df[train_df["temperature"] < 15]
test_cold_df = test_df[test_df["temperature"] < 15]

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
