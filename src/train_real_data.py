import numpy as np
import pandas as pd
from gradient_descent_numpy import train, predict, compute_errors, mse
import matplotlib.pyplot as plt

df = pd.read_csv("data/processed/daily.csv")

x = df["temperature"].to_numpy()
y = df["consumption_gw"].to_numpy()

cold_df = df[df["temperature"] < 15]
x_cold = cold_df["temperature"].to_numpy()
y_cold = cold_df["consumption_gw"].to_numpy() 

a, b = train(x_values = x,
             y_true = y,
             a = 0,
             b = 0,
             lr_a = 0.005,
             lr_b = 0.5,
             n_steps = 1000)

a_cold, b_cold = train(x_values = x_cold,
             y_true = y_cold,
             a = 0,
             b = 0,
             lr_a = 0.005,
             lr_b = 0.5,
             n_steps = 1000)

errors_model_1 = compute_errors(y_cold, predict(x_cold, a, b))
errors_model_2 = compute_errors(y_cold, predict(x_cold, a_cold, b_cold))

print(f"Model 1 (all year): y = {a:.2f}·x + {b:.2f}")
print(f"Model 2 (cold days): y = {a_cold:.2f}·x + {b_cold:.2f}")
print(f"RMSE on cold days - Model 1: {np.sqrt(mse(errors_model_1)):.2f} GW")
print(f"RMSE on cold days - Model 2: {np.sqrt(mse(errors_model_2)):.2f} GW")

plt.scatter(x, y, s=5, alpha=0.3, label="Real days")
plt.plot(x, predict(x, a, b), color="tab:red", label=f"Model 1 (all year): y = {a:.2f}·x + {b:.2f}")
plt.plot(x_cold, predict(x_cold, a_cold, b_cold), color="tab:green",
         label=f"Model 2 (cold days): y = {a_cold:.2f}·x + {b_cold:.2f}")
plt.axvline(15, color="gray", linestyle=":", label="15 °C threshold")
plt.title("One line for the whole year vs one line for cold days")
plt.xlabel("Average temperature (°C)")
plt.ylabel("Average consumption (GW)")
plt.legend()
plt.grid(alpha=0.3)
plt.show()


