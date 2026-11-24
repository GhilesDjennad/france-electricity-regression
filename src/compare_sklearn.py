from sklearn.linear_model import LinearRegression

from gradient_descent_numpy import temperatures, consumptions, train

if __name__ == "__main__":
    a, b = train(x_values=temperatures,
                 y_true=consumptions,
                 a=0,
                 b=0,
                 lr_a=0.01,
                 lr_b=0.5,
                 n_steps=1000)

    model = LinearRegression()
    model.fit(temperatures.reshape(-1, 1), consumptions)

    print(f"My model:     a = {a:.4f}, b = {b:.4f}")
    print(f"scikit-learn: a = {model.coef_[0]:.4f}, b = {model.intercept_:.4f}")