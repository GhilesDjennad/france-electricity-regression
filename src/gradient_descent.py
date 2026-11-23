import matplotlib.pyplot as plt

temperatures = [-2, 2, 6, 10, 14]
consumptions = [88, 80, 71, 62, 55]

def predict(x_values, a, b):    
    return [a * x + b for x in x_values]

def compute_errors(y_true, y_pred):
    return [y - p for y, p in zip(y_true, y_pred)]

def mse(errors):
    return sum(e * e for e in errors) / len(errors)

def gradient_step(x_values, y_true, a, b, lr_a, lr_b):
    predictions = predict(x_values, a, b)
    errors = compute_errors(y_true, predictions)
    b += lr_b * (sum(errors) / len(errors))
    a += lr_a * (sum(error * x for error, x in zip(errors, x_values)) / len(errors))
    return a, b

def train(x_values, y_true, a, b, lr_a, lr_b, n_steps):
    for i in range(n_steps):
        if i % 100 == 0:
            errors = compute_errors(y_true, predict(x_values, a, b))
            print(f"Step {i}: a = {a:.4f}, b = {b:.4f}, MSE = {mse(errors):.4f}")
        a, b = gradient_step(x_values, y_true, a, b, lr_a, lr_b)
    return a, b

def plot_model(x_values, y_true, a, b):
    predictions = predict(x_values, a, b)                                  
    plt.scatter(x_values, y_true, color="black", label="Real data")          
    plt.plot(x_values, predictions, color="tab:blue",
             label=f"Model: y = {a:.2f}·x + {b:.2f}")                        
    plt.title("France electricity consumption vs temperature")
    plt.xlabel("Temperature (°C)")
    plt.ylabel("Consumption (GW)")
    plt.legend()
    plt.grid(alpha=0.3)                                                      
    plt.show()

if __name__ == "__main__":
    a, b = train(x_values = temperatures,
                 y_true = consumptions,
                 a = 0,
                 b = 0,
                 lr_a = 0.01,
                 lr_b = 0.5,
                 n_steps = 1000
                 )
    print(f"a = {a:.4f}, b = {b:.4f}")
    plot_model(temperatures, consumptions, a, b)