import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.neural_network import MLPClassifier


# Шаг 1. Один нейрон с ReLU.
x = np.array([3.0, 2.0])
w = np.array([0.5, -1.0])
b = 0.25
z = x @ w + b
print("Шаг 1: z:", z, "ReLU:", max(0.0, z))

b_changed = 1.0
z_changed = x @ w + b_changed
print("Задание 1: b=1.0, z:", z_changed, "ReLU:", max(0.0, z_changed))

# Шаг 2 и Задание 2. Градиентный спуск для веса без смещения.
x_train = np.array([1.0, 2.0, 3.0, 4.0])
y_train = 2.0 * x_train
learning_rates = (0.01, 0.05, 0.15)
curves = {}

plt.figure(figsize=(7, 4))
for lr in learning_rates:
    weight = 0.0
    history = []

    for epoch in range(30):
        pred = weight * x_train
        error = pred - y_train
        loss = np.mean(error ** 2)
        history.append(loss)
        grad = 2 * np.mean(error * x_train)
        weight -= lr * grad

    curves[lr] = (history, weight)
    print(f"lr={lr:.2f}: loss {history[0]:.4f} -> {history[-1]:.4f}, weight={weight:.4f}")
    plt.plot(history, marker=".", label=f"lr={lr:.2f}")

plt.xlabel("Epoch")
plt.ylabel("MSE")
plt.legend()
plt.tight_layout()
plt.savefig("learning_rates.png", dpi=140)
plt.close()

# Отдельный график эталонного learning rate lr=0.05.
history_005 = curves[0.05][0]
plt.plot(history_005, marker=".")
plt.xlabel("Epoch")
plt.ylabel("MSE")
plt.tight_layout()
plt.savefig("loss.png", dpi=140)
plt.close()

# Шаг 3 и Задание 3. XOR.
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([0, 1, 1, 0])
xor_models = {
    "hidden_2": MLPClassifier(
        hidden_layer_sizes=(2,), activation="tanh", solver="lbfgs",
        max_iter=1000, random_state=42
    ),
    "hidden_8": MLPClassifier(
        hidden_layer_sizes=(8,), activation="tanh", solver="lbfgs",
        max_iter=1000, random_state=42
    ),
    "hidden_8_alpha_01": MLPClassifier(
        hidden_layer_sizes=(8,), activation="tanh", solver="lbfgs",
        alpha=0.1, max_iter=1000, random_state=42
    ),
}

print("\nXOR:")
for name, net in xor_models.items():
    net.fit(X, y)
    prediction = net.predict(X).tolist()
    shapes = [coefficient.shape for coefficient in net.coefs_]
    print(name, "prediction:", prediction, "weight_shapes:", shapes)

# Мини-челлендж: проверяем скорость 0.30 на тех же данных.
probe_lr = 0.30
weight = 0.0
probe_history = []
for epoch in range(30):
    pred = weight * x_train
    error = pred - y_train
    probe_history.append(float(np.mean(error ** 2)))
    grad = 2 * np.mean(error * x_train)
    weight -= probe_lr * grad

print("Mini-challenge lr=0.30:",
      "first_loss", round(probe_history[0], 4),
      "last_loss", round(probe_history[-1], 4),
      "weight", round(weight, 4))
