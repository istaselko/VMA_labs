import matplotlib.pyplot as plt
import numpy as np


def u_exact(x):
    return 1.0 / (x**2)


def sweep_method(h):
    N = int(round(1.0 / h))
    x = np.array([1.0 + i * h for i in range(N + 1)])

    a = np.zeros(N + 1)
    b = np.zeros(N + 1)
    c = np.zeros(N + 1)
    F = np.zeros(N + 1)

    # Заполнение при i = 0
    x_half_1 = 1.0 + 0.5 * h
    a_1 = np.exp((x_half_1**3) / 3.0)
    exp_1_3 = np.exp(1.0 / 3.0)

    c[0] = a_1 / h + 0.5 * h * exp_1_3
    b[0] = a_1 / h
    F[0] = exp_1_3 * (2.0 - 1.5 * h)

    # Заполнение при i = 1, ..., N - 1
    h2 = h**2
    for i in range(1, N):
        x_minus_half = x[i] - 0.5 * h
        x_plus_half = x[i] + 0.5 * h

        exp_minus = np.exp((x_minus_half**3) / 3.0)
        exp_plus = np.exp((x_plus_half**3) / 3.0)
        exp_xi = np.exp((x[i] ** 3) / 3.0)

        a[i] = exp_minus / h2
        b[i] = exp_plus / h2
        c[i] = (exp_minus + exp_plus) / h2 + x[i] * exp_xi
        F[i] = exp_xi * (3.0 * (x[i] ** 3) - 6.0) / (x[i] ** 4)

    # Заполнение при i = N
    x_half_N = 2.0 - 0.5 * h
    a_N = np.exp((x_half_N**3) / 3.0)
    exp_8_3 = np.exp(8.0 / 3.0)

    a[N] = a_N / h
    c[N] = a_N / h + exp_8_3 * (2.0 + h)
    F[N] = exp_8_3 * (0.25 + (9.0 / 16.0) * h)

    # Прямая прогонка
    alpha = np.zeros(N + 1)
    beta = np.zeros(N + 1)

    alpha[1] = b[0] / c[0]
    beta[1] = F[0] / c[0]

    for i in range(1, N):
        denom = c[i] - a[i] * alpha[i]
        alpha[i + 1] = b[i] / denom
        beta[i + 1] = (F[i] + a[i] * beta[i]) / denom

    # Обратная прогонка
    y = np.zeros(N + 1)
    y[N] = (F[N] + a[N] * beta[N]) / (c[N] - a[N] * alpha[N])

    for i in range(N - 1, -1, -1):
        y[i] = alpha[i + 1] * y[i + 1] + beta[i + 1]

    return x, y


h = 0.01
x, y = sweep_method(h)
u = u_exact(x)

# Сравнение с точным решением и погрешность в сеточной норме
error = np.max(np.abs(u - y))
print(f"Погрешность ||u - y||_wh (h = 0.01) = {error:.4e}")

# Графики
x_dots = np.linspace(1.0, 2.0, 652)
u_dots = u_exact(x_dots)

plt.figure(figsize=(9, 6))
plt.plot(x_dots, u_dots, "g-", label="Точное решение $u(x) = 1/x^2$")
plt.plot(x, y, "rp", markersize=6, alpha=0.5, label="Численное решение $y$")
plt.title("Метод баланса")
plt.xlabel("x")
plt.ylabel("u(x), y")
plt.legend()
plt.grid(True)
plt.show()