import matplotlib.pyplot as plt
import numpy as np


def u_exact(x):
    return 1.0 / (x**2)


def sweep_method(h):
    N = int(round(1.0 / h))
    x = np.array([1.0 + i * h for i in range(N + 1)])

    # Одномерных массива коэффициентов
    a = np.zeros(N + 1)
    b = np.zeros(N + 1)
    c = np.zeros(N + 1)
    F = np.zeros(N + 1)

    # Заполнение при i = 0
    c[0] = 1.0 / h + h / 2.0
    b[0] = 1.0 / h
    F[0] = 2.0 - 5.0 * h / 2.0

    # Заполнение при i = 1, ..., N-1
    for i in range(1, N):
        a[i] = (x[i] ** 2) / (2.0 * h) - 1.0 / (h**2)
        c[i] = -2.0 / (h**2) - x[i]
        b[i] = -1.0 / (h**2) - (x[i] ** 2) / (2.0 * h)
        F[i] = (6.0 - 3.0 * (x[i] ** 3)) / (x[i] ** 4)

    # Заполнение при i = N
    a[N] = 1.0 / h
    c[N] = 1.0 / h + 2.0 + 5.0 * h
    F[N] = 1.0 / 4.0 + 17.0 * h / 16.0

    # Прямая прогонка
    alpha = np.zeros(N + 1)
    beta = np.zeros(N + 2)

    alpha[1] = b[0] / c[0]
    beta[1] = F[0] / c[0]

    for i in range(1, N):
        denom = c[i] - a[i] * alpha[i]
        alpha[i + 1] = b[i] / denom
        beta[i + 1] = (F[i] + a[i] * beta[i]) / denom

    beta[N + 1] = (F[N] + a[N] * beta[N]) / (c[N] - a[N] * alpha[N])

    # Обратная прогонка
    y = np.zeros(N + 1)
    y[N] = beta[N + 1]

    for i in range(N - 1, -1, -1):
        y[i] = alpha[i + 1] * y[i + 1] + beta[i + 1]

    return x, y


# Метод прогонки
h = 0.01
h2 = 0.02

x_2h, y_2h = sweep_method(h2)
x_h, y_h = sweep_method(h)

# Сравнение с точным решением и вычисление погрешности
u_h = u_exact(x_h)
norm_error = np.max(np.abs(u_h - y_h))
print(f"Погрешность ||u - y^h||_wh = {norm_error:.6e}")

# Оценка погрешности
runge_error = (1.0 / 3.0) * np.max(np.abs(y_2h - y_h[::2]))
print(f"Оценка 1/3 * ||y^2h - y^h||_w2h = {runge_error:.6e}")

# Построение графиков
x_dense = np.linspace(1.0, 2.0, 652)
u_dense = u_exact(x_dense)

plt.figure(figsize=(9, 6))
plt.plot(x_dense, u_dense, "g-", label="Точное решение $u(x) = 1/x^2$")
plt.plot(x_h, y_h, "rp", markersize=6, alpha=0.5, label="Численное решение $y^h$ ($h=0.01$)")

plt.title("Сравнение точного и численного решений")
plt.xlabel("x")
plt.ylabel("u(x), y")
plt.legend()
plt.grid(True)
plt.show()