import matplotlib.pyplot as plt
import numpy as np


def u_exact(x, t):
    return np.exp(-t) * np.cos(x + t)


def f_func(x, t):
    return np.exp(-t) * (2.0 * np.sin(x + t) + np.cos(x + t))


def u0_func(x):
    return np.cos(x)


def u1_tilde_func(x, tau):
    return -np.cos(x) - np.sin(x) + tau * np.sin(x)


def mu0_func(t):
    return np.exp(-t) * np.cos(t)


def mu1_func(t):
    return -np.exp(-t) * np.sin(t + 1.0)


# Неявная 9-точечная разностная схема (sigma = 1) порядка O(tau^2 + h^2)
def solve_wave_implicit(h, tau):
    N = int(round(1.0 / h))
    N1 = int(round(1.0 / tau))
    gamma = (tau / h) ** 2

    x = np.array([k * h for k in range(N + 1)])
    t = np.array([j * tau for j in range(N1 + 1)])
    y = np.zeros((N1 + 1, N + 1))

    # Нулевой слой (j = 0)
    y[0, :] = u0_func(x)

    # Первый слой (j = 1)
    y[1, 0] = mu0_func(t[1])
    for k in range(1, N + 1):
        y[1, k] = y[0, k] + tau * u1_tilde_func(x[k], tau)

    a = np.zeros(N + 1)
    b = np.zeros(N + 1)
    c = np.zeros(N + 1)
    F = np.zeros(N + 1)

    # Переход на слой j + 1 для j = 1, ..., N1 - 1
    for j in range(1, N1):
        # Левая граница (k = 0)
        c[0] = 1.0
        b[0] = 0.0
        F[0] = mu0_func(t[j + 1])

        # Внутренние узлы (k = 1, ..., N - 1)
        for k in range(1, N):
            a[k] = gamma
            b[k] = gamma
            c[k] = 1.0 + 2.0 * gamma
            F[k] = (
                2.0 * y[j, k]
                - y[j - 1, k]
                - gamma * (y[j, k + 1] - 2.0 * y[j, k] + y[j, k - 1])
                + gamma * (y[j - 1, k + 1] - 2.0 * y[j - 1, k] + y[j - 1, k - 1])
                + (tau**2) * f_func(x[k], t[j])
            )

        # Правая граница (k = N)
        a[N] = 1.0 / h
        c[N] = 1.0 / h + h / (2.0 * (tau**2))
        F[N] = mu1_func(t[j + 1]) + (h / 2.0) * (
            (2.0 * y[j, N] - y[j - 1, N]) / (tau**2) + f_func(1.0, t[j + 1])
        )

        # Прямая прогонка
        alpha = np.zeros(N + 1)
        beta = np.zeros(N + 1)

        alpha[1] = b[0] / c[0]
        beta[1] = F[0] / c[0]

        for k in range(1, N):
            denom = c[k] - a[k] * alpha[k]
            alpha[k + 1] = b[k] / denom
            beta[k + 1] = (F[k] + a[k] * beta[k]) / denom

        # Обратная прогонка
        y[j + 1, N] = (F[N] + a[N] * beta[N]) / (c[N] - a[N] * alpha[N])
        for k in range(N - 1, -1, -1):
            y[j + 1, k] = alpha[k + 1] * y[j + 1, k + 1] + beta[k + 1]

    return x, t, y


def calc_error(x, t, y):
    X, T = np.meshgrid(x, t)
    U = u_exact(X, T)
    diff = np.abs(y - U)
    max_err = np.max(diff)
    j_max, i_max = np.unravel_index(np.argmax(diff), diff.shape)
    return max_err, i_max, j_max, diff


# Расчет для tau = h = 0.1
h = 0.1
tau = 0.1

x, t, y = solve_wave_implicit(h, tau)
max_err, i_max, j_max, diff = calc_error(x, t, y)

print(f"Неявная 9-точечная схема (sigma = 1) при h = {h}, tau = {tau}:")
print(
    f"max |y_i^j - u(x_i, t_j)| = {max_err:.6e} "
    f"(в узле x_{i_max} = {x[i_max]:.1f}, t_{j_max} = {t[j_max]:.1f})"
)

# Графики
x_dense = np.linspace(0.0, 1.0, 200)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

# График 1: Сравнение точного и численного решений на нескольких временных слоях
for j_plot, color in [(0, "g"), (len(t) // 2, "m"), (len(t) - 1, "b")]:
    tj = t[j_plot]
    ax1.plot(
        x_dense,
        u_exact(x_dense, tj),
        f"{color}-",
        linewidth=1.8,
        label=f"Точное (t={tj:.1f})",
    )
    ax1.plot(
        x,
        y[j_plot, :],
        f"{color}o",
        markersize=5,
        label=f"Численное (t={tj:.1f})",
    )

ax1.set_title("Сравнение точного и численного решений")
ax1.set_xlabel("x")
ax1.set_ylabel("u(x,t), y")
ax1.legend()
ax1.grid(True)

# График 2: Максимальная погрешность на каждом временном слое
layer_err = np.max(diff, axis=1)
ax2.plot(t, layer_err, "r-o", markersize=5, label=r"$\max_i |y_i^j - u(x_i, t_j)|$")
ax2.set_title("Погрешность по временным слоям")
ax2.set_xlabel("t")
ax2.set_ylabel("Погрешность")
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.show()
