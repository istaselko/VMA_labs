import matplotlib.pyplot as plt
import numpy as np


def u_exact(x, t):
    return (x**2 + 1.0) / (t + 1.0)


def f_func(x, t):
    return -(x**2 + 1.0) / ((t + 1.0) ** 2) - 2.0 / (t + 1.0)


def u0_func(x):
    return x**2 + 1.0


def mu0_func(t):
    return 1.0 / (t + 1.0)


def mu1_func(t):
    return 2.0 / (t + 1.0)


# Явная схема (sigma = 0)
def solve_explicit(h, tau):
    N = int(round(1.0 / h))
    N1 = int(round(1.0 / tau))
    gamma = tau / (h**2)

    x = np.array([k * h for k in range(N + 1)])
    t = np.array([j * tau for j in range(N1 + 1)])
    y = np.zeros((N1 + 1, N + 1))

    y[0, :] = u0_func(x)

    for j in range(N1):
        y[j + 1, 0] = mu0_func(t[j + 1])
        for k in range(1, N):
            phi = f_func(x[k], t[j])
            y[j + 1, k] = (
                y[j, k]
                + gamma * (y[j, k + 1] - 2.0 * y[j, k] + y[j, k - 1])
                + tau * phi
            )
        y[j + 1, N] = mu1_func(t[j + 1])

    return x, t, y


# Неявная схема (sigma = 1) и схема Кранка-Николсон (sigma = 0.5)
def solve_implicit_weighted(h, tau, sigma):
    N = int(round(1.0 / h))
    N1 = int(round(1.0 / tau))
    gamma = tau / (h**2)

    x = np.array([k * h for k in range(N + 1)])
    t = np.array([j * tau for j in range(N1 + 1)])
    y = np.zeros((N1 + 1, N + 1))

    y[0, :] = u0_func(x)

    a = np.zeros(N + 1)
    b = np.zeros(N + 1)
    c = np.zeros(N + 1)
    F = np.zeros(N + 1)

    for j in range(N1):
        c[0] = 1.0
        b[0] = 0.0
        F[0] = mu0_func(t[j + 1])

        for k in range(1, N):
            t_phi = t[j] + 0.5 * tau if sigma == 0.5 else t[j]
            phi = f_func(x[k], t_phi)

            a[k] = sigma * gamma
            b[k] = sigma * gamma
            c[k] = 1.0 + 2.0 * sigma * gamma
            F[k] = (
                y[j, k]
                + (1.0 - sigma) * gamma * (y[j, k + 1] - 2.0 * y[j, k] + y[j, k - 1])
                + tau * phi
            )

        a[N] = 0.0
        c[N] = 1.0
        F[N] = mu1_func(t[j + 1])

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
    j_max = np.unravel_index(np.argmax(diff), diff.shape)[0]
    return max_err, j_max


# Расчеты для 4 случаев из задания
h = 0.1
tau_big = 0.1
tau_small = (h**2) / 2.0

x1, t1, y_exp_unstable = solve_explicit(h, tau_big)
x2, t2, y_exp_stable = solve_explicit(h, tau_small)
x3, t3, y_imp = solve_implicit_weighted(h, tau_big, sigma=1.0)
x4, t4, y_cn = solve_implicit_weighted(h, tau_big, sigma=0.5)

err_exp_un, j_un = calc_error(x1, t1, y_exp_unstable)
err_exp_st, j_st = calc_error(x2, t2, y_exp_stable)
err_imp, _ = calc_error(x3, t3, y_imp)
err_cn, _ = calc_error(x4, t4, y_cn)

# Поясняющий вывод результатов
print("Результаты\n")

print(
    f"1. Явная схема (sigma = 0) при h = {h}, tau = {tau_big} (gamma = {tau_big/h**2:.1f} > 0.5):"
)
print(
    f"   Макс. погрешность = {err_exp_un:.6e} (на слое t = {t1[j_un]:.2f}) - не устойчива\n"
)

print(
    f"2. Явная схема (sigma = 0) при h = {h}, tau = h^2/2 = {tau_small} (gamma = {tau_small/h**2:.1f} <= 0.5):"
)
print(
    f"   Макс. погрешность = {err_exp_st:.6e} (порядок O(tau + h^2)) - устойчива\n"
)

print(f"3. Чисто неявная схема (sigma = 1) при h = {h}, tau = {tau_big}:")
print(
    f"   Макс. погрешность = {err_imp:.6e} (порядок O(tau + h^2)) - устойчива\n"
)

print(f"4. Схема Кранка-Николсон (sigma = 0.5) при h = {h}, tau = {tau_big}:")
print(
    f"   Макс. погрешность = {err_cn:.6e} (порядок O(tau^2 + h^2)) - устойчива"
)

# Графики
x_dense = np.linspace(0.0, 1.0, 200)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

# График 1: Неустойчивая явная схема на слое с макс. погрешностью
ax1.plot(
    x_dense,
    u_exact(x_dense, t1[j_un]),
    "b-",
    label=f"Точное решение (t={t1[j_un]:.1f})",
)
ax1.plot(
    x1,
    y_exp_unstable[j_un, :],
    "r--o",
    markersize=4,
    label="Явная схема (tau=0.1, неуст.)",
)
ax1.set_title(f"Неустойчивость явной схемы на слое t = {t1[j_un]:.1f}")
ax1.set_xlabel("x")
ax1.set_ylabel("u(x,t), y")
ax1.legend()
ax1.grid(True)

# График 2: Устойчивые схемы на последнем слое t = 1.0
ax2.plot(x_dense, u_exact(x_dense, 1.0), "b-", linewidth=2, label="Точное решение")
ax2.plot(
    x2, y_exp_stable[-1, :], "go", markersize=6, label="Явная (tau=0.005)"
)
ax2.plot(
    x3, y_imp[-1, :], "m^", markersize=5, label="Чисто неявная (tau=0.1)"
)
ax2.plot(
    x4, y_cn[-1, :], "r*", markersize=6, label="Кранка-Николсон (tau=0.1)"
)
ax2.set_title("Сравнение устойчивых схем при t = 1.0")
ax2.set_xlabel("x")
ax2.set_ylabel("u(x,t), y")
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.show()