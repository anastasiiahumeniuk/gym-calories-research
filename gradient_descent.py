import time
import numpy as np


def predict(X: np.ndarray, a: np.ndarray) -> np.ndarray:
    return X @ a


def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean((y_pred - y_true) ** 2))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mse(y_true, y_pred)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_pred - y_true)))


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)

    if ss_tot == 0:
        return 0.0

    return float(1 - ss_res / ss_tot)


def gradient_descent(
    X_train: np.ndarray,
    y_train: np.ndarray,
    lr: float = 0.01,
    eps: float = 1e-6,
    max_iter: int = 10000,
    regularization: str = "none",
    mu: float = 0.0
) -> tuple[np.ndarray, int, float, list[float]]:
    n = X_train.shape[0]
    k_plus_1 = X_train.shape[1]

    a = np.zeros(k_plus_1)
    mse_history = []

    start_time = time.time()

    for iteration in range(1, max_iter + 1):
        y_pred = X_train @ a
        errors = y_pred - y_train

        mse_history.append(mse(y_train, y_pred))

        gradient = (2 / n) * (X_train.T @ errors)

        if regularization == "l1":
            reg_term = mu * np.sign(a)
            reg_term[0] = 0.0
            gradient = gradient + reg_term

        elif regularization == "l2":
            reg_term = 2 * mu * a
            reg_term[0] = 0.0
            gradient = gradient + reg_term

        elif regularization != "none":
            raise ValueError("regularization must be 'none', 'l1', or 'l2'.")

        a_new = a - lr * gradient

        if np.linalg.norm(a_new - a) < eps:
            a = a_new
            end_time = time.time()
            return a, iteration, end_time - start_time, mse_history

        a = a_new

    end_time = time.time()
    return a, max_iter, end_time - start_time, mse_history


def print_results(
    label: str,
    a: np.ndarray,
    iterations: int,
    exec_time: float,
    mse_history: list[float],
    y_test: np.ndarray,
    X_test: np.ndarray,
    lr: float,
    eps: float,
    max_iter: int,
    mu: float | None = None
) -> dict:
    y_test_pred = predict(X_test, a)

    test_mse = mse(y_test, y_test_pred)
    test_rmse = rmse(y_test, y_test_pred)
    test_mae = mae(y_test, y_test_pred)
    test_r2 = r2_score(y_test, y_test_pred)

    print("=" * 60)
    print(f"   {label}")
    print("=" * 60)
    print(f"Learning rate beta     : {lr}")
    print(f"Точність eps           : {eps}")
    print(f"Максимум ітерацій      : {max_iter}")

    if mu is not None:
        print(f"Параметр регуляр. mu   : {mu}")

    print(f"Виконано ітерацій      : {iterations}")
    print(f"Час виконання          : {exec_time * 1000:.4f} мс")
    print("-" * 60)
    print(f"Train MSE на початку   : {mse_history[0]:.4f}")
    print(f"Train MSE в кінці      : {mse_history[-1]:.4f}")
    print("-" * 60)
    print(f"Test MSE               : {test_mse:.4f}")
    print(f"Test RMSE              : {test_rmse:.4f}")
    print(f"Test MAE               : {test_mae:.4f}")
    print(f"Test R2                : {test_r2:.4f}")
    print("=" * 60)

    print("\nКоефіцієнти моделі:")
    feature_names = ["a0"] + [f"a{i}" for i in range(1, len(a))]

    for name, coef in zip(feature_names, a):
        print(f"{name:>4} : {coef:>12.6f}")

    print()

    return {
        "label": label,
        "mu": mu,
        "iterations": iterations,
        "time_ms": exec_time * 1000,
        "train_mse": mse_history[-1],
        "test_mse": test_mse,
        "test_rmse": test_rmse,
        "test_mae": test_mae,
        "test_r2": test_r2
    }


if __name__ == "__main__":
    X_train = np.load("data/X_train.npy")
    X_test = np.load("data/X_test.npy")
    y_train = np.load("data/y_train.npy")
    y_test = np.load("data/y_test.npy")

    LR = 0.01
    EPS = 1e-6
    MAX_ITER = 10000
    MU_VALUES = [0.1, 0.5, 0.05, 0.01]

    results = []

    a, iters, t, hist = gradient_descent(
        X_train,
        y_train,
        lr=LR,
        eps=EPS,
        max_iter=MAX_ITER,
        regularization="none",
        mu=0.0
    )

    results.append(
        print_results(
            "ГРАДІЄНТНИЙ СПУСК (без регуляризації)",
            a,
            iters,
            t,
            hist,
            y_test,
            X_test,
            LR,
            EPS,
            MAX_ITER
        )
    )

    np.save("data/gd_coefficients.npy", a)
    np.save("data/gd_mse_history.npy", np.array(hist))

    for mu in MU_VALUES:
        a_l1, iters_l1, t_l1, hist_l1 = gradient_descent(
            X_train,
            y_train,
            lr=LR,
            eps=EPS,
            max_iter=MAX_ITER,
            regularization="l1",
            mu=mu
        )

        results.append(
            print_results(
                "ГРАДІЄНТНИЙ СПУСК + L1 (Lasso)",
                a_l1,
                iters_l1,
                t_l1,
                hist_l1,
                y_test,
                X_test,
                LR,
                EPS,
                MAX_ITER,
                mu
            )
        )

        np.save(f"data/gd_l1_mu_{str(mu).replace('.', '_')}_coefficients.npy", a_l1)
        np.save(f"data/gd_l1_mu_{str(mu).replace('.', '_')}_mse_history.npy", np.array(hist_l1))

        a_l2, iters_l2, t_l2, hist_l2 = gradient_descent(
            X_train,
            y_train,
            lr=LR,
            eps=EPS,
            max_iter=MAX_ITER,
            regularization="l2",
            mu=mu
        )

        results.append(
            print_results(
                "ГРАДІЄНТНИЙ СПУСК + L2 (Ridge)",
                a_l2,
                iters_l2,
                t_l2,
                hist_l2,
                y_test,
                X_test,
                LR,
                EPS,
                MAX_ITER,
                mu
            )
        )

        np.save(f"data/gd_l2_mu_{str(mu).replace('.', '_')}_coefficients.npy", a_l2)
        np.save(f"data/gd_l2_mu_{str(mu).replace('.', '_')}_mse_history.npy", np.array(hist_l2))

    print("=" * 100)
    print("ЗВЕДЕНА ТАБЛИЦЯ РЕЗУЛЬТАТІВ")
    print("=" * 100)
    print(
        f"{'Метод':<35}"
        f"{'mu':>8}"
        f"{'Ітерацій':>12}"
        f"{'Час, мс':>12}"
        f"{'Train MSE':>14}"
        f"{'Test MSE':>14}"
        f"{'Test RMSE':>14}"
        f"{'Test MAE':>12}"
        f"{'Test R2':>10}"
    )

    for row in results:
        mu_value = "—" if row["mu"] is None else f"{row['mu']:.2f}".rstrip("0").rstrip(".")

        print(
            f"{row['label']:<35}"
            f"{mu_value:>8}"
            f"{row['iterations']:>12}"
            f"{row['time_ms']:>12.2f}"
            f"{row['train_mse']:>14.2f}"
            f"{row['test_mse']:>14.2f}"
            f"{row['test_rmse']:>14.2f}"
            f"{row['test_mae']:>12.2f}"
            f"{row['test_r2']:>10.4f}"
        )

    print("=" * 100)