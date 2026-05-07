import time
import numpy as np


def predict(X: np.ndarray, a: np.ndarray) -> np.ndarray:
    return X @ a


def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean((y_pred - y_true) ** 2))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_pred - y_true)))


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)

    if ss_tot == 0:
        return 0.0

    return float(1 - ss_res / ss_tot)


def sgd(
    X_train: np.ndarray,
    y_train: np.ndarray,
    lr: float = 0.01,
    eps: float = 1e-6,
    max_iter: int = 10000
) -> tuple[np.ndarray, int, float, list[float]]:
    n = X_train.shape[0]
    k_plus_1 = X_train.shape[1]

    a = np.zeros(k_plus_1)
    mse_history = []

    start_time = time.time()

    for epoch in range(1, max_iter + 1):
        idx = np.random.permutation(n)
        a_old_epoch = a.copy()

        for i in idx:
            xi = X_train[i]
            yi = y_train[i]

            error = xi @ a - yi
            grad = 2 * xi * error

            a_new = a - lr * grad

            if np.linalg.norm(a_new - a) < eps:
                a = a_new
                y_train_pred = predict(X_train, a)
                mse_history.append(mse(y_train, y_train_pred))

                end_time = time.time()
                return a, epoch, end_time - start_time, mse_history

            a = a_new

        y_train_pred = predict(X_train, a)
        mse_history.append(mse(y_train, y_train_pred))

        if np.linalg.norm(a - a_old_epoch) < eps:
            end_time = time.time()
            return a, epoch, end_time - start_time, mse_history

    end_time = time.time()
    return a, max_iter, end_time - start_time, mse_history


if __name__ == "__main__":
    np.random.seed(42)

    X_train = np.load("data/X_train.npy")
    X_test = np.load("data/X_test.npy")
    y_train = np.load("data/y_train.npy")
    y_test = np.load("data/y_test.npy")

    lr = 0.001
    eps = 1e-6
    max_iter = 10000

    a, epochs, execution_time, mse_history = sgd(
        X_train=X_train,
        y_train=y_train,
        lr=lr,
        eps=eps,
        max_iter=max_iter
    )

    y_test_pred = predict(X_test, a)

    test_mse = mse(y_test, y_test_pred)
    test_mae = mae(y_test, y_test_pred)
    test_r2 = r2_score(y_test, y_test_pred)

    print("=" * 65)
    print("   СТОХАСТИЧНИЙ ГРАДІЄНТНИЙ СПУСК ДЛЯ ЛІНІЙНОЇ РЕГРЕСІЇ")
    print("=" * 65)
    print(f"Learning rate β        : {lr}")
    print(f"Точність eps           : {eps}")
    print(f"Максимум епох          : {max_iter}")
    print(f"Виконано епох          : {epochs}")
    print(f"Час виконання          : {execution_time * 1000:.4f} мс")
    print("-" * 65)
    print(f"Train MSE на початку   : {mse_history[0]:.4f}")
    print(f"Train MSE в кінці      : {mse_history[-1]:.4f}")
    print("-" * 65)
    print(f"Test MSE               : {test_mse:.4f}")
    print(f"Test MAE               : {test_mae:.4f}")
    print(f"Test R²                : {test_r2:.4f}")
    print("=" * 65)

    print("\nКоефіцієнти моделі:")
    feature_names = ["a0"] + [f"a{i}" for i in range(1, len(a))]

    for name, coef in zip(feature_names, a):
        print(f"{name:>4} : {coef:>12.6f}")

    np.save("data/sgd_coefficients.npy", a)
    np.save("data/sgd_mse_history.npy", np.array(mse_history))

    print("\nЗбережено:")
    print("data/sgd_coefficients.npy")
    print("data/sgd_mse_history.npy")