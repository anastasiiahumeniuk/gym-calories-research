import time
import numpy as np


def fit_ols(X_train: np.ndarray, y_train: np.ndarray) -> np.ndarray:
    XtX = np.dot(np.transpose(X_train), X_train)
    Xty = np.dot(np.transpose(X_train), y_train)
    a   = np.dot(np.linalg.inv(XtX), Xty)
    return a


def predict(X: np.ndarray, a: np.ndarray) -> np.ndarray:
    return np.dot(X, a)


def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean((y_true - y_pred) ** 2))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1 - ss_res / ss_tot)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mse(y_true, y_pred)))


if __name__ == "__main__":
    X_train = np.load("data/X_train.npy")
    X_test  = np.load("data/X_test.npy")
    y_train = np.load("data/y_train.npy")
    y_test  = np.load("data/y_test.npy")

    t_start = time.time()
    a       = fit_ols(X_train, y_train)
    t_end   = time.time()

    y_pred = predict(X_test, a)

    print("=" * 50)
    print("   МНК — МЕТОД НАЙМЕНШИХ КВАДРАТІВ (OLS)")
    print("=" * 50)
    print(f"Час виконання      : {(t_end - t_start)*1000:.4f} мс")
    print(f"Кількість ітерацій : — (аналітичний розв'язок)")
    print("-" * 50)
    print(f"MSE  : {mse(y_test, y_pred):.4f}")
    print(f"RMSE : {rmse(y_test, y_pred):.4f}")
    print(f"MAE  : {mae(y_test, y_pred):.4f}")
    print(f"R²   : {r2(y_test, y_pred):.4f}")
    print("=" * 50)

    print("\nКоефіцієнти моделі (a0 — bias, далі a1..ak):")
    feature_names = ["bias"] + [f"x{i}" for i in range(1, len(a))]
    for name, coef in zip(feature_names, a):
        print(f"  {name:>6} : {coef:>12.4f}")