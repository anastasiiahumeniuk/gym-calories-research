import os
import numpy as np
import pandas as pd

DATA_PATH = "data/gym_members_exercise_tracking_preprocessed.csv"
TARGET = "Calories_Burned"
SEED = 42

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Файл не знайдено: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)

feature_cols = [c for c in df.columns if c != TARGET]

X_raw = df[feature_cols].to_numpy(dtype=float)
y = df[TARGET].to_numpy(dtype=float)

n = X_raw.shape[0]

np.random.seed(SEED)
shuffled_idx = np.random.permutation(n)

split = int(np.floor(0.80 * n))

train_idx = shuffled_idx[:split]
test_idx = shuffled_idx[split:]

X_train_raw = X_raw[train_idx]
X_test_raw = X_raw[test_idx]
y_train = y[train_idx]
y_test = y[test_idx]

X_train = np.hstack([np.ones((X_train_raw.shape[0], 1)), X_train_raw])
X_test = np.hstack([np.ones((X_test_raw.shape[0], 1)), X_test_raw])

print("=" * 55)
print("   ПОДІЛ ДАТАСЕТУ НА НАВЧАЛЬНУ ТА ТЕСТОВУ ВИБІРКИ")
print("=" * 55)
print(f"Загальна кількість спостережень : {n}")
print(f"Кількість ознак (без bias)       : {len(feature_cols)}")
print(f"Кількість стовпців X (з bias a0) : {X_train.shape[1]}")
print("-" * 55)
print(f"Train : {X_train.shape[0]} рядків  ({X_train.shape[0]/n*100:.1f}%)")
print(f"  X_train shape : {X_train.shape}")
print(f"  y_train shape : {y_train.shape}")
print("-" * 55)
print(f"Test  : {X_test.shape[0]} рядків  ({X_test.shape[0]/n*100:.1f}%)")
print(f"  X_test  shape : {X_test.shape}")
print(f"  y_test  shape : {y_test.shape}")
print("=" * 55)
print(f"\nПерший стовпець X_train (ones для a0): {np.unique(X_train[:, 0])}")

np.save("data/X_train.npy", X_train)
np.save("data/X_test.npy", X_test)
np.save("data/y_train.npy", y_train)
np.save("data/y_test.npy", y_test)

print("\nЗбережено: X_train, X_test, y_train, y_test у data/")