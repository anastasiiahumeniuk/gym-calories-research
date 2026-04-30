import argparse
import os

import numpy as np
import pandas as pd


DEFAULT_DATA_PATH = "data/gym_members_exercise_tracking.csv"
DEFAULT_OUTPUT_PATH = "data/gym_members_exercise_tracking_cleaned.csv"
DEFAULT_TARGET_COLUMN = "Calories_Burned"
DEFAULT_MISSING_STRATEGY = "median"
DEFAULT_NORMALIZATION_METHOD = "none"


def fill_missing_with_median(df: pd.DataFrame) -> pd.DataFrame:
    df_filled = df.copy()
    numeric_cols = df_filled.select_dtypes(include=[np.number]).columns

    for col in numeric_cols:
        values = df_filled[col].to_numpy(dtype=float)
        median_value = np.nanmedian(values)
        df_filled[col] = df_filled[col].fillna(median_value)

    return df_filled


def encode_categorical_columns(df: pd.DataFrame) -> pd.DataFrame:
    df_encoded = df.copy()

    if "Gender" in df_encoded.columns:
        df_encoded["Gender"] = (df_encoded["Gender"] == "Male").astype(int)

    if "Workout_Type" in df_encoded.columns:
        df_encoded = pd.get_dummies(df_encoded, columns=["Workout_Type"], drop_first=True)

    bool_cols = df_encoded.select_dtypes(include=["bool"]).columns
    df_encoded[bool_cols] = df_encoded[bool_cols].astype(int)

    return df_encoded


def remove_outliers_iqr(df: pd.DataFrame, excluded_cols: list[str]) -> pd.DataFrame:
    df_filtered = df.copy()
    numeric_cols = df_filtered.select_dtypes(include=[np.number]).columns
    numeric_cols = [col for col in numeric_cols if col not in excluded_cols]

    mask = pd.Series(True, index=df_filtered.index)

    for col in numeric_cols:
        values = df_filtered[col].to_numpy(dtype=float)
        q1 = np.percentile(values, 25)
        q3 = np.percentile(values, 75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        mask &= df_filtered[col].between(lower_bound, upper_bound)

    return df_filtered.loc[mask].reset_index(drop=True)


def normalize_numeric_features(
    df: pd.DataFrame,
    target_col: str,
    method: str = "zscore",
) -> pd.DataFrame:
    df_normalized = df.copy()
    numeric_cols = df_normalized.select_dtypes(include=[np.number]).columns

    binary_cols = [
        col for col in numeric_cols
        if df_normalized[col].dropna().isin([0, 1]).all()
    ]
    excluded_cols = [target_col] + binary_cols
    feature_cols = [col for col in numeric_cols if col not in excluded_cols]

    for col in feature_cols:
        values = df_normalized[col].to_numpy(dtype=float)

        if method == "minmax":
            min_value = np.min(values)
            max_value = np.max(values)
            if max_value == min_value:
                df_normalized[col] = 0.0
            else:
                df_normalized[col] = (values - min_value) / (max_value - min_value)
        elif method == "zscore":
            mean_value = np.mean(values)
            std_value = np.std(values)
            if std_value == 0:
                df_normalized[col] = 0.0
            else:
                df_normalized[col] = (values - mean_value) / std_value
        else:
            raise ValueError("NORMALIZATION_METHOD must be 'none', 'minmax' or 'zscore'.")

    return df_normalized


def preprocess(
    data_path: str,
    output_path: str,
    target_column: str,
    missing_strategy: str,
    normalization_method: str,
) -> None:
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Файл не знайдено: {data_path}")

    df = pd.read_csv(data_path)

    rows_before = len(df)
    missing_before = int(df.isna().sum().sum())

    print("=" * 65)
    print("ПОПЕРЕДНЯ ОБРОБКА DATASETU GYM MEMBERS EXERCISE TRACKING")
    print("=" * 65)
    print(f"Кількість рядків до обробки: {rows_before}")
    print(f"Кількість пропущених значень до обробки: {missing_before}")

    if missing_strategy == "drop":
        df_processed = df.dropna().reset_index(drop=True)
        rows_dropped_after_median = 0
    elif missing_strategy == "median":
        df_processed = fill_missing_with_median(df)
        rows_before_drop_remaining = len(df_processed)
        df_processed = df_processed.dropna().reset_index(drop=True)
        rows_dropped_after_median = rows_before_drop_remaining - len(df_processed)
    else:
        raise ValueError("MISSING_STRATEGY must be 'median' or 'drop'.")

    rows_after_missing = len(df_processed)
    missing_after_missing = int(df_processed.isna().sum().sum())

    print(f"\nПісля обробки пропусків рядків: {rows_after_missing}")
    print(f"Пропущених значень після обробки пропусків: {missing_after_missing}")
    if missing_strategy == "median":
        print(
            "У режимі 'median' числові пропуски заповнюються медіаною, "
            f"а рядки з рештою пропусків видаляються: {rows_dropped_after_median}"
        )

    df_processed = encode_categorical_columns(df_processed)

    binary_cols = [
        col for col in df_processed.select_dtypes(include=[np.number]).columns
        if df_processed[col].dropna().isin([0, 1]).all()
    ]

    excluded_outlier_cols = binary_cols + [target_column]
    df_processed = remove_outliers_iqr(df_processed, excluded_cols=excluded_outlier_cols)
    rows_after_outliers = len(df_processed)

    print(f"\nПісля кодування категоріальних ознак кількість колонок: {df_processed.shape[1]}")
    print(f"Після видалення викидів рядків: {rows_after_outliers}")
    print(f"Колонки, виключені з IQR-фільтрації: {', '.join(excluded_outlier_cols)}")

    if normalization_method != "none":
        df_processed = normalize_numeric_features(
            df_processed,
            target_col=target_column,
            method=normalization_method,
        )
        print(f"Нормалізацію застосовано методом: {normalization_method}")
    else:
        print("Нормалізацію не застосовано.")

    rows_final = len(df_processed)
    missing_final = int(df_processed.isna().sum().sum())

    print(f"\nФінальна кількість рядків: {rows_final}")
    print(f"Фінальна кількість колонок: {df_processed.shape[1]}")
    print(f"Пропущених значень після всіх етапів: {missing_final}")

    if missing_final == 0:
        print("Перевірка пройдена: пропущених значень немає.")
    else:
        print("Увага: після обробки залишилися пропущені значення.")

    print("\nФінальні колонки:")
    for i, col in enumerate(df_processed.columns, 1):
        print(f"{i:>2}. {col}")

    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    df_processed.to_csv(output_path, index=False)
    print(f"\nПідготовлений датасет збережено у: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Попередня обробка датасету Gym Members")
    parser.add_argument("--data", default=DEFAULT_DATA_PATH, help="Шлях до вхідного CSV")
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH, help="Шлях до вихідного CSV")
    parser.add_argument("--target", default=DEFAULT_TARGET_COLUMN, help="Назва цільової колонки")
    parser.add_argument(
        "--missing",
        default=DEFAULT_MISSING_STRATEGY,
        choices=["median", "drop"],
        help="Стратегія обробки пропусків",
    )
    parser.add_argument(
        "--norm",
        default=DEFAULT_NORMALIZATION_METHOD,
        choices=["none", "zscore", "minmax"],
        help="Метод нормалізації",
    )
    args = parser.parse_args()

    preprocess(
        data_path=args.data,
        output_path=args.output,
        target_column=args.target,
        missing_strategy=args.missing,
        normalization_method=args.norm,
    )
