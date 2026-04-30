import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

df = pd.read_csv("data/gym_members_exercise_tracking_cleaned.csv")

print("=" * 60)
print("       GYM MEMBERS EXERCISE DATASET — ОГЛЯД")
print("=" * 60)

print(f"\nРозмір датасету: {df.shape[0]} рядків x {df.shape[1]} стовпців")

print("\nНазви колонок:")
for i, col in enumerate(df.columns, 1):
    print(f"  {i:>2}. {col}")

print("\nТипи даних та пропуски:")
df.info()

print("\nБазова статистика (числові колонки):")
print(df.describe().round(2).to_string())

df_num = df.copy()
if 'Gender' in df_num.columns and not pd.api.types.is_numeric_dtype(df_num['Gender']):
    df_num['Gender'] = (df_num['Gender'] == 'Male').astype(int)

if 'Workout_Type' in df_num.columns:
    workout_dummies = pd.get_dummies(
        df_num['Workout_Type'],
        prefix='Workout_Type',
        drop_first=False
    ).astype(int)
    if 'Workout_Type_Yoga' in workout_dummies.columns:
        workout_dummies = workout_dummies.drop(columns=['Workout_Type_Yoga'])
    df_num = df_num.drop(columns=['Workout_Type'])
    df_num = pd.concat([df_num, workout_dummies], axis=1)

numeric_cols = df_num.select_dtypes(include=[np.number]).columns.tolist()
df_num = df_num[numeric_cols]

TARGET = 'Calories_Burned'
feature_cols = [c for c in numeric_cols if c != TARGET]


def pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    x = x.astype(float)
    y = y.astype(float)
    x_mean = np.mean(x)
    y_mean = np.mean(y)
    numerator = np.sum((x - x_mean) * (y - y_mean))
    denominator = np.sqrt(np.sum((x - x_mean) ** 2) * np.sum((y - y_mean) ** 2))
    if denominator == 0:
        return 0.0
    return numerator / denominator


all_cols = list(df_num.columns)
k = len(all_cols)
data_matrix = df_num.values.astype(float)

corr_matrix = np.zeros((k, k))
for i in range(k):
    for j in range(k):
        corr_matrix[i, j] = pearson_r(data_matrix[:, i], data_matrix[:, j])

print("\n\n" + "=" * 60)
print("   МАТРИЦЯ КОРЕЛЯЦІЇ (Пірсон, вручну через numpy)")
print("=" * 60)
short = [c[:10] for c in all_cols]
header = f"{'':>12}" + "".join(f"{s:>11}" for s in short)
print(header)
for i, row_name in enumerate(all_cols):
    row_vals = "".join(f"{corr_matrix[i, j]:>11.3f}" for j in range(k))
    print(f"{row_name[:12]:>12}{row_vals}")


fig, ax = plt.subplots(figsize=(13, 11))
fig.patch.set_facecolor('#0f1117')
ax.set_facecolor('#0f1117')

cmap = mcolors.LinearSegmentedColormap.from_list(
    'pearson_cmap',
    [(0.0, '#2166ac'),
     (0.25, '#74add1'),
     (0.5, '#f7f7f7'),
     (0.75, '#f4a582'),
     (1.0, '#d6604d')]
)

im = ax.imshow(corr_matrix, cmap=cmap, vmin=-1, vmax=1, aspect='auto')

ax.set_xticks(range(k))
ax.set_yticks(range(k))
ax.set_xticklabels(all_cols, rotation=45, ha='right', fontsize=9, color='white')
ax.set_yticklabels(all_cols, fontsize=9, color='white')

for i in range(k):
    for j in range(k):
        val = corr_matrix[i, j]
        text_color = 'black' if abs(val) < 0.4 else 'white'
        ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                fontsize=7.5, color=text_color, fontweight='bold')

cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.ax.yaxis.set_tick_params(color='white')
cbar.outline.set_edgecolor('white')
plt.setp(cbar.ax.yaxis.get_ticklabels(), color='white', fontsize=9)
cbar.set_label('Pearson r', color='white', fontsize=10)

ax.set_title('Матриця кореляції Пірсона\nGym Members Exercise Dataset',
             fontsize=14, fontweight='bold', color='white', pad=15)

for spine in ax.spines.values():
    spine.set_edgecolor('#444')

plt.tight_layout()
plt.savefig('correlation_heatmap.png', dpi=150,
            bbox_inches='tight', facecolor=fig.get_facecolor())
plt.close()
print("\nТеплову карту збережено: correlation_heatmap.png")


def interpret(r: float) -> str:
    a = abs(r)
    sign = "від'ємна" if r < 0 else "позитивна"
    if a >= 0.7:
        strength = "сильна"
    elif a >= 0.4:
        strength = "помірна"
    else:
        strength = "слабка"
    return f"{strength}, {sign}"


y_idx = all_cols.index(TARGET)

print("\n" + "=" * 65)
print(f"   КОРЕЛЯЦІЯ ОЗНАК З ЦІЛЬОВОЮ ЗМІННОЮ: {TARGET}")
print("=" * 65)
print(f"{'Ознака':<35} {'r':>8}   {'Інтерпретація'}")
print("-" * 65)

correlations_with_y = []
for i, col in enumerate(all_cols):
    if col == TARGET:
        continue
    r = corr_matrix[i, y_idx]
    correlations_with_y.append((col, r))

correlations_with_y.sort(key=lambda x: abs(x[1]), reverse=True)

for col, r in correlations_with_y:
    interp = interpret(r)
    print(f"{col:<35} {r:>8.4f}   {interp}")

print("=" * 65)
print("\nАналіз завершено.")
