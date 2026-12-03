import os
import numpy as np
import pandas as pd
import pickle
import shap
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

matplotlib.rcParams['figure.max_open_warning'] = 50

PROJECT_ROOT = Path(__file__).parent.resolve()
DATA_PATH = PROJECT_ROOT / "Xp7d_KRFP_selected.csv"
OUTPUT_DIR = PROJECT_ROOT / "plot_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
TEST_SIZE = 0.2

df = pd.read_csv(DATA_PATH)
if "Xp-7d" not in df.columns:
    raise ValueError("Target column Xp-7d not found")

y = df["Xp-7d"].values.astype(np.float32)
drop_cols = ("Molecule", "smiles", "Xp-7d")
feature_cols = [c for c in df.columns if c not in drop_cols]
X = df[feature_cols].values.astype(np.float32)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, shuffle=True
)

model = RandomForestRegressor(random_state=RANDOM_SEED)
model.fit(X_train, y_train)

y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

pred_train_df = pd.DataFrame({
    "y_true_train": y_train, "y_pred_train": y_train_pred,
}).assign(split="train")
pred_test_df = pd.DataFrame({
    "y_true_test": y_test, "y_pred_test": y_test_pred,
}).assign(split="test")
pd.concat([pred_train_df, pred_test_df], ignore_index=True).to_csv(
    OUTPUT_DIR / "rf_predictions.csv", index=False
)

#  Pearson 相关热图
corr_df = df[feature_cols + ["Xp-7d"]].copy()
corr_matrix = corr_df.corr(method="pearson")

plt.figure(
    figsize=(20, 20)          # 【热图整体画布尺寸】(宽,高)
)
ax_heat = sns.heatmap(
    corr_matrix, annot=True, fmt=".2f", cmap="coolwarm",
    vmin=-1, vmax=1, square=True, linewidths=0.5,
    cbar_kws={"shrink": 0.75},
    annot_kws={"size": 20}    # 【热图每个格子内的数字字号】
)
plt.title(
    "Pearson Correlation Matrix",
    fontsize=35               # 【热图标题字号】
)
plt.xticks(
    fontsize=25,              # 【热图 X 轴刻度(特征名)字号】
    rotation=90
)
plt.yticks(
    fontsize=25               # 【热图 Y 轴刻度(特征名)字号】
)

# ---- 右侧颜色条（色标 -1.0 ~ 1.0 的数值刻度）的字号 ----
cbar_heat = ax_heat.collections[0].colorbar
cbar_heat.ax.tick_params(
    labelsize=20              # 【热图右侧颜色条数值刻度字号】
)
cbar_heat.ax.set_ylabel(
    cbar_heat.ax.get_ylabel(),
    fontsize=20               # 【热图右侧颜色条标题字号】(默认无标题，可留作备用)
)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "pearson_corr_matrix.png", dpi=300, bbox_inches="tight")
plt.close()

corr_matrix.to_csv(OUTPUT_DIR / "pearson_corr_matrix.csv")

# SHAP summary (beeswarm)
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_train)

shap.summary_plot(
    shap_values, X_train, feature_names=feature_cols, show=False,
    plot_size=(14, 18)        # 【SHAP summary 画布尺寸】(宽,高)
)
ax_sum = plt.gca()
ax_sum.tick_params(
    labelsize=27              # 【SHAP summary 底部 SHAP value 刻度 + 右侧特征名刻度字号】
)
ax_sum.set_xlabel(
    "SHAP value",
    fontsize=22               # 【SHAP summary X 轴标签 "SHAP value" 字号】
)
ax_sum.set_title(
    "SHAP summary plot",
    fontsize=30               # 【SHAP summary 标题字号】
)

# ---- 右侧颜色条（Feature value: Low / High 及其数值刻度）的字号 ----
for a in plt.gcf().axes:
    if a is ax_sum:
        continue
    a.tick_params(
        labelsize=20          # 【SHAP summary 右侧颜色条数值刻度 + "Low"/"High" 字号】
    )
    a.set_ylabel(
        a.get_ylabel(),
        fontsize=20           # 【SHAP summary 右侧颜色条标题 "Feature value" 字号】
    )
    for lbl in a.get_yticklabels():
        lbl.set_fontsize(20)  # 【SHAP summary 右侧颜色条 "Low"/"High" 字号（兜底）】

plt.subplots_adjust(left=0.30, right=0.95, top=0.95, bottom=0.05)
plt.savefig(OUTPUT_DIR / "shap_summary.png", dpi=450, bbox_inches="tight")
plt.close()

# SHAP bar (mean|SHAP|)
mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
sorted_idx = np.argsort(mean_abs_shap)[::-1]

plt.figure(
    figsize=(12, 8)           # 【SHAP bar 画布尺寸】(宽,高)
)
plt.barh(
    range(len(sorted_idx)),
    mean_abs_shap[sorted_idx],
    color="steelblue"
)
plt.yticks(
    range(len(sorted_idx)),
    [feature_cols[i] for i in sorted_idx],
    fontsize=16               # 【SHAP bar Y 轴特征名字号】
)
plt.xticks(
    fontsize=16               # 【SHAP bar X 轴刻度(mean(|SHAP|) 数值)字号】
)
plt.xlabel(
    "mean(|SHAP|)",
    fontsize=20               # 【SHAP bar X 轴标签 "mean(|SHAP|)" 字号】
)
plt.title(
    "Feature Importances (RF, Xp-7d)",
    fontsize=22               # 【SHAP bar 标题字号】
)
plt.gca().invert_yaxis()
plt.subplots_adjust(left=0.30, right=0.95, top=0.95, bottom=0.10)
plt.savefig(OUTPUT_DIR / "shap_bar.png", dpi=450, bbox_inches="tight")
plt.close()

shap_df = pd.DataFrame(shap_values, columns=[f"SHAP_{c}" for c in feature_cols])
shap_df.to_csv(OUTPUT_DIR / "shap_values.csv", index=False)

with open(OUTPUT_DIR / "rf_model.pkl", "wb") as f:
    pickle.dump(model, f)

fi_df = pd.DataFrame({
    "feature": [feature_cols[i] for i in sorted_idx],
    "mean_abs_shap": mean_abs_shap[sorted_idx],
    "rf_importances": model.feature_importances_[sorted_idx],
})
fi_df.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)

plt.close("all")
print(f"Done. All results saved to: {OUTPUT_DIR}")