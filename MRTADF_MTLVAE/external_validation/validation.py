from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

plt.rcParams.update({
    "axes.unicode_minus": False,
    "font.size": 22,
    "axes.titlesize": 28,
    "axes.labelsize": 24,
    "legend.fontsize": 20,
    "xtick.labelsize": 20,
    "ytick.labelsize": 20,
})

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "external_validation.csv"
OUTPUT_DIR = BASE_DIR / "results"

VARIABLES = {
    "PLpeak": {
        "true_col": "PLpeak",
        "pred_col": "PLpeak_pred",
        "label": r"PLpeak",
        "unit": "nm",
        "prefix": "PLpeak",
        "y0": 350.0,
    },
    "EST": {
        "true_col": "Est(eV)",
        "pred_col": "EST_pred",
        "label": r"$\Delta E_{\mathrm{ST}}$",
        "unit": "eV",
        "prefix": "EST",
        "y0": 0.0,
    },
    "PLQY": {
        "true_col": "plqy",
        "pred_col": "PLQY_pred",
        "label": "PLQY",
        "unit": "%",
        "prefix": "PLQY",
        "y0": 60.0,
    },
}

df = pd.read_csv(DATA_FILE)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = df.sort_values("Molecule").reset_index(drop=True)
all_molecules = np.arange(df["Molecule"].min(), df["Molecule"].max() + 1)

metrics_list = []


def add_diff_annotations(ax, x, true, pred):
    diffs = true - pred
    ymin, ymax = ax.get_ylim()
    offset = (ymax - ymin) * 0.02
    for xi, pi, diff in zip(x, pred, diffs):
        ax.text(xi, pi - offset, f"{diff:.2f}", ha='center', va='top',
                fontsize=16, color='black', alpha=0.8)
    ax.text(0.98, 0.02, "Diff = True - Predicted",
            transform=ax.transAxes, ha='right', va='bottom',
            fontsize=16, color='black',
            bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))


for var_name, config in VARIABLES.items():
    true_col = config["true_col"]
    pred_col = config["pred_col"]
    label = config["label"]
    unit = config["unit"]
    prefix = config["prefix"]
    y0 = config.get("y0", 0.0)
    ylabel = f"{label} ({unit})"

    valid = df[[true_col, pred_col, "Molecule"]].dropna()
    if len(valid) == 0:
        metrics_list.append({
            "Task": var_name,
            "MAE": np.nan,
            "RMSE": np.nan,
            "R2": np.nan,
            "r": np.nan,
            "N": 0
        })
        continue

    valid = valid.sort_values("Molecule")
    x_vals = valid["Molecule"].values
    true_vals = valid[true_col].values
    pred_vals = valid[pred_col].values

    n = len(true_vals)
    mae = np.mean(np.abs(true_vals - pred_vals))
    rmse = np.sqrt(np.mean((true_vals - pred_vals) ** 2))
    ss_res = np.sum((true_vals - pred_vals) ** 2)
    ss_tot = np.sum((true_vals - np.mean(true_vals)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot != 0 else np.nan
    r, p_value = pearsonr(true_vals, pred_vals)

    metrics_list.append({
        "Task": var_name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "r": r,
        "N": n
    })

    fig, ax = plt.subplots(figsize=(13, 6))
    ax.plot(x_vals, true_vals, 'o-', color='blue', label='True', markersize=6)
    ax.plot(x_vals, pred_vals, 's-', color='red', label='Predicted', markersize=6)
    ax.set_xlabel("Molecule Index")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{ylabel}: True vs Predicted")
    ax.set_xticks(all_molecules)
    ax.legend()

    y_top = max(true_vals.max(), pred_vals.max())
    y_range = y_top - y0 if y_top > y0 else 1.0
    ax.set_ylim(y0, y_top + y_range * 0.15)
    ax.ticklabel_format(style='plain', axis='y', useOffset=False)

    add_diff_annotations(ax, x_vals, true_vals, pred_vals)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"{prefix}_line.png", dpi=600, bbox_inches='tight')
    plt.close(fig)

if metrics_list:
    df_metrics = pd.DataFrame(metrics_list)
    df_metrics.to_csv(OUTPUT_DIR / "metrics_summary.csv", index=False)

print(f"All outputs saved to {OUTPUT_DIR}")