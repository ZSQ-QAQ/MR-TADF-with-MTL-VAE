from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

BASE_ROOT   = Path("/home/zsq/ML_use/MR_ML_MTLVAE/descriptor_selection")
DATA_ROOT   = BASE_ROOT / "select_dataset"
OUTPUT_ROOT = BASE_ROOT / "Pearson_plot"

FONT_TITLE   = 45
FONT_AXIS    = 25
FONT_ANNOT   = 15
FONT_CBARLB  = 25
FONT_CBARTK  = 15

TASKS = [
    {
        "name": "PLpeak",
        "label": r"PLpeak",
        "data_file": DATA_ROOT / "PLpeak_top_15.csv",
        "target_col": "PLpeak",
        "drop_cols": [
            'Molecule', 'DOI', 'Name', 'material', 'type', 'Link', 'core',
            'Element', 'Bong', 'smiles', 'PL-FWHM（nm）', 'state-PLpeak'
        ],
    },
    {
        "name": "PLQY",
        "label": "PLQY",
        "data_file": DATA_ROOT / "PLQY_top_20.csv",
        "target_col": "plqy",
        "drop_cols": [
            'Molecule', 'DOI', 'Name', 'material', 'type', 'Link', 'core',
            'Element', 'Bong', 'smiles', 'PLpeak', 'PL-FWHM（nm）',
            'state-PLpeak', 'Film-PLQY'
        ],
    },
    {
        "name": "Est(eV)",
        "label": r"$\Delta E_{\mathrm{ST}}$",
        "data_file": DATA_ROOT / "EST_top_20.csv",
        "target_col": "Est(eV)",
        "drop_cols": [
            'Molecule', 'DOI', 'Name', 'material', 'type', 'Link', 'core',
            'Element', 'Bong', 'smiles'
        ],
    },
    {
        "name": "PLpeak(all)",
        "label": r"PLpeak(all)",
        "data_file": DATA_ROOT / "PLpeak_top_20(all descriptors).csv",
        "target_col": "PLpeak(all)",
        "drop_cols": [
            'Molecule', 'DOI', 'Name', 'material', 'type', 'Link', 'core',
            'Element', 'Bong', 'smiles', 'PL-FWHM（nm）', 'state-PLpeak'
        ],
    },
]


def load_data(task):
    target = task["target_col"]
    df = pd.read_csv(task["data_file"])

    drop_cols = {c for c in task["drop_cols"] if c in df.columns}
    keep_cols = [c for c in df.columns if c not in drop_cols]

    num_df = df[keep_cols].apply(pd.to_numeric, errors="coerce")
    num_df = num_df.dropna(axis=1, how="all")

    const_cols = [c for c in num_df.columns if num_df[c].nunique(dropna=True) <= 1]
    if const_cols:
        num_df = num_df.drop(columns=const_cols)

    if target not in num_df.columns:
        raise ValueError(f"target column '{target}' not found / not numeric.")

    return num_df, target


def plot_corr_heatmap(corr, out_path, title, target=None, cmap="RdBu_r"):
    n = corr.shape[0]
    size = max(11.0, 0.75 * n + 4.0)

    fig, ax = plt.subplots(figsize=(size, size))

    sns.heatmap(
        corr,
        ax=ax,
        cmap=cmap,
        vmin=-1, vmax=1,
        square=True,
        annot=True,
        fmt=".2f",
        annot_kws={"size": FONT_ANNOT, "weight": "bold"},
        linewidths=0.6,
        linecolor="white",
        cbar_kws={"shrink": 0.75, "label": "Pearson r"},
    )

    ax.set_title(title, fontsize=FONT_TITLE, fontweight="bold", pad=22)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=FONT_AXIS)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=FONT_AXIS)

    cbar = ax.collections[0].colorbar
    cbar.set_label("Pearson r", fontsize=FONT_CBARLB)
    cbar.ax.tick_params(labelsize=FONT_CBARTK)

    if target is not None and target in corr.columns:
        labels = list(corr.columns)
        idx = labels.index(target)
        xl = ax.get_xticklabels()
        yl = ax.get_yticklabels()
        if idx < len(xl):
            xl[idx].set_color("red")
            xl[idx].set_fontweight("bold")
        if idx < len(yl):
            yl[idx].set_color("red")
            yl[idx].set_fontweight("bold")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def process_task(task):
    name = task["name"]
    num_df, target = load_data(task)
    feature_cols = [c for c in num_df.columns if c != target]

    if len(feature_cols) < 1:
        return

    pearson = num_df.corr(method="pearson")
    pearson.to_csv(OUTPUT_ROOT / f"{name}_pearson_corr_matrix.csv", float_format="%.6f")

    plot_corr_heatmap(
        pearson,
        OUTPUT_ROOT / f"{name}_pearson_heatmap.png",
        title=f"{name} – Pearson correlation matrix",
        target=target,
        cmap="RdBu_r",
    )


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    sns.set_style("white")

    for task in TASKS:
        try:
            process_task(task)
        except Exception:
            import traceback
            traceback.print_exc()

    print("\nAll tasks finished.")


if __name__ == "__main__":
    main()