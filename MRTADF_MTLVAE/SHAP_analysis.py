import pandas as pd
import numpy as np
import pickle
import shap
import matplotlib.pyplot as plt
import matplotlib
from pathlib import Path

matplotlib.rcParams['figure.max_open_warning'] = 50

PROJECT_ROOT = Path(__file__).resolve().parent

TASKS = [
    {
        "name": "PLpeak",
        "label": r"PLpeak",
        "data_file": PROJECT_ROOT / "descriptor_selection/select_dataset/PLpeak_top_15.csv",
        "model_file": PROJECT_ROOT / "model/PLpeak/XGBoost/xgboost_best_model.pkl",
        "target_col": "PLpeak",
        "drop_cols": [
            'Molecule', 'DOI', 'Name', 'material', 'type', 'Link', 'core', 'Element', 'Bong',
            'smiles', 'PL-FWHM（nm）', 'state-PLpeak'
        ]
    },
    {
        "name": "PLQY",
        "label": "PLQY",
        "data_file": PROJECT_ROOT / "descriptor_selection/select_dataset/PLQY_top_20.csv",
        "model_file": PROJECT_ROOT / "model/PLQY/XGBoost/xgboost_best_model.pkl",
        "target_col": "plqy",
        "drop_cols": [
            'Molecule', 'DOI', 'Name', 'material', 'type', 'Link', 'core', 'Element', 'Bong',
            'smiles', 'PLpeak', 'PL-FWHM（nm）', 'state-PLpeak', 'Film-PLQY'
        ]
    },
    {
        "name": "EST",
        "label": r"$\Delta E_{\mathrm{ST}}$",
        "data_file": PROJECT_ROOT / "descriptor_selection/select_dataset/EST_top_20.csv",
        "model_file": PROJECT_ROOT / "model/EST/XGBoost/xgboost_best_model.pkl",
        "target_col": "Est(eV)",
        "drop_cols": [
            'Molecule', 'DOI', 'Name', 'material', 'type', 'Link', 'core', 'Element', 'Bong', 'smiles'
        ]
    }
]

for task in TASKS:
    name = task["name"]
    label = task["label"]
    data_path = task["data_file"]
    model_path = task["model_file"]
    target_col = task["target_col"]
    drop_cols = task["drop_cols"]
    output_dir = PROJECT_ROOT / "SHAPexplanation" / name
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    existing_drop = [col for col in drop_cols if col in df.columns]
    if existing_drop:
        df.drop(columns=existing_drop, inplace=True, errors='ignore')
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in {data_path}. Available: {df.columns.tolist()}")
    feature_cols = [col for col in df.columns if col != target_col]
    X = df[feature_cols].values.astype(np.float32)

    with open(model_path, 'rb') as f:
        model = pickle.load(f)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    shap.summary_plot(
        shap_values, X, feature_names=feature_cols, show=False,
        plot_size=(6, 8)
    )
    ax_sum = plt.gca()
    ax_sum.tick_params(
        labelsize=20 
    )
    ax_sum.set_xlabel(
        "SHAP value",
        fontsize=22  
    )
    ax_sum.set_title(
        f"SHAP summary plot ({label})",
        fontsize=22        
    )
    for a in plt.gcf().axes:
        if a is ax_sum:
            continue
        a.tick_params(
            labelsize=16       
        )
        a.set_ylabel(
            a.get_ylabel(),
            fontsize=18   
        )
        for lbl_txt in a.get_yticklabels():
            lbl_txt.set_fontsize(16)  
    plt.subplots_adjust(left=0.30, right=0.95, top=0.95, bottom=0.05)
    plt.savefig(output_dir / "shap_summary.png", dpi=600, bbox_inches='tight')
    plt.close()

    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    sorted_idx = np.argsort(mean_abs_shap)[::-1]

    plt.figure(
        figsize=(8, 8)  
    )
    plt.barh(
        range(len(sorted_idx)),
        mean_abs_shap[sorted_idx],
        color='steelblue'
    )
    plt.yticks(
        range(len(sorted_idx)),
        [feature_cols[i] for i in sorted_idx],
        fontsize=16         
    )
    plt.xticks(
        fontsize=16   
    )
    plt.xlabel(
        "mean(|SHAP|)",
        fontsize=20           
    )
    plt.title(
        f"Feature Importances ({label})",
        fontsize=22       
    )
    plt.gca().invert_yaxis()
    plt.subplots_adjust(left=0.30, right=0.95, top=0.95, bottom=0.10)
    plt.savefig(output_dir / "shap_bar.png", dpi=600) #  bbox_inches='tight'
    plt.close()

    shap_df = pd.DataFrame(shap_values, columns=[f"SHAP_{col}" for col in feature_cols])
    shap_df.to_csv(output_dir / "shap_values.csv", index=False)

    plt.close('all')
    print(f"SHAP analysis for {name} finished")