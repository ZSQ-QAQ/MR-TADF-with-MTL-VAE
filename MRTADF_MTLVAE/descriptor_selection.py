import numpy as np
import pandas as pd
import os
import warnings
from pathlib import Path
warnings.filterwarnings('ignore')

from sklearn.feature_selection import mutual_info_regression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_validate, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import pearsonr

import matplotlib.pyplot as plt
import seaborn as sns

def process_dataset(data_path, output_dir, target_col, drop_cols_list):

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)

    existing_drop = [col for col in drop_cols_list if col in df.columns]
    df_clean = df.drop(columns=existing_drop, errors='ignore')

    y = df_clean[target_col].values
    X_df = df_clean.drop(columns=[target_col])

    missing_cols = X_df.columns[X_df.isnull().any()].tolist()
    if missing_cols:
        X_df = X_df.drop(columns=missing_cols)
    constant_cols = X_df.columns[X_df.nunique() == 1].tolist()
    if constant_cols:
        X_df = X_df.drop(columns=constant_cols)
    non_numeric_cols = X_df.select_dtypes(exclude=[np.number]).columns.tolist()
    for col in non_numeric_cols:
        try:
            X_df[col] = pd.to_numeric(X_df[col], errors='coerce')
        except:
            X_df = X_df.drop(columns=[col])

    X = X_df.values
    feature_names = X_df.columns.tolist()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    corr_threshold = 0.9
    corr_matrix = pd.DataFrame(X_scaled, columns=feature_names).corr().abs()
    to_drop = set()
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            if corr_matrix.iloc[i, j] > corr_threshold:
                col_i = corr_matrix.columns[i]
                col_j = corr_matrix.columns[j]
                corr_i = abs(pearsonr(X_scaled[:, i], y)[0]) if not np.isnan(y).any() else 0
                corr_j = abs(pearsonr(X_scaled[:, j], y)[0]) if not np.isnan(y).any() else 0
                if corr_i < corr_j:
                    to_drop.add(col_i)
                else:
                    to_drop.add(col_j)
    remaining_indices = [i for i, col in enumerate(feature_names) if col not in to_drop]
    X_filtered = X_scaled[:, remaining_indices]
    feature_names_filtered = [feature_names[i] for i in remaining_indices]

    k_values = [3, 5, 6, 8]
    mi_results = {}
    for k in k_values:
        mi_scores = mutual_info_regression(X_filtered, y, n_neighbors=k, random_state=42)
        mi_results[k] = mi_scores

    mi_df = pd.DataFrame({
        'feature': feature_names_filtered,
        **{f'mi_k{k}': mi_results[k] for k in k_values}
    })
    mi_df['mi_avg'] = mi_df[['mi_k5','mi_k6']].mean(axis=1)
    mi_df_sorted = mi_df.sort_values('mi_avg', ascending=False)

    n_features_list = [5,10,15,20,25,30,35,40,45,50,55]
    n_features_list = [n for n in n_features_list if n <= len(feature_names_filtered)]
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    results = []

    for n_features in n_features_list:
        top_features = mi_df_sorted['feature'].head(n_features).tolist()
        feature_indices = [feature_names_filtered.index(f) for f in top_features]
        X_selected = X_filtered[:, feature_indices]

        rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        cv_results = cross_validate(
            rf, X_selected, y, cv=cv,
            scoring=['neg_mean_squared_error', 'r2'],
            return_train_score=True,
            return_estimator=True
        )

        train_rmse = np.sqrt(-cv_results['train_neg_mean_squared_error'])
        test_rmse = np.sqrt(-cv_results['test_neg_mean_squared_error'])
        train_r2 = cv_results['train_r2']
        test_r2 = cv_results['test_r2']

        pearson_scores = []
        for fold_idx, (train_idx, test_idx) in enumerate(cv.split(X_selected, y)):
            rf_fold = cv_results['estimator'][fold_idx]
            y_pred_test = rf_fold.predict(X_selected[test_idx])
            y_true_test = y[test_idx]
            pearson, _ = pearsonr(y_true_test, y_pred_test)
            pearson_scores.append(pearson)

        result = {
            'n_features': n_features,
            'train_rmse_mean': train_rmse.mean(),
            'train_rmse_std': train_rmse.std(),
            'test_rmse_mean': test_rmse.mean(),
            'test_rmse_std': test_rmse.std(),
            'train_r2_mean': train_r2.mean(),
            'train_r2_std': train_r2.std(),
            'test_r2_mean': test_r2.mean(),
            'test_r2_std': test_r2.std(),
            'pearson_mean': np.mean(pearson_scores),
            'pearson_std': np.std(pearson_scores),
            'selected_features': ','.join(top_features)
        }
        results.append(result)

    results_df = pd.DataFrame(results)

    mi_df_sorted.to_csv(output_dir / 'mutual_information_results.csv', index=False)
    results_df.to_csv(output_dir / 'feature_selection_evaluation.csv', index=False)

    plt.figure(figsize=(8,6))
    plt.hist(mi_df_sorted['mi_avg'], bins=30, alpha=0.7, color='skyblue', edgecolor='black')
    plt.xlabel('Mutual Information')
    plt.ylabel('Frequency')
    plt.title('Distribution of Mutual Information Scores')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / 'mutual_information_histogram.png', dpi=300, bbox_inches='tight')
    plt.close()

    top_n = min(15, len(mi_df_sorted))
    plt.figure(figsize=(10,8))
    features = mi_df_sorted['feature'].head(top_n).tolist()
    mi_values = mi_df_sorted['mi_avg'].head(top_n).values
    plt.barh(range(top_n), mi_values, color='steelblue', alpha=0.8)
    plt.yticks(range(top_n), features)
    plt.xlabel('Mutual Information')
    plt.title(f'Top {top_n} Features by MI')
    plt.gca().invert_yaxis()
    plt.grid(True, axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / 'top_features_bar.png', dpi=300, bbox_inches='tight')
    plt.close()

    top_n_corr = min(15, len(mi_df_sorted))
    top_features_corr = mi_df_sorted['feature'].head(top_n_corr).tolist()
    top_indices = [feature_names_filtered.index(f) for f in top_features_corr]
    X_top = X_filtered[:, top_indices]
    data_for_corr = pd.DataFrame(X_top, columns=top_features_corr)
    data_for_corr[target_col] = y
    corr_matrix_target = data_for_corr.corr()
    plt.figure(figsize=(12,10))
    sns.heatmap(corr_matrix_target, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
                square=True, linewidths=0.5, cbar_kws={"shrink":0.8})
    plt.title(f'Correlation Matrix: Top {top_n_corr} Features and {target_col}')
    plt.tight_layout()
    plt.savefig(output_dir / 'feature_target_correlation.png', dpi=300, bbox_inches='tight')
    plt.close()

    fig, axes = plt.subplots(2,2, figsize=(14,10))
    axes[0,0].errorbar(results_df['n_features'], results_df['test_rmse_mean'],
                       yerr=results_df['test_rmse_std'], marker='o', capsize=5, label='Test')
    axes[0,0].errorbar(results_df['n_features'], results_df['train_rmse_mean'],
                       yerr=results_df['train_rmse_std'], marker='s', capsize=5, label='Train')
    axes[0,0].set_xlabel('Number of Features')
    axes[0,0].set_ylabel('RMSE')
    axes[0,0].set_title('RMSE vs Number of Features')
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)

    axes[0,1].errorbar(results_df['n_features'], results_df['test_r2_mean'],
                       yerr=results_df['test_r2_std'], marker='o', capsize=5, label='Test')
    axes[0,1].errorbar(results_df['n_features'], results_df['train_r2_mean'],
                       yerr=results_df['train_r2_std'], marker='s', capsize=5, label='Train')
    axes[0,1].set_xlabel('Number of Features')
    axes[0,1].set_ylabel('R² Score')
    axes[0,1].set_title('R² Score vs Number of Features')
    axes[0,1].legend()
    axes[0,1].grid(True, alpha=0.3)

    axes[1,0].errorbar(results_df['n_features'], results_df['pearson_mean'],
                       yerr=results_df['pearson_std'], marker='o', capsize=5, color='green')
    axes[1,0].set_xlabel('Number of Features')
    axes[1,0].set_ylabel('Pearson Correlation')
    axes[1,0].set_title('Pearson Correlation vs Number of Features')
    axes[1,0].grid(True, alpha=0.3)

    train_test_gap = results_df['train_r2_mean'] - results_df['test_r2_mean']
    axes[1,1].plot(results_df['n_features'], train_test_gap, marker='o', color='red')
    axes[1,1].set_xlabel('Number of Features')
    axes[1,1].set_ylabel('Train-Test R² Gap')
    axes[1,1].set_title('Overfitting Indicator: Train-Test Gap')
    axes[1,1].axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    axes[1,1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / 'model_performance_vs_features.png', dpi=300, bbox_inches='tight')
    plt.close()

    best_idx = results_df['test_r2_mean'].idxmax()
    best_n_features = results_df.loc[best_idx, 'n_features']
    best_features = mi_df_sorted['feature'].head(best_n_features).tolist()
    best_indices = [feature_names_filtered.index(f) for f in best_features]
    X_best = X_filtered[:, best_indices]
    rf_best = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    for fold_idx, (train_idx, test_idx) in enumerate(cv.split(X_best, y)):
        if fold_idx == 0:
            rf_best.fit(X_best[train_idx], y[train_idx])
            y_pred_train = rf_best.predict(X_best[train_idx])
            y_pred_test = rf_best.predict(X_best[test_idx])
            plt.figure(figsize=(10,8))
            plt.subplot(2,1,1)
            plt.scatter(y[train_idx], y_pred_train, alpha=0.6, label='Train')
            plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2, label='Perfect Prediction')
            plt.xlabel(f'Actual {target_col}')
            plt.ylabel(f'Predicted {target_col}')
            plt.title(f'Training Set: Actual vs Predicted (Best {best_n_features} Features)')
            plt.legend()
            plt.grid(True, alpha=0.3)

            plt.subplot(2,1,2)
            plt.scatter(y[test_idx], y_pred_test, alpha=0.6, color='orange', label='Test')
            plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2, label='Perfect Prediction')
            plt.xlabel(f'Actual {target_col}')
            plt.ylabel(f'Predicted {target_col}')
            plt.title(f'Test Set: Actual vs Predicted (Best {best_n_features} Features)')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(output_dir / 'best_features_prediction_scatter.png', dpi=300, bbox_inches='tight')
            plt.close()
            break

    best_features_df = pd.DataFrame({
        'feature': best_features,
        'mutual_information': [mi_df_sorted[mi_df_sorted['feature'] == f]['mi_avg'].values[0] for f in best_features]
    })
    best_features_df.to_csv(output_dir / 'best_features_list.csv', index=False)

    summary_df = pd.DataFrame({
        'step': ['Original features', 'After Pearson correlation filter', 'Best feature selection'],
        'feature_count': [len(feature_names), len(feature_names_filtered), best_n_features],
        'description': [
            'Features extracted from raw data',
            f'Removed highly correlated features with correlation > {corr_threshold}',
            f'Top {best_n_features} features selected based on mutual information'
        ]
    })
    summary_df.to_csv(output_dir / 'feature_selection_summary.csv', index=False)

PROJECT_ROOT = Path(__file__).parent.resolve()
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "descriptor_selection" / "results"

# PLpeak dataset
process_dataset(
    data_path=DATA_DIR / "PLpeak.csv",
    output_dir=RESULTS_DIR / "PLpeak",
    target_col='PLpeak',
    drop_cols_list=['Molecule', 'DOI', 'Name', 'material', 'type', 'Link', 'core', 'Element', 'Bong', 'smiles',
                    'PL-FWHM（nm）', 'state-PLpeak',
                    'HOMO-4', 'HOMO-3', 'HOMO-2', 'HOMO-1', 'HOMO', 'LUMO', 'LUMO+1', 'LUMO+2', 'LUMO+3', 'LUMO+4', 'Eg']
)
print("Feature Selection PLpeak finished")

# PLQY dataset
process_dataset(
    data_path=DATA_DIR / "PLQY.csv",
    output_dir=RESULTS_DIR / "PLQY",
    target_col='plqy',
    drop_cols_list=['Molecule', 'DOI', 'Name', 'material', 'type', 'Link', 'core', 'Element', 'Bong', 'smiles',
                    'PLpeak', 'PL-FWHM（nm）', 'state-PLpeak', 'Film-PLQY',
                    'HOMO-4', 'HOMO-3', 'HOMO-2', 'HOMO-1', 'HOMO', 'LUMO', 'LUMO+1', 'LUMO+2', 'LUMO+3', 'LUMO+4', 'Eg']
)
print("Feature Selection PLQY finished")

# EST dataset
process_dataset(
    data_path=DATA_DIR / "EST.csv",
    output_dir=RESULTS_DIR / "EST",
    target_col='Est(eV)',
    drop_cols_list=['Molecule', 'DOI', 'Name', 'material', 'type', 'Link', 'core', 'Element', 'Bong', 'smiles',
                    'HOMO-4', 'HOMO-3', 'HOMO-2', 'HOMO-1', 'HOMO', 'LUMO', 'LUMO+1', 'LUMO+2', 'LUMO+3', 'LUMO+4', 'Eg']
)
print("Feature Selection EST finished")