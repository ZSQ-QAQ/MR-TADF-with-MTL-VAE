import pickle
import numpy as np
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs
from sklearn.manifold import TSNE
from scipy.stats import gaussian_kde
import argparse
from itertools import combinations

def main(args):
    with open(args.smiles_path) as f:
        train_smiles_raw = [line.strip() for line in f]
    with open(args.save_path + "/pred_eg_list.pkl", "rb") as f:
        train_eg = pickle.load(f)
    with open(args.save_path + "/pred_lam_list.pkl", "rb") as f:
        train_lam = pickle.load(f)
    with open(args.save_path + "/pred_xp_list.pkl", "rb") as f:
        train_xp = pickle.load(f)
    with open(args.save_path + "/z_list.pkl", "rb") as f:
        train_z = pickle.load(f)
    train_z = np.array(train_z).squeeze()

    with open(args.save_path + "/generated_data.pkl", "rb") as f:
        gen_data = pickle.load(f)
    gen_smiles = [d[0] for d in gen_data]
    gen_eg = [d[1] for d in gen_data]
    gen_lam = [d[2] for d in gen_data]
    gen_xp = [d[3] for d in gen_data]
    gen_z = np.array([d[4] for d in gen_data]).squeeze() if gen_data else np.array([])

    valid_smiles = [smi for smi in gen_smiles if Chem.MolFromSmiles(smi)]
    valid_ratio = len(valid_smiles) / len(gen_smiles) if gen_smiles else 0

    train_canon_set = set()
    for smi in train_smiles_raw:
        mol = Chem.MolFromSmiles(smi)
        if mol:
            train_canon_set.add(Chem.MolToSmiles(mol, canonical=True))
    novel_count = sum(1 for smi in valid_smiles if smi not in train_canon_set)
    novel_ratio = novel_count / len(valid_smiles) if valid_smiles else 0

    if len(valid_smiles) > 1:
        fps = [AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(smi), 2, 2048) for smi in valid_smiles]
        sims = []
        for fp1, fp2 in combinations(fps, 2):
            sims.append(DataStructs.TanimotoSimilarity(fp1, fp2))
        avg_sim = np.mean(sims)
        diversity = 1 - avg_sim
    else:
        avg_sim = diversity = float('nan')

    target_idx = np.argmin(train_eg)
    target_smiles_raw = train_smiles_raw[target_idx]
    target_mol = Chem.MolFromSmiles(target_smiles_raw)
    target_fp = AllChem.GetMorganFingerprintAsBitVect(target_mol, 2, 2048)
    print(f"Target molecule (min Eg): {Chem.MolToSmiles(target_mol, canonical=True)} (Eg={train_eg[target_idx]:.4f})")

    tanimoto_list = []
    valid_gen_eg = []
    valid_gen_lam = []
    valid_gen_xp = []
    for smi, eg, lam, xp in zip(gen_smiles, gen_eg, gen_lam, gen_xp):
        mol = Chem.MolFromSmiles(smi)
        if mol:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, 2048)
            sim = DataStructs.TanimotoSimilarity(target_fp, fp)
            tanimoto_list.append(sim)
            valid_gen_eg.append(eg)
            valid_gen_lam.append(lam)
            valid_gen_xp.append(xp)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    # Eg vs Lambda
    axes[0,0].scatter(train_eg, train_lam, c='lightgray', s=10, alpha=0.5, label='Training')
    axes[0,0].scatter(gen_eg, gen_lam, c='orange', s=20, alpha=0.7, edgecolors='black', linewidth=0.5, label='Generated')
    axes[0,0].axhline(y=args.min_lambda, color='red', linestyle='--', label=f'Min Lambda {args.min_lambda}')
    axes[0,0].axhline(y=args.max_lambda, color='red', linestyle='--', label=f'Max Lambda {args.max_lambda}')
    axes[0,0].axvline(x=args.min_eg, color='blue', linestyle='--', label=f'Min Eg {args.min_eg}')
    axes[0,0].axvline(x=args.max_eg, color='blue', linestyle='--', label=f'Max Eg {args.max_eg}')
    axes[0,0].set_xlabel('Eg')
    axes[0,0].set_ylabel('Lambda')
    axes[0,0].legend(loc='best')
    axes[0,0].set_title('Eg vs Lambda')

    # Eg vs Xp-7d
    axes[0,1].scatter(train_eg, train_xp, c='lightgray', s=10, alpha=0.5, label='Training')
    axes[0,1].scatter(gen_eg, gen_xp, c='orange', s=20, alpha=0.7, edgecolors='black', linewidth=0.5, label='Generated')
    axes[0,1].axhline(y=args.min_xp, color='green', linestyle='--', label=f'Min Xp-7d {args.min_xp}')
    axes[0,1].axhline(y=args.max_xp, color='green', linestyle='--', label=f'Max Xp-7d {args.max_xp}')
    axes[0,1].axvline(x=args.min_eg, color='blue', linestyle='--', label=f'Min Eg {args.min_eg}')
    axes[0,1].axvline(x=args.max_eg, color='blue', linestyle='--', label=f'Max Eg {args.max_eg}')
    axes[0,1].set_xlabel('Eg')
    axes[0,1].set_ylabel('Xp-7d')
    axes[0,1].legend(loc='best')
    axes[0,1].set_title('Eg vs Xp-7d')

    # Lambda vs Xp-7d
    axes[1,0].scatter(train_lam, train_xp, c='lightgray', s=10, alpha=0.5, label='Training')
    axes[1,0].scatter(gen_lam, gen_xp, c='orange', s=20, alpha=0.7, edgecolors='black', linewidth=0.5, label='Generated')
    axes[1,0].axhline(y=args.min_xp, color='green', linestyle='--', label=f'Min Xp-7d {args.min_xp}')
    axes[1,0].axhline(y=args.max_xp, color='green', linestyle='--', label=f'Max Xp-7d {args.max_xp}')
    axes[1,0].axvline(x=args.min_lambda, color='red', linestyle='--', label=f'Min Lambda {args.min_lambda}')
    axes[1,0].axvline(x=args.max_lambda, color='red', linestyle='--', label=f'Max Lambda {args.max_lambda}')
    axes[1,0].set_xlabel('Lambda')
    axes[1,0].set_ylabel('Xp-7d')
    axes[1,0].legend(loc='best')
    axes[1,0].set_title('Lambda vs Xp-7d')

    axes[1,1].axis('off')
    textstr = f'Valid: {valid_ratio*100:.1f}%\nNovel: {novel_ratio*100:.1f}%\nDiversity: {diversity:.3f}\nAvg Tanimoto: {np.mean(tanimoto_list):.3f}'
    axes[1,1].text(0.5, 0.5, textstr, transform=axes[1,1].transAxes, fontsize=12,
                   verticalalignment='center', horizontalalignment='center', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    axes[1,1].set_title('Summary Statistics')

    plt.tight_layout()
    plt.savefig(args.save_path + '/scatter_matrix.png', dpi=150)
    plt.close()

    # KDE
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Eg density
    x_eg = np.linspace(min(train_eg + gen_eg), max(train_eg + gen_eg), 200)
    if len(train_eg) > 1:
        kde_train_eg = gaussian_kde(train_eg)
        axes[0].plot(x_eg, kde_train_eg(x_eg), color='steelblue', label='Training')
        axes[0].fill_between(x_eg, 0, kde_train_eg(x_eg), alpha=0.3)
    if len(gen_eg) > 1:
        kde_gen_eg = gaussian_kde(gen_eg)
        axes[0].plot(x_eg, kde_gen_eg(x_eg), color='orange', label='Generated')
        axes[0].fill_between(x_eg, 0, kde_gen_eg(x_eg), alpha=0.3)
    axes[0].axvline(x=args.min_eg, color='blue', linestyle='--', label=f'Min {args.min_eg}')
    axes[0].axvline(x=args.max_eg, color='blue', linestyle='--', label=f'Max {args.max_eg}')
    axes[0].set_xlabel('Eg')
    axes[0].set_ylabel('Density')
    axes[0].set_title('Eg Density')
    axes[0].legend()

    # Lambda density
    x_lam = np.linspace(min(train_lam + gen_lam), max(train_lam + gen_lam), 200)
    if len(train_lam) > 1:
        kde_train_lam = gaussian_kde(train_lam)
        axes[1].plot(x_lam, kde_train_lam(x_lam), color='steelblue', label='Training')
        axes[1].fill_between(x_lam, 0, kde_train_lam(x_lam), alpha=0.3)
    if len(gen_lam) > 1:
        kde_gen_lam = gaussian_kde(gen_lam)
        axes[1].plot(x_lam, kde_gen_lam(x_lam), color='orange', label='Generated')
        axes[1].fill_between(x_lam, 0, kde_gen_lam(x_lam), alpha=0.3)
    axes[1].axvline(x=args.min_lambda, color='red', linestyle='--', label=f'Min {args.min_lambda}')
    axes[1].axvline(x=args.max_lambda, color='red', linestyle='--', label=f'Max {args.max_lambda}')
    axes[1].set_xlabel('Lambda')
    axes[1].set_ylabel('Density')
    axes[1].set_title('Lambda Density')
    axes[1].legend()

    # Xp-7d density
    x_xp = np.linspace(min(train_xp + gen_xp), max(train_xp + gen_xp), 200)
    if len(train_xp) > 1:
        kde_train_xp = gaussian_kde(train_xp)
        axes[2].plot(x_xp, kde_train_xp(x_xp), color='steelblue', label='Training')
        axes[2].fill_between(x_xp, 0, kde_train_xp(x_xp), alpha=0.3)
    if len(gen_xp) > 1:
        kde_gen_xp = gaussian_kde(gen_xp)
        axes[2].plot(x_xp, kde_gen_xp(x_xp), color='orange', label='Generated')
        axes[2].fill_between(x_xp, 0, kde_gen_xp(x_xp), alpha=0.3)
    axes[2].axvline(x=args.min_xp, color='green', linestyle='--', label=f'Min {args.min_xp}')
    axes[2].axvline(x=args.max_xp, color='green', linestyle='--', label=f'Max {args.max_xp}')
    axes[2].set_xlabel('Xp-7d')
    axes[2].set_ylabel('Density')
    axes[2].set_title('Xp-7d Density')
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(args.save_path + '/density_curves.png', dpi=150)
    plt.close()

    if tanimoto_list:
        plt.figure(figsize=(8,5))
        plt.hist(tanimoto_list, bins=30, alpha=0.7, color='green', edgecolor='black')
        plt.xlabel('Tanimoto Similarity to Target (min Eg)')
        plt.ylabel('Frequency')
        plt.title('Generated Molecules Tanimoto Similarity')
        plt.grid(True)
        plt.savefig(args.save_path + '/tanimoto_hist.png', dpi=150)
        plt.close()

    all_z = np.vstack([train_z, gen_z]) if len(gen_z) > 0 else train_z

    perplexity = min(30, len(all_z)-1)
    tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity)
    all_z_2d = tsne.fit_transform(all_z)
    train_z_2d = all_z_2d[:len(train_z)]
    gen_z_2d = all_z_2d[len(train_z):] if len(gen_z) > 0 else None

    plt.figure(figsize=(12,9))
    plt.scatter(train_z_2d[:,0], train_z_2d[:,1], c='lightgray', s=10, alpha=0.5, label='Training set')
    if gen_z_2d is not None:
        sc = plt.scatter(gen_z_2d[:,0], gen_z_2d[:,1], c=gen_eg, cmap='viridis',
                         s=30, alpha=0.9, edgecolors='black', linewidth=0.5, label='Generated')
        plt.colorbar(sc, label='Eg')
    plt.scatter(train_z_2d[target_idx,0], train_z_2d[target_idx,1],
                c='red', s=100, marker='*', edgecolors='black', label='Target (min Eg)')
    plt.xlabel('t-SNE component 1')
    plt.ylabel('t-SNE component 2')
    plt.title('Latent Space (colored by Eg)')
    plt.legend()
    plt.savefig(args.save_path + '/latent_Eg.png', dpi=150)
    plt.close()

    if gen_z_2d is not None and tanimoto_list:
        plt.figure(figsize=(12,9))
        plt.scatter(train_z_2d[:,0], train_z_2d[:,1], c='lightgray', s=10, alpha=0.5, label='Training set')
        sc = plt.scatter(gen_z_2d[:,0], gen_z_2d[:,1], c=tanimoto_list, cmap='plasma',
                         s=30, alpha=0.9, edgecolors='black', linewidth=0.5, label='Generated')
        plt.colorbar(sc, label='Tanimoto Similarity to Target')
        plt.scatter(train_z_2d[target_idx,0], train_z_2d[target_idx,1],
                    c='red', s=100, marker='*', edgecolors='black', label='Target')
        plt.xlabel('t-SNE component 1')
        plt.ylabel('t-SNE component 2')
        plt.title('Latent Space (colored by Tanimoto Similarity)')
        plt.legend()
        plt.savefig(args.save_path + '/latent_tanimoto.png', dpi=150)
        plt.close()

    if tanimoto_list:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].scatter(tanimoto_list, valid_gen_eg, alpha=0.6, c='red', edgecolors='k')
        axes[0].axhline(y=args.min_eg, color='blue', linestyle='--', label=f'Min Eg {args.min_eg}')
        axes[0].axhline(y=args.max_eg, color='blue', linestyle='--', label=f'Max Eg {args.max_eg}')
        axes[0].set_xlabel('Tanimoto Similarity')
        axes[0].set_ylabel('Eg')
        axes[0].set_title('Tanimoto vs Eg')
        axes[0].grid(True)

        axes[1].scatter(tanimoto_list, valid_gen_lam, alpha=0.6, c='red', edgecolors='k')
        axes[1].axhline(y=args.min_lambda, color='red', linestyle='--', label=f'Min Lambda {args.min_lambda}')
        axes[1].axhline(y=args.max_lambda, color='red', linestyle='--', label=f'Max Lambda {args.max_lambda}')
        axes[1].set_xlabel('Tanimoto Similarity')
        axes[1].set_ylabel('Lambda')
        axes[1].set_title('Tanimoto vs Lambda')
        axes[1].grid(True)

        axes[2].scatter(tanimoto_list, valid_gen_xp, alpha=0.6, c='red', edgecolors='k')
        axes[2].axhline(y=args.min_xp, color='green', linestyle='--', label=f'Min Xp-7d {args.min_xp}')
        axes[2].axhline(y=args.max_xp, color='green', linestyle='--', label=f'Max Xp-7d {args.max_xp}')
        axes[2].set_xlabel('Tanimoto Similarity')
        axes[2].set_ylabel('Xp-7d')
        axes[2].set_title('Tanimoto vs Xp-7d')
        axes[2].grid(True)

        plt.tight_layout()
        plt.savefig(args.save_path + '/tanimoto_vs_properties.png', dpi=150)
        plt.close()

    print(f"All visualization plots saved to: {args.save_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--smiles_path", type=str, default="../smiles_data/multi_smiles.txt")
    parser.add_argument("--save_path", type=str, default="../output_data_multitask")
    parser.add_argument("--min_eg", type=float, required=True)
    parser.add_argument("--max_eg", type=float, required=True)
    parser.add_argument("--min_lambda", type=float, required=True)
    parser.add_argument("--max_lambda", type=float, required=True)
    parser.add_argument("--min_xp", type=float, required=True)
    parser.add_argument("--max_xp", type=float, required=True)
    args = parser.parse_args()
    main(args)