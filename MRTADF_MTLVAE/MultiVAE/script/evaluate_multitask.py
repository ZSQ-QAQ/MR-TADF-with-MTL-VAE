import pickle
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs
import numpy as np
import argparse
from itertools import combinations

def main(args):
    with open(args.save_path + "/generated_data.pkl", 'rb') as f:
        gen_data = pickle.load(f)   # list of (smiles, eg, lam, xp, z, seed)

    gen_smiles = [d[0] for d in gen_data]
    gen_eg = [d[1] for d in gen_data]
    gen_lam = [d[2] for d in gen_data]
    gen_xp = [d[3] for d in gen_data]

    with open(args.smiles_path) as f:
        train_smiles_raw = [line.strip() for line in f]
    train_canon_set = set()
    for smi in train_smiles_raw:
        mol = Chem.MolFromSmiles(smi)
        if mol:
            train_canon_set.add(Chem.MolToSmiles(mol, canonical=True))

    valid_smiles = []
    valid_eg = []
    valid_lam = []
    valid_xp = []
    for smi, eg, lam, xp in zip(gen_smiles, gen_eg, gen_lam, gen_xp):
        if Chem.MolFromSmiles(smi):
            valid_smiles.append(smi)
            valid_eg.append(eg)
            valid_lam.append(lam)
            valid_xp.append(xp)
    valid_ratio = len(valid_smiles) / len(gen_smiles) if gen_smiles else 0

    novel_count = sum(1 for smi in valid_smiles if smi not in train_canon_set)
    novel_ratio = novel_count / len(valid_smiles) if valid_smiles else 0

    in_eg = sum(1 for e in gen_eg if args.min_eg <= e <= args.max_eg)
    in_lam = sum(1 for l in gen_lam if args.min_lambda <= l <= args.max_lambda)
    in_xp = sum(1 for x in gen_xp if args.min_xp <= x <= args.max_xp)
    all_in = sum(1 for e, l, x in zip(gen_eg, gen_lam, gen_xp)
                 if args.min_eg <= e <= args.max_eg and args.min_lambda <= l <= args.max_lambda and args.min_xp <= x <= args.max_xp)

    total = len(gen_smiles)
    print(f"Total generated: {total}")
    print(f"Valid ratio: {valid_ratio*100:.2f}%")
    print(f"Novel ratio (canonical SMILES): {novel_ratio*100:.2f}%")
    print(f"Eg in [{args.min_eg}, {args.max_eg}]: {in_eg}/{total} ({in_eg/total*100:.2f}%)")
    print(f"Lambda in [{args.min_lambda}, {args.max_lambda}]: {in_lam}/{total} ({in_lam/total*100:.2f}%)")
    print(f"Xp-7d in [{args.min_xp}, {args.max_xp}]: {in_xp}/{total} ({in_xp/total*100:.2f}%)")
    print(f"All three conditions satisfied: {all_in}/{total} ({all_in/total*100:.2f}%)")

    if len(valid_smiles) > 1:
        fps = [AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(smi), 2, 2048) for smi in valid_smiles]
        sims = []
        for fp1, fp2 in combinations(fps, 2):
            sims.append(DataStructs.TanimotoSimilarity(fp1, fp2))
        avg_sim = np.mean(sims)
        diversity = 1 - avg_sim
        print(f"Average pairwise similarity: {avg_sim:.3f}, Diversity: {diversity:.3f}")
    else:
        print("Not enough valid molecules to compute diversity.")

    if args.novel_output:
        novel_data = [(smi, eg, lam, xp) for smi, eg, lam, xp in zip(valid_smiles, valid_eg, valid_lam, valid_xp)
                      if smi not in train_canon_set and args.min_eg <= eg <= args.max_eg and args.min_lambda <= lam <= args.max_lambda and args.min_xp <= xp <= args.max_xp]
        with open(args.novel_output, 'w') as f:
            f.write("SMILES\tEg\tLambda\tXp-7d\n")
            for smi, eg, lam, xp in novel_data:
                f.write(f"{smi}\t{eg:.4f}\t{lam:.4f}\t{xp:.4f}\n")
        print(f"Novel molecules (meeting all conditions) saved to: {args.novel_output}")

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
    parser.add_argument("--novel_output", type=str, default=None)
    args = parser.parse_args()
    main(args)