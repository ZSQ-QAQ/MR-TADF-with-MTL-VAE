# generate_multitask.py
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import pickle
from rdkit import Chem
from rdkit.Chem import AllChem
from collections import OrderedDict
import model.NPVAE as NPVAE
import argparse
import warnings
import os

def main(args):
    warnings.simplefilter('ignore')
    with open(args.prepared_path + "/input_data/labels", "rb") as f:
        labels = pickle.load(f)

    model = NPVAE.Chem_VAE(args.x_size, args.h_size, args.mid_size, args.z_dim,
                           0, len(labels), args.max_iter, labels,
                           None, None, None, None, None,
                           args.device, "test", test3D=True)

    load_path = args.load_path + '/model.iter-{}'.format(args.load_epoch)
    state_dict = torch.load(load_path, map_location=args.device)
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        name = k.replace('module.', '')
        new_state_dict[name] = v
    model.load_state_dict(new_state_dict)
    model.eval().to(args.device)

    with open(args.save_path + "/z_list.pkl", "rb") as f:
        z_list = pickle.load(f)
    with open(args.save_path + "/pred_eg_list.pkl", "rb") as f:
        pred_eg_list = pickle.load(f)
    with open(args.save_path + "/pred_lam_list.pkl", "rb") as f:
        pred_lam_list = pickle.load(f)
    with open(args.save_path + "/pred_xp_list.pkl", "rb") as f:
        pred_xp_list = pickle.load(f)

    with open(args.prepared_path + "/input_data/prop_stats_eg.pkl", "rb") as f:
        stats_eg = pickle.load(f)
    with open(args.prepared_path + "/input_data/prop_stats_lambda.pkl", "rb") as f:
        stats_lam = pickle.load(f)
    with open(args.prepared_path + "/input_data/prop_stats_xp.pkl", "rb") as f:
        stats_xp = pickle.load(f)
    mean_eg, std_eg = stats_eg['mean'], stats_eg['std']
    mean_lam, std_lam = stats_lam['mean'], stats_lam['std']
    mean_xp, std_xp = stats_xp['mean'], stats_xp['std']

    seed_indices = [i for i, (e, l, x) in enumerate(zip(pred_eg_list, pred_lam_list, pred_xp_list))
                    if args.min_eg <= e <= args.max_eg and args.min_lambda <= l <= args.max_lambda and args.min_xp <= x <= args.max_xp]
    print(f"Found {len(seed_indices)} seed molecules (Eg∈[{args.min_eg},{args.max_eg}], Lambda∈[{args.min_lambda},{args.max_lambda}], Xp-7d∈[{args.min_xp},{args.max_xp}])")

    if len(seed_indices) == 0:
        print("No seed molecules found, please relax thresholds.")
        return

    num_per_seed = args.num_per_seed
    search_radius = args.search_radius
    all_generated_smiles_set = set()
    all_generated_smiles_list = []
    all_generated_eg = []
    all_generated_lam = []
    all_generated_xp = []
    all_generated_z = []
    all_generated_seed = []

    total_seeds = len(seed_indices)
    with torch.no_grad():
        for s_idx, orig_idx in enumerate(seed_indices):
            z_seed = torch.tensor(z_list[orig_idx]).to(args.device)
            for k in range(num_per_seed):
                noise = torch.randn(1, args.z_dim).to(args.device) * search_radius
                new_z = z_seed + noise

                s, _, _ = model.decoder(
                    new_z, g=None, bg=None, bg_node_list=None,
                    m_ecfp=None, z_dim=args.z_dim, h_size=args.h_size,
                    MAX_ITER=args.max_iter,
                    prop1=None, prop2=None, prop3=None, root_answer=None,
                    t_ans_list=None, b_ans_list=None, l_ans_list=None, t_id_list=None
                )

                if s is None:
                    continue
                mol = Chem.MolFromSmiles(s)
                if mol is None:
                    continue
                canon_smi = Chem.MolToSmiles(mol, canonical=True)
                if canon_smi in all_generated_smiles_set:
                    continue
                all_generated_smiles_set.add(canon_smi)

                prop_norm1 = model.prop_pred2(model.prop_pred1(new_z)).item()
                prop_norm2 = model.prop_pred2_2(model.prop_pred1_2(new_z)).item()
                prop_norm3 = model.prop_pred2_3(model.prop_pred1_3(new_z)).item()
                prop_original1 = prop_norm1 * std_eg + mean_eg
                prop_original2 = prop_norm2 * std_lam + mean_lam
                prop_original3 = prop_norm3 * std_xp + mean_xp

                if (args.min_eg <= prop_original1 <= args.max_eg and
                    args.min_lambda <= prop_original2 <= args.max_lambda and
                    args.min_xp <= prop_original3 <= args.max_xp):
                    all_generated_smiles_list.append(canon_smi)
                    all_generated_eg.append(prop_original1)
                    all_generated_lam.append(prop_original2)
                    all_generated_xp.append(prop_original3)
                    all_generated_z.append(new_z.cpu().numpy())
                    all_generated_seed.append(orig_idx)

            if (s_idx + 1) % 10 == 0:
                print(f"Processed {s_idx+1}/{total_seeds} seeds, current valid molecules: {len(all_generated_smiles_list)}")

    results = list(zip(all_generated_smiles_list, all_generated_eg, all_generated_lam, all_generated_xp, all_generated_z, all_generated_seed))
    results.sort(key=lambda x: (x[1], x[2], x[3]))
    print(f"Total generated molecules satisfying conditions: {len(results)}")

    os.makedirs(args.save_path, exist_ok=True)
    sdf_filename = args.save_path + f"/generated_Eg_{args.min_eg}_{args.max_eg}_Lambda_{args.min_lambda}_{args.max_lambda}_Xp_{args.min_xp}_{args.max_xp}.sdf"
    writer = Chem.SDWriter(sdf_filename)
    for i, (smi, eg, lam, xp, z, seed_idx) in enumerate(results):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        mol = Chem.AddHs(mol)
        try:
            AllChem.EmbedMolecule(mol, randomSeed=0)
            mol.SetProp("Eg", f"{eg:.4f}")
            mol.SetProp("Lambda", f"{lam:.4f}")
            mol.SetProp("Xp-7d", f"{xp:.4f}")
            mol.SetProp("_Name", f"GEN_{i:05d}_seed{seed_idx}")
            writer.write(mol)
        except:
            pass
    writer.close()
    print(f"SDF saved to: {sdf_filename}")

    with open(args.save_path + "/generated_smiles.txt", "w") as f:
        for smi, eg, lam, xp, _, _ in results:
            f.write(f"{smi}\t{eg:.4f}\t{lam:.4f}\t{xp:.4f}\n")
    with open(args.save_path + "/generated_data.pkl", "wb") as f:
        pickle.dump(results, f)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--smiles_path", type=str, default="../smiles_data/multi_smiles.txt")
    parser.add_argument("--prepared_path", type=str, default="../save_data")
    parser.add_argument("--load_path", type=str, default="../param_data_multitask")
    parser.add_argument("--save_path", type=str, default="../output_data_multitask")
    parser.add_argument("--load_epoch", type=int, default=400)
    parser.add_argument("--x_size", type=int, default=2048)
    parser.add_argument("--h_size", type=int, default=512)
    parser.add_argument("--mid_size", type=int, default=256)
    parser.add_argument("--z_dim", type=int, default=256)
    parser.add_argument("--max_iter", type=int, default=1000)
    parser.add_argument("--device", type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument("--min_eg", type=float, required=True)
    parser.add_argument("--max_eg", type=float, required=True)
    parser.add_argument("--min_lambda", type=float, required=True)
    parser.add_argument("--max_lambda", type=float, required=True)
    parser.add_argument("--min_xp", type=float, required=True)
    parser.add_argument("--max_xp", type=float, required=True)
    parser.add_argument("--search_radius", type=float, default=0.5)
    parser.add_argument("--num_per_seed", type=int, default=100)
    args = parser.parse_args()
    main(args)