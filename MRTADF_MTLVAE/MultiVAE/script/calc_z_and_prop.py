# calc_z_and_prop.py (3-head version)
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import pickle
from torch.utils.data import DataLoader
import dgl
import model.NPVAE as NPVAE
from collections import OrderedDict
import argparse
import warnings
import os

def collate(samples):
    graphs, bg, bg_node, m_ecfp, smiles, feats, prop1, prop2, prop3, root_answer, topo_ans_list, bond_ans_list, label_ans_list, target_id_list = map(list, zip(*samples))
    batched_graph = dgl.batch(graphs)
    return batched_graph, bg, bg_node, m_ecfp, smiles, feats, prop1, prop2, prop3, root_answer, topo_ans_list, bond_ans_list, label_ans_list, target_id_list

def main(args):
    warnings.simplefilter('ignore')
    with open(args.smiles_path) as f:
        all_smiles = [line.strip() for line in f]
    with open(args.prepared_path + "/input_data/graphs", "rb") as f:
        graphs = pickle.load(f)
    with open(args.prepared_path + "/input_data/ecfp_list3D", "rb") as f:
        ecfp_list3D = pickle.load(f)
    with open(args.prepared_path + "/input_data/labels", "rb") as f:
        labels = pickle.load(f)

    # 构建 dataset：每个样本包含 14 个元素（三个性质占位 None）
    dataset = []
    for i in range(len(graphs)):
        dataset.append((graphs[i], None, None, ecfp_list3D[i],
                        all_smiles[i], graphs[i].ndata['ecfp'],
                        None, None, None,  # prop1, prop2, prop3
                        None, None, None, None, None))  # root_answer, topo_ans_list, bond_ans_list, label_ans_list, target_id_list
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate)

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

    # 加载统计量
    with open(args.prepared_path + "/input_data/prop_stats_eg.pkl", "rb") as f:
        stats_eg = pickle.load(f)
    with open(args.prepared_path + "/input_data/prop_stats_lambda.pkl", "rb") as f:
        stats_lam = pickle.load(f)
    with open(args.prepared_path + "/input_data/prop_stats_xp.pkl", "rb") as f:
        stats_xp = pickle.load(f)
    mean_eg, std_eg = stats_eg['mean'], stats_eg['std']
    mean_lam, std_lam = stats_lam['mean'], stats_lam['std']
    mean_xp, std_xp = stats_xp['mean'], stats_xp['std']

    z_list = []
    pred_eg_list = []
    pred_lam_list = []
    pred_xp_list = []
    with torch.no_grad():
        for i, (g, bg, bg_node, m_ecfp, smiles, feats, prop1, prop2, prop3, root_answer,
                topo_ans_list, bond_ans_list, label_ans_list, target_id_list) in enumerate(loader):
            g = g.to(args.device)
            n = g.number_of_nodes()
            h = torch.zeros((n, args.h_size)).to(args.device)
            c = torch.zeros((n, args.h_size)).to(args.device)
            m_ecfp = m_ecfp[0].to(args.device)

            z, mean_z, log_var = model.encoder(g, m_ecfp, smiles, None, h, c)
            prop_norm1 = model.prop_pred2(model.prop_pred1(z)).squeeze().item()
            prop_norm2 = model.prop_pred2_2(model.prop_pred1_2(z)).squeeze().item()
            prop_norm3 = model.prop_pred2_3(model.prop_pred1_3(z)).squeeze().item()
            prop_original1 = prop_norm1 * std_eg + mean_eg
            prop_original2 = prop_norm2 * std_lam + mean_lam
            prop_original3 = prop_norm3 * std_xp + mean_xp

            z_list.append(z.cpu().numpy())
            pred_eg_list.append(prop_original1)
            pred_lam_list.append(prop_original2)
            pred_xp_list.append(prop_original3)

            if (i+1) % 100 == 0:
                print(f"Processed {i+1} molecules")

    os.makedirs(args.save_path, exist_ok=True)
    with open(args.save_path + "/z_list.pkl", "wb") as f:
        pickle.dump(z_list, f)
    with open(args.save_path + "/pred_eg_list.pkl", "wb") as f:
        pickle.dump(pred_eg_list, f)
    with open(args.save_path + "/pred_lam_list.pkl", "wb") as f:
        pickle.dump(pred_lam_list, f)
    with open(args.save_path + "/pred_xp_list.pkl", "wb") as f:
        pickle.dump(pred_xp_list, f)
    print("Saved z_list, pred_eg_list, pred_lam_list, pred_xp_list")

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
    parser.add_argument("--max_iter", type=int, default=500)
    parser.add_argument("--device", type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    main(args)