import pandas as pd
import pickle
import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

csv_path = '../data/Eg_Lamdba_xp7d_usefor_VAE.csv'
smiles_dir = '../smiles_data'
save_data_dir = '../save_data/input_data'

os.makedirs(smiles_dir, exist_ok=True)
os.makedirs(save_data_dir, exist_ok=True)

df = pd.read_csv(csv_path)
df = df[['smiles', 'Eg', 'Lambda', 'Xp-7d']].dropna()
print(f"Valid molecules: {len(df)}")

smiles_path = os.path.join(smiles_dir, 'multi_smiles.txt')
with open(smiles_path, 'w') as f:
    for smi in df['smiles']:
        f.write(smi.strip() + '\n')
print(f"SMILES saved to: {smiles_path}")

eg_raw = df['Eg'].values.astype(np.float32)
eg_mean, eg_std = eg_raw.mean(), eg_raw.std()
eg_norm = (eg_raw - eg_mean) / eg_std
with open(os.path.join(save_data_dir, 'prop_info_eg'), 'wb') as f:
    pickle.dump(eg_norm.tolist(), f)
with open(os.path.join(save_data_dir, 'prop_stats_eg.pkl'), 'wb') as f:
    pickle.dump({'mean': eg_mean, 'std': eg_std}, f)
print(f"Eg: mean={eg_mean:.4f}, std={eg_std:.4f}")

lam_raw = df['Lambda'].values.astype(np.float32)
lam_mean, lam_std = lam_raw.mean(), lam_raw.std()
lam_norm = (lam_raw - lam_mean) / lam_std
with open(os.path.join(save_data_dir, 'prop_info_lambda'), 'wb') as f:
    pickle.dump(lam_norm.tolist(), f)
with open(os.path.join(save_data_dir, 'prop_stats_lambda.pkl'), 'wb') as f:
    pickle.dump({'mean': lam_mean, 'std': lam_std}, f)
print(f"Lambda: mean={lam_mean:.4f}, std={lam_std:.4f}")

xp_raw = df['Xp-7d'].values.astype(np.float32)
xp_mean, xp_std = xp_raw.mean(), xp_raw.std()
xp_norm = (xp_raw - xp_mean) / xp_std
with open(os.path.join(save_data_dir, 'prop_info_xp'), 'wb') as f:
    pickle.dump(xp_norm.tolist(), f)
with open(os.path.join(save_data_dir, 'prop_stats_xp.pkl'), 'wb') as f:
    pickle.dump({'mean': xp_mean, 'std': xp_std}, f)
print(f"Xp-7d: mean={xp_mean:.4f}, std={xp_std:.4f}")