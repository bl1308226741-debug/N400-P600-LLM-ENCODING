#!/usr/bin/env python3
"""
Subject-level paired t-test for Mistral-7B control analysis.

Same pipeline as derco/subject_level_ttest.py but loads Mistral-7B activations.
Mistral-7B has the same 33-layer architecture as Llama 3.1 8B, so finding a
reversed pattern (N400 > P600) rules out an architectural confound.

Expected result: t(21) < 0 (N400 > P600), contrasting with Llama (t > 0).
"""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_score

BASE    = Path('/root/autodl-tmp/derco_pipeline')
CSV     = BASE / 'results_v3' / 'n400_p600_roi.csv'
ACT_DIR = BASE / 'llm_activations_mistral'   # Mistral activations
OUT     = BASE / 'results_lmm' / 'mistral_subject_level_r2.csv'
OUT.parent.mkdir(exist_ok=True)

N_COMPONENTS = 50
ALPHAS = [0.01, 0.1, 1, 10, 100, 1000]

print('Loading data ...')
df = pd.read_csv(CSV)
subjects = sorted(df['subject_id'].unique())
print(f'Subjects: {len(subjects)}')

print('Loading Mistral activations ...')
layer_files = sorted(ACT_DIR.glob('layer_*.npy'))
n_layers = len(layer_files)
print(f'Layers: {n_layers}')

all_acts = np.stack([np.load(f) for f in layer_files], axis=0)

print('Global PCA ...')
flat = all_acts.reshape(-1, all_acts.shape[-1])
pca  = PCA(n_components=N_COMPONENTS, random_state=42)
pca.fit(flat)
X_pca = np.stack([pca.transform(all_acts[l]) for l in range(n_layers)], axis=0)

print('Per-subject encoding models ...')
records = []
ridge = RidgeCV(alphas=ALPHAS, scoring='r2')

for si, subj in enumerate(subjects):
    mask = df['subject_id'] == subj
    idx  = df.index[mask].tolist()
    y_n400 = df.loc[mask, 'n400'].values
    y_p600 = df.loc[mask, 'p600'].values

    r2_n400_layers, r2_p600_layers = [], []
    for l in range(n_layers):
        X   = X_pca[l][idx]
        r2_n = cross_val_score(ridge, X, y_n400, cv=5, scoring='r2').mean()
        r2_p = cross_val_score(ridge, X, y_p600, cv=5, scoring='r2').mean()
        r2_n400_layers.append(r2_n)
        r2_p600_layers.append(r2_p)

    mean_n400 = np.mean(r2_n400_layers)
    mean_p600 = np.mean(r2_p600_layers)
    print(f'  {subj}: N400={mean_n400:.4f} P600={mean_p600:.4f}')
    records.append({'subject': subj, 'n400_r2': mean_n400, 'p600_r2': mean_p600})

df_out = pd.DataFrame(records)
df_out.to_csv(OUT, index=False)

n400_arr = df_out['n400_r2'].values
p600_arr = df_out['p600_r2'].values
t, p = stats.ttest_rel(n400_arr, p600_arr)   # H1: N400 > P600 for Mistral

print('\n' + '='*50)
print('Mistral subject-level paired t (N400 > P600)')
print(f'N: {len(df_out)}')
print(f'Mean N400: {n400_arr.mean():.4f} SD: {n400_arr.std():.4f}')
print(f'Mean P600: {p600_arr.mean():.4f} SD: {p600_arr.std():.4f}')
print(f't({len(df_out)-1}) = {t:.3f}   p = {p}')
print('='*50)
