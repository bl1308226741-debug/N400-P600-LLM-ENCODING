#!/usr/bin/env python3
"""
Subject-level paired t-test: P600 > N400 mean R² across layers.

Uses per-subject cross-validated R² (averaged across 33 layers) as the unit of
observation, giving df = N_subjects - 1 = 21. This avoids the layer
autocorrelation problem that would inflate df in a layer-level paired t-test.

Pipeline:
  1. Global PCA (fit on all words, transform per subject)
  2. Per-subject RidgeCV (5-fold) for each layer
  3. Average R² across layers → one value per subject per component
  4. Paired t-test across subjects

Output: results_lmm/subject_level_r2.csv
"""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_score

BASE   = Path('/root/autodl-tmp/derco_pipeline')
CSV    = BASE / 'results_v3' / 'n400_p600_roi.csv'
ACT_DIR = BASE / 'llm_activations'     # shape per layer: (n_words, hidden_dim)
OUT    = BASE / 'results_lmm' / 'subject_level_r2.csv'
OUT.parent.mkdir(exist_ok=True)

N_COMPONENTS = 50
ALPHAS = [0.01, 0.1, 1, 10, 100, 1000]

print('Loading data ...')
df = pd.read_csv(CSV)
subjects = sorted(df['subject_id'].unique())
print(f'Subjects: {len(subjects)}')

# ── Load all activations ───────────────────────────────────────────────────────
print('Loading activations ...')
layer_files = sorted(ACT_DIR.glob('layer_*.npy'))
n_layers = len(layer_files)
print(f'Layers: {n_layers}')

# Stack all layers: (n_layers, n_words, hidden_dim)
all_acts = np.stack([np.load(f) for f in layer_files], axis=0)

# ── Global PCA ────────────────────────────────────────────────────────────────
print('Computing global PCA ...')
# Fit on all words pooled across layers
flat = all_acts.reshape(-1, all_acts.shape[-1])   # (n_layers * n_words, hidden)
pca = PCA(n_components=N_COMPONENTS, random_state=42)
pca.fit(flat)

# Transform each layer: (n_layers, n_words, N_COMPONENTS)
X_pca = np.stack([pca.transform(all_acts[l]) for l in range(n_layers)], axis=0)

# ── Per-subject encoding models ────────────────────────────────────────────────
print('Running per-subject encoding models ...')
records = []
ridge = RidgeCV(alphas=ALPHAS, scoring='r2')

for si, subj in enumerate(subjects):
    mask = df['subject_id'] == subj
    idx  = df.index[mask].tolist()
    y_n400 = df.loc[mask, 'n400'].values
    y_p600 = df.loc[mask, 'p600'].values
    print(f'  {subj} ({si+1}/{len(subjects)}) n={len(idx)}')

    r2_n400_layers, r2_p600_layers = [], []
    for l in range(n_layers):
        X = X_pca[l][idx]                  # (n_subj_words, N_COMPONENTS)
        r2_n = cross_val_score(ridge, X, y_n400, cv=5, scoring='r2').mean()
        r2_p = cross_val_score(ridge, X, y_p600, cv=5, scoring='r2').mean()
        r2_n400_layers.append(r2_n)
        r2_p600_layers.append(r2_p)

    mean_n400 = np.mean(r2_n400_layers)
    mean_p600 = np.mean(r2_p600_layers)
    print(f'    N400 mean R2={mean_n400:.4f}  P600={mean_p600:.4f}')
    records.append({'subject': subj, 'n400_r2': mean_n400, 'p600_r2': mean_p600})

df_out = pd.DataFrame(records)
df_out.to_csv(OUT, index=False)

# ── Paired t-test ──────────────────────────────────────────────────────────────
n400_arr = df_out['n400_r2'].values
p600_arr = df_out['p600_r2'].values
t, p = stats.ttest_rel(p600_arr, n400_arr)   # H1: P600 > N400

print('\n' + '='*50)
print('Subject-level paired t-test (P600 > N400)')
print(f'N subjects: {len(df_out)}')
print(f'Mean N400 R2: {n400_arr.mean():.4f} SD: {n400_arr.std():.4f}')
print(f'Mean P600 R2: {p600_arr.mean():.4f} SD: {p600_arr.std():.4f}')
print(f't({len(df_out)-1}) = {t:.3f}   p = {p:.2e}')
print('='*50)
print(f'Saved: {OUT}')
