#!/usr/bin/env python3
"""
Subject-level paired t-test: P600 > N400 mean R² across layers.

Uses per-subject cross-validated R² (averaged across layers) as the unit of
observation, giving df = N_subjects - 1 = 21. This avoids the layer
autocorrelation problem that would inflate df in a layer-level paired t-test.

Pipeline:
  1. Global PCA (fit on all words, transform per subject)
  2. Per-subject RidgeCV (5-fold) for each layer
  3. Average R² across layers → one value per subject per component
  4. Paired t-test across subjects

Output: results_lmm/subject_level_r2.csv

[FIX 2026-09-16]
  - 激活改读 article_X.pkl（与其它脚本一致；此前误读不存在的 layer_*.npy）。
  - 数据对齐改为按 (article_idx, word_pos) 匹配（此前用 CSV 行号直接索引词级矩阵，
    会错位或越界）。
  - 被试列名兼容 subject / subject_id（真实 CSV 用 subject）。
"""
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_score

BASE   = Path('/root/autodl-tmp/derco_pipeline')
CSV    = BASE / 'results_v3' / 'n400_p600_roi.csv'
ACT_DIR = BASE / 'llm_activations'
OUT    = BASE / 'results_lmm' / 'subject_level_r2.csv'
OUT.parent.mkdir(exist_ok=True)

N_COMPONENTS = 50
ALPHAS = [0.01, 0.1, 1, 10, 100, 1000]

print('Loading data ...')
df = pd.read_csv(CSV)

# [FIX] 兼容 subject / subject_id 两种列名
subj_col = 'subject' if 'subject' in df.columns else 'subject_id'
subjects = sorted(df[subj_col].unique())
print(f'Subjects: {len(subjects)}')

# ── 载入激活（article_X.pkl，与其它脚本一致） ─────────────────────────────────
print('Loading activations ...')
llm_acts = {}                       # {article_idx: {word_pos: array(n_layers, hidden)}}
for ai in range(5):
    p = ACT_DIR / f'article_{ai}.pkl'
    if p.exists():
        with open(p, 'rb') as f:
            llm_acts[ai] = pickle.load(f)['activations']
    else:
        print(f'  WARN: {p} not found, skipping')

if not llm_acts:
    raise FileNotFoundError(f'No article_*.pkl found in {ACT_DIR}')

n_layers = next(iter(next(iter(llm_acts.values())).values())).shape[0]
print(f'Layers: {n_layers}')

# ── 全局词表：按 (article_idx, word_pos) 对齐 ────────────────────────────────
keys = (df[['article_idx', 'word_pos']].drop_duplicates()
        .sort_values(['article_idx', 'word_pos']))
word_keys = [(int(a), int(p)) for a, p in zip(keys['article_idx'], keys['word_pos'])]
word_keys = [k for k in word_keys if k[0] in llm_acts and k[1] in llm_acts[k[0]]]
print(f'Words with activations: {len(word_keys)}')

# 堆叠每个词的激活: (n_words, n_layers, hidden)
acts_all = np.stack([llm_acts[a][p] for a, p in word_keys], axis=0)
key_to_idx = {k: i for i, k in enumerate(word_keys)}

# ── 全局 PCA（在所有词上拟合）——注意：这里是"层间共享 PCA" ──────────────────
# 与 encoding_model_n400/p600.py 不同（那边每层单独 fit 一套主成分）。本脚本把
# 所有层拼在一起只 fit 一次，33 层共用同一套 50 维主成分，故本脚本报出的逐层 R²
# 与主编码脚本的逐层 R² 不可直接比较。脚本内部 N400 vs P600 用同一套 PCA，配对
# t 检验本身仍然公平。
print('Computing global PCA ...')
flat = acts_all.reshape(-1, acts_all.shape[-1])   # (n_words*n_layers, hidden)
pca = PCA(n_components=N_COMPONENTS, random_state=42)
pca.fit(flat)
# 注意：acts_all 轴序是 (词, 层, 维度)，取层要用 acts_all[:, l, :]
X_pca = np.stack([pca.transform(acts_all[:, l, :]) for l in range(n_layers)], axis=0)
print(f'  PCA done: {X_pca.shape}')

# ── 逐被试编码模型 ───────────────────────────────────────────────────────────
print('Running per-subject encoding models ...')
records = []
ridge = RidgeCV(alphas=ALPHAS, scoring='r2')

for si, subj in enumerate(subjects):
    sub = df[df[subj_col] == subj]

    # [FIX] 按 (article_idx, word_pos) 匹配到全局词表索引（不再用行号）
    rows = []
    for a, p, y4, y6 in zip(sub['article_idx'], sub['word_pos'], sub['n400'], sub['p600']):
        k = (int(a), int(p))
        if k in key_to_idx:
            rows.append((key_to_idx[k], y4, y6))
    if len(rows) < 10:
        print(f'  {subj}: only {len(rows)} aligned words, skipping')
        continue

    idx    = [r[0] for r in rows]
    y_n400 = np.array([r[1] for r in rows])
    y_p600 = np.array([r[2] for r in rows])

    r2_n400_layers, r2_p600_layers = [], []
    for l in range(n_layers):
        X = X_pca[l][idx]                  # (n_subj_words, N_COMPONENTS)
        r2_n = cross_val_score(ridge, X, y_n400, cv=5, scoring='r2').mean()
        r2_p = cross_val_score(ridge, X, y_p600, cv=5, scoring='r2').mean()
        r2_n400_layers.append(r2_n)
        r2_p600_layers.append(r2_p)

    mean_n400 = np.mean(r2_n400_layers)
    mean_p600 = np.mean(r2_p600_layers)
    print(f'  {subj} ({si+1}/{len(subjects)}) n={len(idx)}  '
          f'N400 R2={mean_n400:.4f}  P600={mean_p600:.4f}')
    records.append({'subject': subj, 'n400_r2': mean_n400, 'p600_r2': mean_p600})

if len(records) < 2:
    raise RuntimeError('Too few subjects with aligned data; check activations/CSV.')
df_out = pd.DataFrame(records)
df_out.to_csv(OUT, index=False)

# ── 配对 t 检验 ──────────────────────────────────────────────────────────────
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
