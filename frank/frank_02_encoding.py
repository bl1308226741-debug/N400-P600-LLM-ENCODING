#!/usr/bin/env python3
"""
02_frank_n400_encoding.py
N400 encoding model for Frank et al. (2015).
Methodology identical to DERCo encoding_model_v2.py:
  Global PCA(50) + 5-fold nested CV + RidgeCV + permutation(10000) + bootstrap(1000) + FDR
Groups: all / low / medium / high (based on cloze probability)
Output: frank_pipeline/results_n400_encoding/
"""

import os, time, pickle
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import KFold, GroupKFold
from sklearn.metrics import r2_score
from statsmodels.stats.multitest import fdrcorrection
from joblib import Parallel, delayed
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE    = Path('/root/autodl-tmp/frank_pipeline')
DATA    = BASE / 'data'
ACT_DIR = BASE / 'llm_activations'
OUT_DIR = BASE / 'results_n400_encoding'
OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT    = OUT_DIR / 'frank_n400_checkpoint.pkl'

N_PERM   = 10_000
N_BOOT   = 1_000
N_COMP   = 50
CV_FOLDS = 5
ALPHAS   = [0.01, 0.1, 1, 10, 100, 1000]
SEED     = 42
GROUPS   = ['all', 'low', 'medium', 'high']

# ── Load ERP data ────────────────────────────────────────────────
csv_path = DATA / 'frank_erp_grand.csv'
if not csv_path.exists():
    raise FileNotFoundError(f'Run 00_prepare_frank.py first: {csv_path}')

print('Loading Frank N400 data ...')
df = pd.read_csv(csv_path)
print(f'  {len(df)} words, columns: {list(df.columns)}')

sent_col  = 'sentence_id' if 'sentence_id' in df.columns else df.columns[0]
pos_col   = 'word_pos'    if 'word_pos'    in df.columns else df.columns[1]
level_col = 'level'       if 'level'       in df.columns else None

# ── Load activations ─────────────────────────────────────────────
acts_path = ACT_DIR / 'all_words_acts.pkl'
if not acts_path.exists():
    raise FileNotFoundError(f'Run 01_extract_activations_frank.py first: {acts_path}')

print('Loading activations ...')
t0 = time.time()
with open(acts_path, 'rb') as f:
    acts_data = pickle.load(f)

meta_list = acts_data['meta']    # list of {'sentence_id', 'word_pos', 'word'}
acts_3d   = acts_data['activations'].astype(np.float32)  # (n_words, 33, 4096)
print(f'  activations: {acts_3d.shape}  ({time.time()-t0:.1f}s)')

# ── Align ERP data with activations ─────────────────────────────
# Join on (sentence_id, word_pos)
df_acts = pd.DataFrame(meta_list)
df_acts['__sent'] = df_acts['sentence_id'].astype(int)
df_acts['__pos']  = df_acts['word_pos'].astype(int)

df_erp = df.copy()
df_erp['__sent'] = df_erp[sent_col].astype(int)
df_erp['__pos']  = df_erp[pos_col].astype(int)

merged = df_acts.merge(df_erp, on=['__sent', '__pos'], how='inner')
print(f'  Aligned: {len(merged)} words (of {len(df_acts)} activations, {len(df_erp)} ERP rows)')

# Keep only rows that have valid n400
merged = merged.dropna(subset=['n400'])
keep_idx = merged.index.tolist()

# Map back to activation indices
idx_in_acts = [df_acts[
    (df_acts['__sent'] == merged.loc[i, '__sent']) &
    (df_acts['__pos']  == merged.loc[i, '__pos'])
].index[0] for i in keep_idx]

acts_aligned = acts_3d[idx_in_acts]  # (n_aligned, 33, 4096)
n_words = len(merged)
print(f'  Final aligned words: {n_words}')

y_all  = merged['n400'].values.astype(np.float64)
levels = merged[level_col].values if level_col else np.array(['all'] * n_words)

masks = {
    'all':    np.ones(n_words, dtype=bool),
    'low':    levels == 'low',
    'medium': levels == 'medium',
    'high':   levels == 'high',
}
print(f'  Groups: { {g: int(m.sum()) for g, m in masks.items()} }')

# Transpose to (n_layers, n_words, 4096)
acts_by_layer = acts_aligned.transpose(1, 0, 2)
n_layers = acts_by_layer.shape[0]
print(f'  Layers: {n_layers}')

# ── Global PCA per layer ─────────────────────────────────────────
print(f'\nPre-computing PCA({N_COMP}) per layer ...')
t0 = time.time()
Xr_dict = {}
y_dict  = {g: y_all[masks[g]] for g in GROUPS}

for l in range(n_layers):
    X_l = acts_by_layer[l].astype(np.float64)
    pca = PCA(n_components=min(N_COMP, X_l.shape[1], n_words - 1),
              random_state=SEED)
    pca.fit(X_l)
    Xr_dict[(l, 'all')] = pca.transform(X_l).astype(np.float32)
    for g in ['low', 'medium', 'high']:
        Xr_dict[(l, g)] = pca.transform(
            acts_by_layer[l][masks[g]].astype(np.float64)
        ).astype(np.float32)

del acts_by_layer, acts_aligned, acts_3d
print(f'  PCA done in {time.time()-t0:.1f}s')

# ── Checkpoint ───────────────────────────────────────────────────
if CKPT.exists():
    print('\nLoading checkpoint ...')
    with open(CKPT, 'rb') as f:
        saved = pickle.load(f)
    results_list = saved['results_list']
    done_keys    = {(r['layer'], r['group']) for r in results_list}
    print(f'  {len(done_keys)}/{n_layers * len(GROUPS)} done')
else:
    results_list, done_keys = [], set()


# ── Worker (identical to DERCo encoding_model_v2.py) ─────────────
def run_task(l, g, Xr, y, seed, N_PERM, N_BOOT, ALPHAS, CV_FOLDS):
    import numpy as np
    from sklearn.linear_model import Ridge, RidgeCV
    from sklearn.model_selection import KFold, GroupKFold
    from sklearn.metrics import r2_score
    from scipy import stats

    Xr  = Xr.astype(np.float64)
    n   = len(y)
    rng = np.random.default_rng(seed)

    outer_splits = list(KFold(CV_FOLDS, shuffle=True,
                               random_state=seed).split(Xr))

    # Observed R²
    fold_r2_obs = np.empty(CV_FOLDS)
    y_pred_all  = np.empty(n)
    fold_alphas = []
    for fi, (tr, te) in enumerate(outer_splits):
        rcv = RidgeCV(alphas=ALPHAS, cv=CV_FOLDS)
        rcv.fit(Xr[tr], y[tr])
        fold_alphas.append(rcv.alpha_)
        y_pred_all[te]  = rcv.predict(Xr[te])
        fold_r2_obs[fi] = r2_score(y[te], y_pred_all[te])
    r2_obs = fold_r2_obs.mean()
    r_obs  = float(np.corrcoef(y, y_pred_all)[0, 1])

    # Permutation test
    fold_ridges = [Ridge(alpha=a) for a in fold_alphas]
    perm_r2 = np.empty(N_PERM)
    for pi in range(N_PERM):
        yp = y[rng.permutation(n)]
        fold_r2_pi = np.empty(CV_FOLDS)
        for fi, (tr, te) in enumerate(outer_splits):
            fold_ridges[fi].fit(Xr[tr], yp[tr])
            fold_r2_pi[fi] = r2_score(yp[te], fold_ridges[fi].predict(Xr[te]))
        perm_r2[pi] = fold_r2_pi.mean()
    pval_r2 = (np.sum(perm_r2 >= r2_obs) + 1) / (N_PERM + 1)

    # Bootstrap CI
    boot_r2 = np.empty(N_BOOT)
    for bi in range(N_BOOT):
        idx = rng.choice(n, n, replace=True)
        if len(np.unique(idx)) < CV_FOLDS + 1:
            boot_r2[bi] = np.nan
            continue
        yb, Xrb  = y[idx], Xr[idx]
        # Group by original index: bootstrap copies must not straddle folds.
        b_splits = list(GroupKFold(CV_FOLDS).split(Xrb, groups=idx))
        fold_r2_b = np.empty(CV_FOLDS)
        for fi2, (tr, te) in enumerate(b_splits):
            ridge_b = Ridge(alpha=fold_alphas[fi2 % CV_FOLDS])
            ridge_b.fit(Xrb[tr], yb[tr])
            fold_r2_b[fi2] = r2_score(yb[te], ridge_b.predict(Xrb[te]))
        boot_r2[bi] = fold_r2_b.mean()

    ci_low  = float(np.nanpercentile(boot_r2, 2.5))
    ci_high = float(np.nanpercentile(boot_r2, 97.5))
    _, pval_r = stats.pearsonr(y, y_pred_all)

    return dict(layer=l, group=g,
                r2=r2_obs, r=r_obs,
                pval_r2=pval_r2, pval_r=float(pval_r),
                perm_r2=perm_r2,
                boot_r2=boot_r2,
                boot_r2_ci=(ci_low, ci_high),
                fold_alphas=fold_alphas, n=n)


# ── Dispatch ─────────────────────────────────────────────────────
tasks = [(l, g) for l in range(n_layers) for g in GROUPS
         if (l, g) not in done_keys]
print(f'\nDispatching {len(tasks)} tasks ...')
t_run = time.time()

new_results = Parallel(n_jobs=-1, verbose=5)(
    delayed(run_task)(
        l, g, Xr_dict[(l, g)], y_dict[g],
        SEED + l * 10 + GROUPS.index(g),
        N_PERM, N_BOOT, ALPHAS, CV_FOLDS
    )
    for l, g in tasks
)

results_list.extend(new_results)
print(f'\nAll tasks done in {(time.time() - t_run) / 60:.1f} min')
with open(CKPT, 'wb') as f:
    pickle.dump({'results_list': results_list}, f)

# ── Organise + FDR ───────────────────────────────────────────────
res    = {g: {} for g in GROUPS}
for r in results_list:
    res[r['group']][r['layer']] = r
layers = np.arange(n_layers)

rej, pv_fdr = {}, {}
for g in GROUPS:
    pv = np.array([res[g][l]['pval_r2'] for l in layers])
    rej[g], pv_fdr[g] = fdrcorrection(pv, alpha=0.05)

# ── Group contrasts ───────────────────────────────────────────────
contrast_pairs   = [('high', 'low'), ('high', 'medium'), ('medium', 'low')]
contrast_results = {}

for g1, g2 in contrast_pairs:
    obs_diffs, pvals, ci_ls, ci_hs = [], [], [], []
    for l in layers:
        b1, b2    = res[g1][l]['boot_r2'], res[g2][l]['boot_r2']
        diff_dist = b1 - b2
        obs_d     = res[g1][l]['r2'] - res[g2][l]['r2']
        centered  = diff_dist - diff_dist.mean()
        pval      = max(float(np.mean(np.abs(centered) >= np.abs(obs_d))), 1 / N_BOOT)
        obs_diffs.append(obs_d)
        pvals.append(pval)
        ci_ls.append(float(np.nanpercentile(diff_dist, 2.5)))
        ci_hs.append(float(np.nanpercentile(diff_dist, 97.5)))
    rej_c, pv_c = fdrcorrection(pvals, alpha=0.05)
    contrast_results[(g1, g2)] = dict(
        obs_diff=np.array(obs_diffs), pval=np.array(pvals),
        pval_fdr=pv_c, rejected=rej_c,
        ci_low=np.array(ci_ls), ci_high=np.array(ci_hs))
    print(f'  {g1} vs {g2}: sig_layers(FDR)={[int(l) for l in layers if rej_c[l]]}')

# ── Save tables ───────────────────────────────────────────────────
rows = []
for g in GROUPS:
    for l in layers:
        r = res[g][l]
        rows.append(dict(layer=l, group=g, r2=r['r2'], r=r['r'],
                         pval_r2=r['pval_r2'], pval_r2_fdr=pv_fdr[g][l],
                         ci_low=r['boot_r2_ci'][0], ci_high=r['boot_r2_ci'][1],
                         sig_fdr=bool(rej[g][l]), n=r['n']))
pd.DataFrame(rows).to_csv(OUT_DIR / 'frank_n400_encoding_results.csv', index=False)

# ── Print summary ─────────────────────────────────────────────────
print('\n' + '=' * 60)
print('FRANK N400 ENCODING MODEL (nested CV, global PCA)')
print('Dataset: Frank et al. (2015)  --  N400 cross-dataset replication')
print('DERCo reference: N400 peak = L10, R²=0.1089')
print('=' * 60)
for g in GROUPS:
    r2s  = [res[g][l]['r2'] for l in layers]
    best = int(np.argmax(r2s))
    sigs = [int(l) for l in layers if rej[g][l]]
    print(f'  {g.upper():8s}  best=L{best:02d}  R²={r2s[best]:.4f}  '
          f'p_FDR={pv_fdr[g][best]:.4f}  sig={sigs}')

# ── Plot ──────────────────────────────────────────────────────────
COLORS = {'all': '#444444', 'low': '#2196F3', 'medium': '#FF9800', 'high': '#4CAF50'}


def _stars(p):
    if p < 0.001: return '***'
    if p < 0.01:  return '**'
    if p < 0.05:  return '*'
    return ''


fig, axes = plt.subplots(2, 1, figsize=(13, 10))
fig.subplots_adjust(hspace=0.45)

# Panel A: all words
ax = axes[0]
r2s = np.array([res['all'][l]['r2'] for l in layers])
cis = np.array([res['all'][l]['boot_r2_ci'] for l in layers])
ax.fill_between(layers, cis[:, 0], cis[:, 1], alpha=0.2, color=COLORS['all'])
ax.plot(layers, r2s, color=COLORS['all'], lw=2, marker='o', ms=4)
ax.axhline(0, color='k', lw=0.6, ls='--')
ax.axvline(10, color='red', lw=1, ls=':', alpha=0.6, label='DERCo peak (L10)')
pad = max((r2s.max() - r2s.min()) * 0.05, 0.001)
for l in layers:
    if rej['all'][l]:
        ax.text(l, r2s[l] + pad, _stars(pv_fdr['all'][l]),
                ha='center', va='bottom', fontsize=7, color='red')
ax.set(xlabel='Llama 3.1 8B Layer', ylabel='Cross-validated R²',
       title='Frank et al. (2015) — N400 Encoding Model: All Words',
       xlim=(-0.5, n_layers - 0.5))
ax.legend()
ax.set_xticks(layers[::2])

# Panel B: per cloze group
ax = axes[1]
off = {'low': 0.000, 'medium': 0.004, 'high': 0.008}
for g in ['low', 'medium', 'high']:
    r2s_g = np.array([res[g][l]['r2'] for l in layers])
    cis_g = np.array([res[g][l]['boot_r2_ci'] for l in layers])
    ax.fill_between(layers, cis_g[:, 0], cis_g[:, 1],
                    alpha=0.18, color=COLORS[g])
    ax.plot(layers, r2s_g, color=COLORS[g], lw=2, marker='o', ms=4,
            label=g.capitalize())
ax.axhline(0, color='k', lw=0.6, ls='--')
ax.axvline(10, color='red', lw=1, ls=':', alpha=0.5, label='DERCo peak (L10)')
ax.set(xlabel='Llama 3.1 8B Layer', ylabel='Cross-validated R²',
       title='Frank et al. (2015) — N400 Encoding Model by Cloze Group',
       xlim=(-0.5, n_layers - 0.5))
ax.legend(fontsize=10, loc='upper left')
ax.set_xticks(layers[::2])

fig.suptitle('Frank et al. (2015): N400 Cross-Dataset Replication\n'
             'Llama 3.1 8B Layer-wise Encoding Model',
             fontsize=12, fontweight='bold')
fig.savefig(OUT_DIR / 'frank_n400_encoding.png', dpi=150, bbox_inches='tight')
print(f'\nSaved: {OUT_DIR}/frank_n400_encoding.png')
print(f'Results table: {OUT_DIR}/frank_n400_encoding_results.csv')
print('\nDONE.')
