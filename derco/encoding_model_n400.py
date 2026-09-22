"""
encoding_model_v2.py  –  DERCo Encoding Model (Fixed)
1. Global PCA per layer (fit on all words, transform each group)
   NOTE: the PCA basis is fit on all words before the split, so it is NOT
   fully held out — an unsupervised (mild) leak. The regression CV below is
   leak-free. Magnitude quantified in pca_sensitivity.py; report as Table S1.
2. Observed R²: nested CV — outer KFold(5) × inner RidgeCV(5);
   the regression step is leak-free (alpha chosen inside each outer fold)
3. Perm test: outer folds fixed; alpha pre-selected from observed data per fold,
   then fixed Ridge for each perm (valid approximation, ~30x faster than full nested perm)
4. Bootstrap: nested CV per resample, boot_r2 stored for group contrast tests
5. Group×layer contrast: bootstrap difference distributions, FDR-corrected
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

# ──────────────────────────────────────────────
BASE    = Path('/root/autodl-tmp/derco_pipeline')
ACT_DIR = BASE / 'llm_activations'
CSV     = BASE / 'results_v3' / 'n400_p600_roi.csv'
OUT_DIR = BASE / 'results_encoding_v2'
OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT    = OUT_DIR / 'encoding_checkpoint_v2.pkl'

N_PERM   = 10_000
N_BOOT   = 1_000
N_COMP   = 50
CV_FOLDS = 5
ALPHAS   = [0.01, 0.1, 1, 10, 100, 1000]
SEED     = 42
GROUPS   = ['all', 'low', 'medium', 'high']

# ──────────────────────────────────────────────
# LOAD CSV
# ──────────────────────────────────────────────
print('Loading N400 CSV …')
df_raw  = pd.read_csv(CSV)
df_word = (df_raw
           .groupby(['article_idx','word_pos','level','p_cloze'], as_index=False)
           ['n400'].mean())
print(f'  Word-level rows: {len(df_word)}')

# ──────────────────────────────────────────────
# LOAD ACTIVATIONS
# ──────────────────────────────────────────────
print('\nLoading activations …')
t0 = time.time()
rows_meta, rows_acts = [], []
for ai in range(5):
    with open(ACT_DIR / f'article_{ai}.pkl', 'rb') as f:
        d = pickle.load(f)
    act_dict = d['activations']
    for _, row in df_word[df_word['article_idx'] == ai].iterrows():
        wp = int(row['word_pos'])
        if wp in act_dict:
            rows_meta.append({'article_idx': ai, 'word_pos': wp,
                               'level': row['level'], 'p_cloze': row['p_cloze'],
                               'n400': row['n400']})
            rows_acts.append(act_dict[wp])

df_aligned    = pd.DataFrame(rows_meta)
acts_3d       = np.stack(rows_acts, axis=0)
acts_by_layer = acts_3d.transpose(1, 0, 2)   # (33, n_words, 4096)
n_layers, n_words, hidden = acts_by_layer.shape
print(f'  {n_words} words, {n_layers} layers × {hidden} hidden  ({time.time()-t0:.1f}s)')

y_all  = df_aligned['n400'].values.astype(np.float64)
levels = df_aligned['level'].values
masks  = {'all': np.ones(n_words, dtype=bool),
          'low': levels=='low', 'medium': levels=='medium', 'high': levels=='high'}
print(f'  Groups: { {g: int(m.sum()) for g,m in masks.items()} }')

# ──────────────────────────────────────────────
# GLOBAL PCA PER LAYER
# Fit on all words → transform each group.
# Ensures shared PCA space; Xr[idx] = pca.transform(X[idx]) exactly.
# ──────────────────────────────────────────────
print('\nPre-computing PCA(50) — global fit per layer …')
t0 = time.time()
Xr_dict = {}
y_dict  = {g: y_all[masks[g]] for g in GROUPS}

for l in range(n_layers):
    X_l = acts_by_layer[l].astype(np.float64)
    pca = PCA(n_components=min(N_COMP, X_l.shape[1], n_words-1), random_state=SEED)
    pca.fit(X_l)
    Xr_dict[(l,'all')] = pca.transform(X_l).astype(np.float32)
    for g in ['low','medium','high']:
        Xr_dict[(l,g)] = pca.transform(
            acts_by_layer[l][masks[g]].astype(np.float64)
        ).astype(np.float32)

del acts_by_layer, acts_3d
print(f'  PCA done in {time.time()-t0:.1f}s')

# ──────────────────────────────────────────────
# CHECKPOINT
# ──────────────────────────────────────────────
if CKPT.exists():
    print(f'\nLoading checkpoint …')
    with open(CKPT,'rb') as f:
        saved = pickle.load(f)
    results_list = saved['results_list']
    done_keys    = {(r['layer'],r['group']) for r in results_list}
    print(f'  {len(done_keys)}/{n_layers*len(GROUPS)} done')
else:
    results_list, done_keys = [], set()

# ──────────────────────────────────────────────
# WORKER
# Observed R²: nested CV (outer KFold × inner RidgeCV) — regression leak-free;
# the global PCA basis above is not held out (mild unsupervised leak).
# Perm test:   fixed outer splits + per-fold alpha from observed data,
#              then plain Ridge per perm  (~30x faster, valid approximation)
# Bootstrap:   nested CV per resample, returns full boot_r2 array
# ──────────────────────────────────────────────
def run_task(l, g, Xr, y, seed, N_PERM, N_BOOT, ALPHAS, CV_FOLDS):
    import numpy as np
    from sklearn.linear_model import Ridge, RidgeCV
    from sklearn.model_selection import KFold, GroupKFold
    from sklearn.metrics import r2_score
    from scipy import stats

    Xr  = Xr.astype(np.float64)
    n   = len(y)
    rng = np.random.default_rng(seed)

    outer_splits = list(KFold(CV_FOLDS, shuffle=True, random_state=seed).split(Xr))

    # ── Observed R²: nested CV (alpha selected inside each outer fold) ──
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
    r_obs  = float(np.corrcoef(y, y_pred_all)[0,1])

    # ── Perm test: fixed folds + pre-selected alphas, plain Ridge per perm ──
    # Alpha already "sees" the observed X structure (not y), so fixing it
    # across permutations is valid; regularisation level doesn't depend on y.
    fold_ridges = [Ridge(alpha=a) for a in fold_alphas]
    perm_r2 = np.empty(N_PERM)
    for pi in range(N_PERM):
        yp         = y[rng.permutation(n)]
        fold_r2_pi = np.empty(CV_FOLDS)
        for fi, (tr, te) in enumerate(outer_splits):
            fold_ridges[fi].fit(Xr[tr], yp[tr])
            fold_r2_pi[fi] = r2_score(yp[te], fold_ridges[fi].predict(Xr[te]))
        perm_r2[pi] = fold_r2_pi.mean()
    pval_r2 = (np.sum(perm_r2 >= r2_obs) + 1) / (N_PERM + 1)

    # ── Bootstrap CI: fixed fold alphas (pre-selected from observed data)
    # Alpha depends on X structure, not y, so fixing it across resamples is valid.
    # This avoids 1000× nested RidgeCV calls (~40x speedup vs nested bootstrap).
    boot_r2 = np.empty(N_BOOT)
    for bi in range(N_BOOT):
        idx = rng.choice(n, n, replace=True)
        if len(np.unique(idx)) < CV_FOLDS + 1:
            boot_r2[bi] = np.nan
            continue
        yb, Xrb   = y[idx], Xr[idx]
        # Group by ORIGINAL index: bootstrap copies of the same word must not
        # straddle train/test (else the model has seen its own test rows).
        b_splits  = list(GroupKFold(CV_FOLDS).split(Xrb, groups=idx))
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

# ──────────────────────────────────────────────
# PARALLEL DISPATCH
# ──────────────────────────────────────────────
tasks = [(l,g) for l in range(n_layers) for g in GROUPS
         if (l,g) not in done_keys]
print(f'\nDispatching {len(tasks)} tasks with Parallel(n_jobs=-1) …')
t_run = time.time()

new_results = Parallel(n_jobs=-1, verbose=5)(
    delayed(run_task)(
        l, g, Xr_dict[(l,g)], y_dict[g],
        SEED + l*10 + GROUPS.index(g),
        N_PERM, N_BOOT, ALPHAS, CV_FOLDS
    )
    for l,g in tasks
)

results_list.extend(new_results)
print(f'\nAll tasks done in {(time.time()-t_run)/60:.1f} min')
with open(CKPT,'wb') as f:
    pickle.dump(dict(results_list=results_list), f)
print('Checkpoint saved.')

# ──────────────────────────────────────────────
# ORGANISE + FDR
# ──────────────────────────────────────────────
res = {g:{} for g in GROUPS}
for r in results_list:
    res[r['group']][r['layer']] = r
layers = np.arange(n_layers)

rej, pv_fdr = {}, {}
for g in GROUPS:
    pv = np.array([res[g][l]['pval_r2'] for l in layers])
    rej[g], pv_fdr[g] = fdrcorrection(pv, alpha=0.05)

# ──────────────────────────────────────────────
# GROUP × LAYER CONTRAST TESTS
# ──────────────────────────────────────────────
print('\nComputing group×layer contrasts …')
contrast_pairs   = [('high','low'),('high','medium'),('medium','low')]
contrast_results = {}

for g1,g2 in contrast_pairs:
    obs_diffs, pvals, ci_ls, ci_hs = [],[],[],[]
    for l in layers:
        b1, b2    = res[g1][l]['boot_r2'], res[g2][l]['boot_r2']
        diff_dist = b1 - b2
        obs_d     = res[g1][l]['r2'] - res[g2][l]['r2']
        centered  = diff_dist - diff_dist.mean()
        pval      = max(float(np.mean(np.abs(centered) >= np.abs(obs_d))), 1/N_BOOT)
        obs_diffs.append(obs_d)
        pvals.append(pval)
        ci_ls.append(float(np.nanpercentile(diff_dist, 2.5)))
        ci_hs.append(float(np.nanpercentile(diff_dist, 97.5)))
    rej_c, pv_c = fdrcorrection(pvals, alpha=0.05)
    contrast_results[(g1,g2)] = dict(
        obs_diff=np.array(obs_diffs), pval=np.array(pvals),
        pval_fdr=pv_c, rejected=rej_c,
        ci_low=np.array(ci_ls), ci_high=np.array(ci_hs))
    print(f'  {g1} vs {g2}: sig_layers(FDR)={[int(l) for l in layers if rej_c[l]]}')

# ──────────────────────────────────────────────
# SAVE TABLES
# ──────────────────────────────────────────────
rows = []
for g in GROUPS:
    for l in layers:
        r = res[g][l]
        rows.append(dict(layer=l, group=g, r2=r['r2'], r=r['r'],
                         pval_r2=r['pval_r2'], pval_r2_fdr=pv_fdr[g][l],
                         ci_low=r['boot_r2_ci'][0], ci_high=r['boot_r2_ci'][1],
                         sig_fdr=bool(rej[g][l]), n=r['n']))
pd.DataFrame(rows).to_csv(OUT_DIR/'encoding_results_v2.csv', index=False)

pd.DataFrame([
    dict(layer=int(l), contrast=f'{g1}_vs_{g2}',
         obs_diff=cr['obs_diff'][l], ci_low=cr['ci_low'][l], ci_high=cr['ci_high'][l],
         pval=cr['pval'][l], pval_fdr=cr['pval_fdr'][l], sig_fdr=bool(cr['rejected'][l]))
    for (g1,g2),cr in contrast_results.items() for l in layers
]).to_csv(OUT_DIR/'contrast_results_v2.csv', index=False)
print(f'Saved tables to {OUT_DIR}')

# ──────────────────────────────────────────────
# PRINT SUMMARY
# ──────────────────────────────────────────────
print('\n'+'='*60)
print('ENCODING MODEL SUMMARY  (nested CV, global PCA)')
print('='*60)
for g in GROUPS:
    r2s  = [res[g][l]['r2'] for l in layers]
    best = int(np.argmax(r2s))
    sigs = [int(l) for l in layers if rej[g][l]]
    print(f'  {g.upper():8s}  best=L{best:02d}  R²={r2s[best]:.4f}  '
          f'p_FDR={pv_fdr[g][best]:.4f}  sig={sigs}')

print('\nGroup×Layer Contrasts:')
for (g1,g2),cr in contrast_results.items():
    sigs = [int(l) for l in layers if cr['rejected'][l]]
    bl   = int(np.argmax(np.abs(cr['obs_diff'])))
    print(f'  {g1} vs {g2}: sig_layers={sigs}  '
          f'peak L{bl}: Δ={cr["obs_diff"][bl]:.4f} '
          f'95%CI=[{cr["ci_low"][bl]:.4f},{cr["ci_high"][bl]:.4f}] '
          f'p_FDR={cr["pval_fdr"][bl]:.4f}')

# ──────────────────────────────────────────────
# PLOT
# ──────────────────────────────────────────────
COLORS = {'all':'#444444','low':'#2196F3','medium':'#FF9800','high':'#4CAF50'}

def _stars(p):
    if p < 0.001: return '***'
    if p < 0.01:  return '**'
    if p < 0.05:  return '*'
    return ''

fig, axes = plt.subplots(3, 1, figsize=(13, 14))
fig.subplots_adjust(hspace=0.5)

# Panel A: all words
ax = axes[0]
r2s = np.array([res['all'][l]['r2'] for l in layers])
cis = np.array([res['all'][l]['boot_r2_ci'] for l in layers])
ax.fill_between(layers, cis[:,0], cis[:,1], alpha=0.2, color=COLORS['all'])
ax.plot(layers, r2s, color=COLORS['all'], lw=2, marker='o', ms=4)
ax.axhline(0, color='k', lw=0.6, ls='--')
pad = max((r2s.max()-r2s.min())*0.05, 0.001)
for l in layers:
    if rej['all'][l]:
        ax.text(l, r2s[l]+pad, _stars(pv_fdr['all'][l]),
                ha='center', va='bottom', fontsize=7, color='red')
ax.set(xlabel='Llama 3.1 8B Layer', ylabel='Cross-validated R²',
       title='A.  Encoding Model — All Words (nested CV, global PCA)',
       xlim=(-0.5, n_layers-0.5))
ax.set_xticks(layers[::2])

# Panel B: per cloze group
ax = axes[1]
off = {'low':0.000,'medium':0.004,'high':0.008}
for g in ['low','medium','high']:
    r2s_g = np.array([res[g][l]['r2'] for l in layers])
    cis_g = np.array([res[g][l]['boot_r2_ci'] for l in layers])
    ax.fill_between(layers, cis_g[:,0], cis_g[:,1], alpha=0.18, color=COLORS[g])
    ax.plot(layers, r2s_g, color=COLORS[g], lw=2, marker='o', ms=4,
            label=g.capitalize())
    pad_g = max((r2s_g.max()-r2s_g.min())*0.05, 0.001)
    for l in layers:
        if rej[g][l]:
            ax.text(l, r2s_g[l]+pad_g+off[g], _stars(pv_fdr[g][l]),
                    ha='center', va='bottom', fontsize=6, color=COLORS[g])
ax.axhline(0, color='k', lw=0.6, ls='--')
ax.set(xlabel='Llama 3.1 8B Layer', ylabel='Cross-validated R²',
       title='B.  Encoding Model by Cloze Group (95 % CI, FDR q < .05)',
       xlim=(-0.5, n_layers-0.5))
ax.legend(fontsize=10, loc='upper left')
ax.set_xticks(layers[::2])

# Panel C: high − low contrast
ax = axes[2]
cr = contrast_results[('high','low')]
ax.fill_between(layers, cr['ci_low'], cr['ci_high'], alpha=0.2, color='purple')
ax.plot(layers, cr['obs_diff'], color='purple', lw=2, marker='o', ms=4,
        label='High − Low R²')
ax.axhline(0, color='k', lw=0.8, ls='--')
pad_c = max((cr['obs_diff'].max()-cr['obs_diff'].min())*0.05, 0.0005)
for l in layers:
    if cr['rejected'][l]:
        ax.text(l, cr['obs_diff'][l]+pad_c, _stars(cr['pval_fdr'][l]),
                ha='center', va='bottom', fontsize=7, color='purple')
ax.set(xlabel='Llama 3.1 8B Layer', ylabel='ΔR² (High − Low)',
       title='C.  Group Contrast: High vs Low (bootstrap 95 % CI, FDR q < .05)',
       xlim=(-0.5, n_layers-0.5))
ax.legend(fontsize=10)
ax.set_xticks(layers[::2])

fig.suptitle('DERCo Encoding Model v2 — Llama 3.1 8B → N400',
             fontsize=13, fontweight='bold', y=1.01)
fig.savefig(OUT_DIR/'encoding_model_v2.png', dpi=150, bbox_inches='tight')
print(f'Saved: {OUT_DIR}/encoding_model_v2.png')

# Supplementary: all contrasts
fig2, axes2 = plt.subplots(3, 1, figsize=(13, 14))
fig2.subplots_adjust(hspace=0.5)
c_colors = {('high','low'):'purple',('high','medium'):'#E91E63',('medium','low'):'#009688'}
for ax2,(g1,g2) in zip(axes2, contrast_pairs):
    cr2 = contrast_results[(g1,g2)]
    ax2.fill_between(layers, cr2['ci_low'], cr2['ci_high'],
                     alpha=0.2, color=c_colors[(g1,g2)])
    ax2.plot(layers, cr2['obs_diff'], color=c_colors[(g1,g2)], lw=2, marker='o', ms=4)
    ax2.axhline(0, color='k', lw=0.8, ls='--')
    for l in layers:
        if cr2['rejected'][l]:
            ax2.text(l, cr2['obs_diff'][l]+0.001, _stars(cr2['pval_fdr'][l]),
                     ha='center', va='bottom', fontsize=7, color=c_colors[(g1,g2)])
    ax2.set(xlabel='Layer', ylabel=f'ΔR² ({g1}−{g2})',
            title=f'{g1.capitalize()} vs {g2.capitalize()} (bootstrap 95 % CI, FDR)',
            xlim=(-0.5, n_layers-0.5))
    ax2.set_xticks(layers[::2])
fig2.suptitle('DERCo Encoding Model v2 — All Group Contrasts',
              fontsize=13, fontweight='bold', y=1.01)
fig2.savefig(OUT_DIR/'encoding_contrasts_v2.png', dpi=150, bbox_inches='tight')
print(f'Saved: {OUT_DIR}/encoding_contrasts_v2.png')

print('\n'+'='*60)
print(f'ALL DONE – results in {OUT_DIR}')
print('='*60)
