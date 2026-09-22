"""
p600_encoding_model.py  —  DERCo P600 Encoding Model
Mirrors encoding_model_v2.py (global PCA + nested CV) but targets word-level P600.
group=all only; 1000-perm test; N400 results read from existing CSV for comparison.
"""

import pickle, time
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

BASE    = Path('/root/autodl-tmp/derco_pipeline')
ACT_DIR = BASE / 'llm_activations'
CSV     = BASE / 'results_v3' / 'n400_p600_roi.csv'
N400_CSV = BASE / 'results_encoding_v2' / 'encoding_results_v2.csv'
OUT_DIR = BASE / 'results_p600_encoding_v2'
OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT    = OUT_DIR / 'p600_encoding_ckpt_v2.pkl'

N_PERM   = 10_000
N_BOOT   = 1_000
N_COMP   = 50
CV_FOLDS = 5
ALPHAS   = [0.01, 0.1, 1, 10, 100, 1000]
SEED     = 42

# ──────────────────────────────────────────────
# LOAD CSV  →  word-level mean N400 and P600
# ──────────────────────────────────────────────
print('Loading CSV …')
df_raw  = pd.read_csv(CSV)
df_word = (df_raw
           .groupby(['article_idx','word_pos','level','p_cloze'], as_index=False)
           [['n400','p600']].mean())
print(f'  Word-level rows: {len(df_word)}')

# ──────────────────────────────────────────────
# LOAD ACTIVATIONS + ALIGN
# ──────────────────────────────────────────────
print('Loading activations …')
t0 = time.time()
rows_meta, rows_acts = [], []
for ai in range(5):
    with open(ACT_DIR / f'article_{ai}.pkl','rb') as f:
        d = pickle.load(f)
    act_dict = d['activations']
    for _, row in df_word[df_word['article_idx']==ai].iterrows():
        wp = int(row['word_pos'])
        if wp in act_dict:
            rows_meta.append({'n400': row['n400'], 'p600': row['p600']})
            rows_acts.append(act_dict[wp])

df_aligned    = pd.DataFrame(rows_meta)
acts_3d       = np.stack(rows_acts, axis=0)
acts_by_layer = acts_3d.transpose(1, 0, 2)   # (33, n_words, 4096)
n_layers, n_words, _ = acts_by_layer.shape
y_p600 = df_aligned['p600'].values.astype(np.float64)
print(f'  {n_words} words, {n_layers} layers  ({time.time()-t0:.1f}s)')

# ──────────────────────────────────────────────
# GLOBAL PCA PER LAYER  (fit on all words)
# ──────────────────────────────────────────────
print('Pre-computing PCA(50) — global fit per layer …')
t0 = time.time()
Xr_list = []   # index l → (n_words, n_comp) float32
for l in range(n_layers):
    X_l = acts_by_layer[l].astype(np.float64)
    pca = PCA(n_components=min(N_COMP, X_l.shape[1], n_words-1), random_state=SEED)
    Xr_list.append(pca.fit_transform(X_l).astype(np.float32))
del acts_by_layer, acts_3d
print(f'  PCA done in {time.time()-t0:.1f}s')

# ──────────────────────────────────────────────
# CHECKPOINT
# ──────────────────────────────────────────────
if CKPT.exists():
    with open(CKPT,'rb') as f:
        saved = pickle.load(f)
    results_list = saved['results_list']
    done_layers  = {r['layer'] for r in results_list}
    print(f'Checkpoint: {len(done_layers)}/{n_layers} layers done')
else:
    results_list, done_layers = [], set()

# ──────────────────────────────────────────────
# WORKER  —  nested CV observed, fixed-alpha perm test, nested CV bootstrap
# ──────────────────────────────────────────────
def run_layer(l, Xr, y, seed, N_PERM, N_BOOT, ALPHAS, CV_FOLDS):
    import numpy as np
    from sklearn.linear_model import Ridge, RidgeCV
    from sklearn.model_selection import KFold, GroupKFold
    from sklearn.metrics import r2_score
    from scipy import stats

    Xr  = Xr.astype(np.float64)
    n   = len(y)
    rng = np.random.default_rng(seed)

    outer_splits = list(KFold(CV_FOLDS, shuffle=True, random_state=seed).split(Xr))

    # Observed: nested CV
    y_pred   = np.empty(n)
    fold_r2  = np.empty(CV_FOLDS)
    fold_alphas = []
    for fi, (tr, te) in enumerate(outer_splits):
        rcv = RidgeCV(alphas=ALPHAS, cv=CV_FOLDS)
        rcv.fit(Xr[tr], y[tr])
        fold_alphas.append(rcv.alpha_)
        y_pred[te]  = rcv.predict(Xr[te])
        fold_r2[fi] = r2_score(y[te], y_pred[te])
    r2_obs = fold_r2.mean()
    r_obs  = float(np.corrcoef(y, y_pred)[0,1])

    # Perm test: fixed splits + pre-selected alphas
    fold_ridges = [Ridge(alpha=a) for a in fold_alphas]
    perm_r2 = np.empty(N_PERM)
    for pi in range(N_PERM):
        yp = y[rng.permutation(n)]
        fp = np.empty(CV_FOLDS)
        for fi, (tr, te) in enumerate(outer_splits):
            fold_ridges[fi].fit(Xr[tr], yp[tr])
            fp[fi] = r2_score(yp[te], fold_ridges[fi].predict(Xr[te]))
        perm_r2[pi] = fp.mean()
    pval_r2 = (np.sum(perm_r2 >= r2_obs) + 1) / (N_PERM + 1)

    # Bootstrap CI: fixed alpha per fold
    boot_r2 = np.empty(N_BOOT)
    for bi in range(N_BOOT):
        idx = rng.choice(n, n, replace=True)
        if len(np.unique(idx)) < CV_FOLDS + 1:
            boot_r2[bi] = np.nan; continue
        yb, Xrb = y[idx], Xr[idx]
        fb = np.empty(CV_FOLDS)
        # Group by original index: bootstrap copies must not straddle folds.
        for fi2, (tr, te) in enumerate(
                GroupKFold(CV_FOLDS).split(Xrb, groups=idx)):
            ridge_b = Ridge(alpha=fold_alphas[fi2 % CV_FOLDS])
            ridge_b.fit(Xrb[tr], yb[tr])
            fb[fi2] = r2_score(yb[te], ridge_b.predict(Xrb[te]))
        boot_r2[bi] = fb.mean()
    ci_low  = float(np.nanpercentile(boot_r2, 2.5))
    ci_high = float(np.nanpercentile(boot_r2, 97.5))
    _, pval_r = stats.pearsonr(y, y_pred)

    return dict(layer=l, r2=r2_obs, r=r_obs,
                pval_r2=pval_r2, pval_r=float(pval_r),
                boot_r2_ci=(ci_low, ci_high), n=n)

# ──────────────────────────────────────────────
# PARALLEL DISPATCH
# ──────────────────────────────────────────────
tasks = [l for l in range(n_layers) if l not in done_layers]
print(f'\nDispatching {len(tasks)} layers with Parallel(n_jobs=-1) …')
t_run = time.time()

new_results = Parallel(n_jobs=-1, verbose=5)(
    delayed(run_layer)(
        l, Xr_list[l], y_p600,
        SEED + l, N_PERM, N_BOOT, ALPHAS, CV_FOLDS
    )
    for l in tasks
)
results_list.extend(new_results)
print(f'Done in {(time.time()-t_run)/60:.1f} min')

with open(CKPT,'wb') as f:
    pickle.dump(dict(results_list=results_list), f)

# ──────────────────────────────────────────────
# FDR + SUMMARY TABLE
# ──────────────────────────────────────────────
res = {r['layer']: r for r in results_list}
layers = np.arange(n_layers)

pvals = np.array([res[l]['pval_r2'] for l in layers])
rej, pv_fdr = fdrcorrection(pvals, alpha=0.05)

rows = []
for l in layers:
    r = res[l]
    rows.append(dict(layer=l,
                     r2=r['r2'], r=r['r'],
                     pval_r2=r['pval_r2'], pval_r2_fdr=pv_fdr[l],
                     ci_low=r['boot_r2_ci'][0], ci_high=r['boot_r2_ci'][1],
                     sig_fdr=bool(rej[l])))
df_p600 = pd.DataFrame(rows)
df_p600.to_csv(OUT_DIR / 'p600_encoding_results_v2.csv', index=False)
print(f'Saved: {OUT_DIR}/p600_encoding_results_v2.csv')

# ──────────────────────────────────────────────
# LOAD N400 RESULTS
# ──────────────────────────────────────────────
df_n400 = pd.read_csv(N400_CSV)
df_n400 = df_n400[df_n400['group']=='all'].sort_values('layer').reset_index(drop=True)
n400_r2   = df_n400['r2'].values
n400_cil  = df_n400['ci_low'].values
n400_cih  = df_n400['ci_high'].values
n400_sig  = df_n400['sig_fdr'].values.astype(bool)
n400_pfdr = df_n400['pval_r2_fdr'].values

# ──────────────────────────────────────────────
# PLOT  —  side-by-side N400 vs P600
# ──────────────────────────────────────────────
p600_r2  = df_p600['r2'].values
p600_cil = df_p600['ci_low'].values
p600_cih = df_p600['ci_high'].values

# Shared y range
ymin = min(np.min(n400_cil), np.min(p600_cil)) - 0.005
ymax = max(np.max(n400_cih), np.max(p600_cih)) + 0.01

def _stars(p):
    if p < 0.001: return '***'
    if p < 0.01:  return '**'
    if p < 0.05:  return '*'
    return ''

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
fig.subplots_adjust(wspace=0.08)

COLOR_N400 = '#1565C0'
COLOR_P600 = '#B71C1C'

for ax, r2s, cil, cih, sig_arr, pfdr_arr, color, title in [
    (ax1, n400_r2, n400_cil, n400_cih, n400_sig, n400_pfdr, COLOR_N400, 'A.  N400 Encoding Model'),
    (ax2, p600_r2, p600_cil, p600_cih, rej,      pv_fdr,   COLOR_P600, 'B.  P600 Encoding Model'),
]:
    ax.fill_between(layers, cil, cih, alpha=0.2, color=color)
    ax.plot(layers, r2s, color=color, lw=2, marker='o', ms=4)
    ax.axhline(0, color='k', lw=0.6, ls='--')
    pad = max((r2s.max()-r2s.min())*0.05, 0.001)
    for l in layers:
        if sig_arr[l]:
            ax.text(l, r2s[l]+pad, _stars(pfdr_arr[l]),
                    ha='center', va='bottom', fontsize=7, color=color)
    best_l = int(np.argmax(r2s))
    ax.axvline(best_l, color=color, lw=1.2, ls=':', alpha=0.6)
    ax.set(xlabel='Llama 3.1 8B Layer',
           title=title,
           xlim=(-0.5, n_layers-0.5),
           ylim=(ymin, ymax))
    ax.set_xticks(layers[::2])
    ax.text(0.97, 0.97, f'Peak: L{best_l}\nR²={r2s[best_l]:.4f}',
            transform=ax.transAxes, ha='right', va='top', fontsize=9,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

ax1.set_ylabel('Cross-validated R²', fontsize=11)

fig.suptitle('DERCo Encoding Model — N400 vs P600 Layer Profile',
             fontsize=13, fontweight='bold')
fig.savefig(OUT_DIR / 'p600_encoding_model_v2.png', dpi=150, bbox_inches='tight')
print(f'Saved: {OUT_DIR}/p600_encoding_model_v2.png')

# ──────────────────────────────────────────────
# SUMMARY
# ──────────────────────────────────────────────
n400_peak = int(np.argmax(n400_r2))
p600_peak = int(np.argmax(p600_r2))
sig_layers_p600 = [int(l) for l in layers if rej[l]]

print('\n' + '='*60)
print('ENCODING MODEL COMPARISON: N400 vs P600')
print('='*60)
print(f'  N400 peak layer: L{n400_peak}  R²={n400_r2[n400_peak]:.4f}')
print(f'  P600 peak layer: L{p600_peak}  R²={p600_r2[p600_peak]:.4f}')
print(f'  Peak layer diff: {abs(p600_peak-n400_peak)} layers  '
      f'(P600 {"deeper" if p600_peak>n400_peak else "shallower" if p600_peak<n400_peak else "same"})')
print(f'\n  P600 FDR-significant layers: {sig_layers_p600}')
if not sig_layers_p600:
    print('  → P600: NO layer reaches significance after FDR correction.')
    print('    Interpretation: Llama representations do not encode P600-relevant')
    print('    (syntactic reanalysis) signals at any layer depth.')
else:
    print(f'  → P600 significant at {len(sig_layers_p600)} layers.')

print(f'\n  N400 FDR-significant layers: {[int(l) for l in layers if n400_sig[l]]}')

print('\n  Layer-by-layer comparison (every 5 layers):')
print(f'  {"Layer":>6}  {"N400 R²":>9}  {"P600 R²":>9}  {"Diff":>9}')
for l in layers[::4]:
    diff = p600_r2[l] - n400_r2[l]
    print(f'  L{l:02d}     {n400_r2[l]:9.4f}  {p600_r2[l]:9.4f}  {diff:+9.4f}')

print('='*60)
print(f'ALL DONE – results in {OUT_DIR}')
print('='*60)
