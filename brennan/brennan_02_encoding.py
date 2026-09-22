#!/usr/bin/env python3
"""
02_brennan_encoding.py
N400 + P600 encoding model for Brennan & Hale (2019).
Methodology identical to DERCo encoding_model_v2.py + p600_encoding_model_v2.py.
No cloze grouping (Brennan has no cloze norms) — runs group='all' only.
Output: brennan_pipeline/results_n400_encoding/ and results_p600_encoding/
"""

import time, pickle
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

BASE    = Path('/root/autodl-tmp/brennan_pipeline')
DATA    = BASE / 'data'
ACT_DIR = BASE / 'llm_activations'
OUT_N400 = BASE / 'results_n400_encoding'
OUT_P600 = BASE / 'results_p600_encoding'
OUT_N400.mkdir(parents=True, exist_ok=True)
OUT_P600.mkdir(parents=True, exist_ok=True)

N_PERM   = 10_000
N_BOOT   = 1_000
N_COMP   = 50
CV_FOLDS = 5
ALPHAS   = [0.01, 0.1, 1, 10, 100, 1000]
SEED     = 42

# ── Load ERP data ────────────────────────────────────────────────
csv_path = DATA / 'brennan_erp_grand.csv'
if not csv_path.exists():
    raise FileNotFoundError(f'Run 00_prepare_brennan.py first: {csv_path}')

df_erp = pd.read_csv(csv_path)
print(f'Loaded ERP data: {len(df_erp)} words')
print(f'Columns: {list(df_erp.columns)}')

# ── Load activations ─────────────────────────────────────────────
acts_path = ACT_DIR / 'all_words_acts.pkl'
if not acts_path.exists():
    raise FileNotFoundError(
        f'Run 01_extract_activations_brennan.py first: {acts_path}')

print('Loading activations ...', flush=True)
t0 = time.time()
with open(acts_path, 'rb') as f:
    acts_data = pickle.load(f)
meta_list = acts_data['meta']     # [{'word_idx': int, 'word': str}, ...]
acts_3d   = acts_data['activations'].astype(np.float32)  # (n_words, 33, 4096)
print(f'  activations: {acts_3d.shape}  ({time.time()-t0:.1f}s)')

# ── Align ERP with activations on word_idx ────────────────────────
df_acts = pd.DataFrame(meta_list)
merged  = df_acts.merge(df_erp, on='word_idx', how='inner')
keep_idx = [df_acts[df_acts['word_idx'] == row['word_idx']].index[0]
            for _, row in merged.iterrows()]

acts_aligned = acts_3d[keep_idx]
n_words = len(merged)
print(f'Aligned: {n_words} words')

# ── Run encoding model for one target ────────────────────────────
def worker(l, g, Xr, y, seed, N_PERM, N_BOOT, ALPHAS, CV_FOLDS):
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


def run_encoding(target_col, out_dir, label):
    """Run encoding model for one ERP component (n400 or p600)."""
    CKPT = out_dir / f'brennan_{target_col}_checkpoint.pkl'

    if target_col not in merged.columns:
        print(f'ERROR: {target_col} not in data, skipping.')
        return

    valid_mask = merged[target_col].notna()
    y_all = merged.loc[valid_mask, target_col].values.astype(np.float64)
    acts_valid = acts_aligned[valid_mask.values]
    n_valid = len(y_all)
    print(f'\n{"="*60}')
    print(f'{label}  ({target_col.upper()})  --  {n_valid} words')
    print(f'{"="*60}')

    acts_by_layer = acts_valid.transpose(1, 0, 2)  # (33, n_words, 4096)
    n_layers = acts_by_layer.shape[0]

    # Global PCA
    print(f'PCA({N_COMP}) per layer ...', flush=True)
    Xr_all = {}
    for l in range(n_layers):
        X_l = acts_by_layer[l].astype(np.float64)
        pca = PCA(n_components=min(N_COMP, X_l.shape[1], n_valid - 1),
                  random_state=SEED)
        pca.fit(X_l)
        Xr_all[l] = pca.transform(X_l).astype(np.float32)

    del acts_by_layer

    # Checkpoint
    if CKPT.exists():
        with open(CKPT, 'rb') as f:
            saved = pickle.load(f)
        results_list = saved['results_list']
        done_keys    = {r['layer'] for r in results_list}
    else:
        results_list, done_keys = [], set()

    tasks = [l for l in range(n_layers) if l not in done_keys]
    print(f'Dispatching {len(tasks)} layers ...')
    t_run = time.time()

    new_results = Parallel(n_jobs=-1, verbose=3)(
        delayed(worker)(
            l, 'all', Xr_all[l], y_all,
            SEED + l * 10,
            N_PERM, N_BOOT, ALPHAS, CV_FOLDS
        )
        for l in tasks
    )
    results_list.extend(new_results)
    print(f'Done in {(time.time()-t_run)/60:.1f} min')
    with open(CKPT, 'wb') as f:
        pickle.dump({'results_list': results_list}, f)

    # Organise
    res    = {r['layer']: r for r in results_list}
    layers = np.arange(n_layers)
    pv     = np.array([res[l]['pval_r2'] for l in layers])
    rej, pv_fdr = fdrcorrection(pv, alpha=0.05)

    # Save table
    rows = [dict(layer=l, r2=res[l]['r2'], r=res[l]['r'],
                 pval_r2=res[l]['pval_r2'], pval_r2_fdr=pv_fdr[l],
                 ci_low=res[l]['boot_r2_ci'][0], ci_high=res[l]['boot_r2_ci'][1],
                 sig_fdr=bool(rej[l]), n=res[l]['n'])
            for l in layers]
    pd.DataFrame(rows).to_csv(out_dir / f'brennan_{target_col}_results.csv',
                               index=False)

    # Summary
    r2s  = [res[l]['r2'] for l in layers]
    best = int(np.argmax(r2s))
    sigs = [int(l) for l in layers if rej[l]]
    print(f'\nSUMMARY {label}:')
    print(f'  Peak: L{best:02d}  R²={r2s[best]:.4f}  '
          f'p_FDR={pv_fdr[best]:.4f}')
    print(f'  Sig layers (FDR): {sigs}')

    # Plot
    fig, ax = plt.subplots(figsize=(13, 5))
    r2_arr = np.array(r2s)
    cis    = np.array([res[l]['boot_r2_ci'] for l in layers])
    ax.fill_between(layers, cis[:, 0], cis[:, 1], alpha=0.2, color='steelblue')
    ax.plot(layers, r2_arr, color='steelblue', lw=2, marker='o', ms=4)
    ax.axhline(0, color='k', lw=0.6, ls='--')
    # Reference DERCo peaks
    if target_col == 'n400':
        ax.axvline(10, color='red', lw=1.2, ls=':', alpha=0.7,
                   label='DERCo peak L10')
    else:
        ax.axvline(15, color='red', lw=1.2, ls=':', alpha=0.7,
                   label='DERCo peak L15')
    pad = max((r2_arr.max() - r2_arr.min()) * 0.05, 0.001)

    def stars(p):
        if p < 0.001: return '***'
        if p < 0.01:  return '**'
        if p < 0.05:  return '*'
        return ''

    for l in layers:
        if rej[l]:
            ax.text(l, r2_arr[l] + pad, stars(pv_fdr[l]),
                    ha='center', va='bottom', fontsize=7, color='navy')
    ax.set(xlabel='Llama 3.1 8B Layer',
           ylabel='Cross-validated R²',
           title=f'Brennan & Hale (2019): {target_col.upper()} Encoding Model\n'
                 f'Peak: L{best} R²={r2s[best]:.4f}  '
                 f'(DERCo ref: {"L10" if target_col=="n400" else "L15"})',
           xlim=(-0.5, n_layers - 0.5))
    ax.legend()
    ax.set_xticks(layers[::2])
    fig.savefig(out_dir / f'brennan_{target_col}_encoding.png',
                dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved: {out_dir}/brennan_{target_col}_encoding.png')

    return best, r2s[best], res


# ── Run both components ───────────────────────────────────────────
res_n400 = run_encoding('n400', OUT_N400, 'Brennan N400')
res_p600 = run_encoding('p600', OUT_P600, 'Brennan P600')

# ── Combined plot: N400 vs P600 layer curves (DERCo-style Fig 3) ──
if res_n400 and res_p600:
    best_n400, _, rn = res_n400
    best_p600, _, rp = res_p600

    n_layers = 33  # Llama 3.1 8B
    layers = np.arange(n_layers)

    fig, ax = plt.subplots(figsize=(13, 6))
    for (res, col, label, peak_ref) in [
        (rn, '#E91E63', 'N400', 10),
        (rp, '#2196F3', 'P600', 15),
    ]:
        r2s = np.array([res[l]['r2'] for l in layers])
        cis = np.array([res[l]['boot_r2_ci'] for l in layers])
        ax.fill_between(layers, cis[:, 0], cis[:, 1], alpha=0.15, color=col)
        ax.plot(layers, r2s, color=col, lw=2.5, marker='o', ms=4,
                label=label)

    ax.axhline(0, color='k', lw=0.6, ls='--')
    ax.set(xlabel='Llama 3.1 8B Layer',
           ylabel='Cross-validated R²',
           title='Brennan & Hale (2019): N400 vs P600 Encoding Model\n'
                 'Cross-paradigm replication (DERCo: N400=L10, P600=L15)',
           xlim=(-0.5, n_layers - 0.5))
    ax.legend(fontsize=12)
    ax.set_xticks(layers[::2])
    out_combined = BASE / 'brennan_n400_p600_comparison.png'
    fig.savefig(out_combined, dpi=150, bbox_inches='tight')
    print(f'\nCombined plot: {out_combined}')

    # Paired t-test: N400 R² vs P600 R² across 33 layers
    r2_n400_all = np.array([rn[l]['r2'] for l in layers])
    r2_p600_all = np.array([rp[l]['r2'] for l in layers])
    t_stat, t_pval = stats.ttest_rel(r2_p600_all, r2_n400_all)
    print(f'\nPaired t-test (P600 > N400 across {n_layers} layers):')
    print(f'  P600 mean R² = {r2_p600_all.mean():.4f}')
    print(f'  N400 mean R² = {r2_n400_all.mean():.4f}')
    print(f'  diff = {(r2_p600_all - r2_n400_all).mean():.4f}')
    print(f'  t({n_layers-1}) = {t_stat:.3f}, p = {t_pval:.2e}')

print('\nALL DONE.')
