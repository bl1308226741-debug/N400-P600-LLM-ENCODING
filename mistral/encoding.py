#!/usr/bin/env python3
"""
02_mistral_encoding_gpu.py
GPU-accelerated N400 + P600 encoding model for Mistral-7B on DERCo.
Same methodology as encoding_model_v2.py but permutation/bootstrap batched on GPU.

Key GPU optimization:
  For each layer + fold, all N_PERM permutations solved at once via
  batched closed-form ridge: W = (XtX + aI)^{-1} Xt Y_perm_batch
  One torch.linalg.solve handles 10,000 perms simultaneously.
"""
import time, pickle
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, GroupKFold
from sklearn.metrics import r2_score
from statsmodels.stats.multitest import fdrcorrection
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Device: {DEVICE}', flush=True)

BASE    = Path('/root/autodl-tmp/derco_pipeline')
ACT_DIR = BASE / 'llm_activations_mistral'
CSV     = BASE / 'results_v3' / 'n400_p600_roi.csv'
OUT_DIR = BASE / 'results_mistral_encoding'
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_PERM   = 10_000
N_BOOT   = 1_000
N_COMP   = 50
CV_FOLDS = 5
ALPHAS   = [0.01, 0.1, 1, 10, 100, 1000]
SEED     = 42
MODEL_LABEL = 'Mistral-7B'

# ── Load data ──────────────────────────────────────────────────────────────
print('Loading CSV ...')
df_raw  = pd.read_csv(CSV)
df_word = (df_raw
           .groupby(['article_idx', 'word_pos', 'level', 'p_cloze'], as_index=False)
           [['n400', 'p600']].mean())
print(f'  Word-level rows: {len(df_word)}')

print('\nLoading Mistral activations ...')
t0 = time.time()
rows_meta, rows_acts = [], []
for ai in range(5):
    pkl = ACT_DIR / f'article_{ai}.pkl'
    if not pkl.exists():
        print(f'  article_{ai}: missing, skipping.')
        continue
    with open(pkl, 'rb') as f:
        d = pickle.load(f)
    act_dict = d['activations']
    for _, row in df_word[df_word['article_idx'] == ai].iterrows():
        wp = int(row['word_pos'])
        if wp in act_dict:
            rows_meta.append({'article_idx': ai, 'word_pos': wp,
                               'level': row['level'], 'p_cloze': row['p_cloze'],
                               'n400': row['n400'], 'p600': row['p600']})
            rows_acts.append(act_dict[wp])

df_aligned    = pd.DataFrame(rows_meta)
acts_3d       = np.stack(rows_acts, axis=0)
acts_by_layer = acts_3d.transpose(1, 0, 2)   # (33, n_words, 4096)
n_layers, n_words, hidden = acts_by_layer.shape
print(f'  {n_words} words, {n_layers} layers x {hidden} hidden  ({time.time()-t0:.1f}s)')

y_n400 = df_aligned['n400'].values.astype(np.float64)
y_p600 = df_aligned['p600'].values.astype(np.float64)

# ── Global PCA per layer ───────────────────────────────────────────────────
print('\nPre-computing PCA(50) per layer ...')
t0 = time.time()
Xr_list = []
for l in range(n_layers):
    X_l = acts_by_layer[l].astype(np.float64)
    pca = PCA(n_components=min(N_COMP, X_l.shape[1], n_words - 1), random_state=SEED)
    Xr_list.append(pca.fit_transform(X_l).astype(np.float32))
del acts_by_layer, acts_3d
print(f'  PCA done in {time.time()-t0:.1f}s')


# ── GPU ridge helper ───────────────────────────────────────────────────────
def ridge_predict_gpu(X_tr, y_tr, X_te, alpha, device):
    """Closed-form ridge regression on GPU. Returns predictions on test set."""
    Xg  = torch.tensor(X_tr, dtype=torch.float32, device=device)
    yg  = torch.tensor(y_tr, dtype=torch.float32, device=device)
    Xte = torch.tensor(X_te, dtype=torch.float32, device=device)
    A   = Xg.T @ Xg + alpha * torch.eye(Xg.shape[1], device=device)
    rhs = Xg.T @ yg
    w   = torch.linalg.solve(A, rhs)
    return (Xte @ w).cpu().numpy()


def ridge_batch_perm_gpu(X_tr, X_te, Y_perm_tr, alpha, device):
    """
    Batched ridge for N_PERM permutations at once.
    X_tr: (n_tr, p)  X_te: (n_te, p)  Y_perm_tr: (N_PERM, n_tr)
    Returns: Y_pred_batch (N_PERM, n_te)
    """
    Xg   = torch.tensor(X_tr, dtype=torch.float32, device=device)
    Xte  = torch.tensor(X_te, dtype=torch.float32, device=device)
    Yg   = torch.tensor(Y_perm_tr, dtype=torch.float32, device=device)  # (P, n_tr)
    A    = Xg.T @ Xg + alpha * torch.eye(Xg.shape[1], device=device)    # (p, p)
    rhs  = Xg.T @ Yg.T   # (p, P)
    W    = torch.linalg.solve(A, rhs)  # (p, P)
    return (Xte @ W).T.cpu().numpy()   # (P, n_te)


def run_layer_gpu(l, Xr, y, seed, device):
    n   = len(y)
    rng = np.random.default_rng(seed)
    outer_splits = list(KFold(CV_FOLDS, shuffle=True, random_state=seed).split(Xr))

    # ── Observed R²: nested CV (alpha selected by inner RidgeCV on CPU) ──
    y_pred_all  = np.empty(n)
    fold_alphas = []
    for fi, (tr, te) in enumerate(outer_splits):
        rcv = RidgeCV(alphas=ALPHAS, cv=CV_FOLDS)
        rcv.fit(Xr[tr], y[tr])
        fold_alphas.append(rcv.alpha_)
        y_pred_all[te] = ridge_predict_gpu(Xr[tr], y[tr], Xr[te], rcv.alpha_, device)
    r2_obs = r2_score(y, y_pred_all)
    r_obs  = float(np.corrcoef(y, y_pred_all)[0, 1])

    # ── Perm test: batch all N_PERM permutations on GPU ──
    Y_perm = np.stack([y[rng.permutation(n)] for _ in range(N_PERM)], axis=0)  # (P, n)

    fold_r2_perm = np.zeros(N_PERM)
    for fi, (tr, te) in enumerate(outer_splits):
        alpha = fold_alphas[fi]
        Y_perm_te_pred = ridge_batch_perm_gpu(
            Xr[tr], Xr[te], Y_perm[:, tr], alpha, device
        )  # (P, n_te)
        Y_perm_te_true = Y_perm[:, te]  # (P, n_te)
        # Compute R² for each perm: R² = 1 - SS_res / SS_tot
        ss_res = ((Y_perm_te_true - Y_perm_te_pred) ** 2).sum(axis=1)
        ss_tot = ((Y_perm_te_true - Y_perm_te_true.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
        fold_r2_perm += np.where(ss_tot > 0, 1 - ss_res / ss_tot, 0.0)
    perm_r2  = fold_r2_perm / CV_FOLDS
    pval_r2  = (np.sum(perm_r2 >= r2_obs) + 1) / (N_PERM + 1)
    del Y_perm

    # ── Bootstrap CI: nested CV per resample (GPU ridge inside) ──
    boot_r2 = np.empty(N_BOOT)
    for bi in range(N_BOOT):
        idx = rng.choice(n, n, replace=True)
        if len(np.unique(idx)) < CV_FOLDS + 1:
            boot_r2[bi] = np.nan
            continue
        yb, Xrb  = y[idx], Xr[idx]
        # Group by original index: bootstrap copies must not straddle folds.
        b_splits = list(GroupKFold(CV_FOLDS).split(Xrb, groups=idx))
        yb_pred  = np.empty(len(yb))
        for fi2, (tr, te) in enumerate(b_splits):
            yb_pred[te] = ridge_predict_gpu(
                Xrb[tr], yb[tr], Xrb[te], fold_alphas[fi2 % CV_FOLDS], device
            )
        boot_r2[bi] = r2_score(yb, yb_pred)

    ci_low  = float(np.nanpercentile(boot_r2, 2.5))
    ci_high = float(np.nanpercentile(boot_r2, 97.5))
    _, pval_r = stats.pearsonr(y, y_pred_all)
    return dict(layer=l, r2=r2_obs, r=r_obs,
                pval_r2=pval_r2, pval_r=float(pval_r),
                boot_r2=boot_r2, boot_r2_ci=(ci_low, ci_high),
                fold_alphas=fold_alphas, n=n)


# ── Run N400 then P600 ────────────────────────────────────────────────────
for target_name, y_target in [('n400', y_n400), ('p600', y_p600)]:
    ckpt = OUT_DIR / f'{target_name}_ckpt.pkl'
    if ckpt.exists():
        with open(ckpt, 'rb') as f:
            saved = pickle.load(f)
        results_list = saved['results_list']
        done_layers  = {r['layer'] for r in results_list}
        print(f'\n{target_name.upper()}: resuming, {len(done_layers)}/{n_layers} done')
    else:
        results_list, done_layers = [], set()

    print(f'\n=== {target_name.upper()} ({MODEL_LABEL}) ===')
    t_total = time.time()
    for l in range(n_layers):
        if l in done_layers:
            continue
        t0 = time.time()
        result = run_layer_gpu(l, Xr_list[l], y_target.astype(np.float32), SEED + l, DEVICE)
        results_list.append(result)
        elapsed = time.time() - t0
        print(f'  L{l:02d}: R2={result["r2"]:.4f}  p={result["pval_r2"]:.4f}  '
              f'CI=[{result["boot_r2_ci"][0]:.4f},{result["boot_r2_ci"][1]:.4f}]  '
              f'({elapsed:.1f}s)', flush=True)
        # Save checkpoint after each layer
        with open(ckpt, 'wb') as f:
            pickle.dump({'results_list': results_list}, f)

    print(f'  Total: {(time.time()-t_total)/60:.1f} min')

    layers = np.arange(n_layers)
    res    = {r['layer']: r for r in results_list}
    r2s    = np.array([res[l]['r2'] for l in layers])
    pv     = np.array([res[l]['pval_r2'] for l in layers])
    rej, pv_fdr = fdrcorrection(pv, alpha=0.05)
    cis    = np.array([res[l]['boot_r2_ci'] for l in layers])

    peak_l   = int(np.argmax(r2s))
    peak_pct = peak_l / (n_layers - 1) * 100
    print(f'\n{target_name.upper()} peak: L{peak_l} ({peak_pct:.0f}%), '
          f'R2={r2s[peak_l]:.4f}, 95%CI=[{cis[peak_l,0]:.4f},{cis[peak_l,1]:.4f}], '
          f'p_FDR={pv_fdr[peak_l]:.6f}')
    print(f'  sig layers (FDR): {[int(l) for l in layers if rej[l]]}')

    rows = [dict(layer=int(l), r2=res[l]['r2'], r=res[l]['r'],
                 pval_r2=res[l]['pval_r2'], pval_r2_fdr=pv_fdr[l],
                 ci_low=cis[l, 0], ci_high=cis[l, 1], sig_fdr=bool(rej[l]))
            for l in layers]
    pd.DataFrame(rows).to_csv(OUT_DIR / f'{target_name}_results.csv', index=False)

    color = 'steelblue' if target_name == 'n400' else 'darkorange'
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.fill_between(layers, cis[:, 0], cis[:, 1], alpha=0.2, color=color)
    ax.plot(layers, r2s, lw=2, marker='o', ms=3, color=color)
    ax.axvline(peak_l, ls='--', color='red', alpha=0.7,
               label=f'Peak L{peak_l} ({peak_pct:.0f}%)')
    ax.axhline(0, color='k', lw=0.5, ls='--')
    for l in layers:
        if rej[l]:
            ax.plot(l, r2s[l] + 0.001, '*', color='red', ms=4)
    ax.set(xlabel=f'{MODEL_LABEL} Layer', ylabel='Cross-validated R²',
           title=f'{MODEL_LABEL} → {target_name.upper()} Encoding Model (DERCo)')
    ax.legend()
    ax.set_xticks(layers[::2])
    fig.tight_layout()
    fig.savefig(OUT_DIR / f'{target_name}_encoding.png', dpi=150)
    plt.close(fig)
    print(f'  Saved: {OUT_DIR}/{target_name}_encoding.png')

# ── Paired t-test + combined figure ───────────────────────────────────────
with open(OUT_DIR / 'n400_ckpt.pkl', 'rb') as f: n4 = pickle.load(f)
with open(OUT_DIR / 'p600_ckpt.pkl', 'rb') as f: p6 = pickle.load(f)
n4_r = {r['layer']: r for r in n4['results_list']}
p6_r = {r['layer']: r for r in p6['results_list']}
layers = np.arange(n_layers)
n4_r2  = np.array([n4_r[l]['r2'] for l in layers])
p6_r2  = np.array([p6_r[l]['r2'] for l in layers])

t_stat, p_val = stats.ttest_rel(
    [p6_r[l]['r2'] for l in layers],
    [n4_r[l]['r2'] for l in layers]
)
n4_peak = int(np.argmax(n4_r2))
p6_peak = int(np.argmax(p6_r2))
delta   = p6_peak - n4_peak
print(f'\nPaired t-test P600 > N400 across {n_layers} layers:')
print(f'  t({n_layers-1}) = {t_stat:.2f}, p = {p_val:.2e}')
print(f'  N400 peak: L{n4_peak} ({n4_peak/(n_layers-1)*100:.0f}%)')
print(f'  P600 peak: L{p6_peak} ({p6_peak/(n_layers-1)*100:.0f}%)')
print(f'  Delta: {delta:+d} layers ({delta/(n_layers-1)*100:+.0f}%)')

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, (tname, rdict, color) in zip(axes, [
    ('n400', n4_r, 'steelblue'), ('p600', p6_r, 'darkorange')
]):
    r2s = np.array([rdict[l]['r2'] for l in layers])
    cis = np.array([rdict[l]['boot_r2_ci'] for l in layers])
    pv  = np.array([rdict[l]['pval_r2'] for l in layers])
    rej, _ = fdrcorrection(pv, alpha=0.05)
    pk  = int(np.argmax(r2s))
    ax.fill_between(layers, cis[:, 0], cis[:, 1], alpha=0.2, color=color)
    ax.plot(layers, r2s, lw=2, color=color)
    ax.axvline(pk, ls='--', color='red', alpha=0.7,
               label=f'Peak L{pk} ({pk/(n_layers-1)*100:.0f}%)')
    for l in layers:
        if rej[l]:
            ax.plot(l, r2s[l] + 0.001, '*', color='red', ms=4)
    ax.set(xlabel=f'{MODEL_LABEL} Layer', ylabel='R²',
           title=f'{MODEL_LABEL} → {tname.upper()}')
    ax.legend()
    ax.set_xticks(layers[::2])

fig.suptitle(
    f'{MODEL_LABEL} N400/P600 Encoding Model — DERCo\n'
    f't({n_layers-1})={t_stat:.2f}  p={p_val:.2e}  '
    f'N400 peak L{n4_peak} ({n4_peak/(n_layers-1)*100:.0f}%)  '
    f'P600 peak L{p6_peak} ({p6_peak/(n_layers-1)*100:.0f}%)  Δ={delta:+d}L',
    fontweight='bold'
)
fig.tight_layout()
fig.savefig(OUT_DIR / 'mistral_n400_p600_combined.png', dpi=150)
print('\nSaved combined figure.')
print('\nALL DONE.')
