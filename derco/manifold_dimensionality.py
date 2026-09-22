"""
manifold_dimensionality.py  —  DERCo Manifold Effective Dimensionality
Metric: Participation Ratio (PR) = (Σλ)² / Σλ² from PCA eigenvalues.
PR is a threshold-free measure of effective dimensionality, robust for
high-dimensional representations where 95%-variance threshold is >300.
Also reports n_PCs for 80% variance as a secondary metric.

Bootstrap CI: pre-fitted PCA projections resampled (no PCA refitting) — fast.
"""

import pickle, time
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE    = Path('/root/autodl-tmp/derco_pipeline')
ACT_DIR = BASE / 'llm_activations'
CSV     = BASE / 'results_v3' / 'n400_p600_roi.csv'
ENC_CSV = BASE / 'results_encoding_v2' / 'encoding_results_v2.csv'
DFT_CSV = BASE / 'results_drift' / 'drift_results.csv'
OUT_DIR = BASE / 'results_dimensionality'
OUT_DIR.mkdir(exist_ok=True, parents=True)

N_BOOT  = 1000
N_COMP  = 300    # PCA components per layer (enough to estimate PR accurately)
VAR_THR = 0.80   # secondary metric: n_PCs for 80% variance
SEED    = 42
rng     = np.random.default_rng(SEED)

# ──────────────────────────────────────────────
# LOAD ACTIVATIONS
# ──────────────────────────────────────────────
print('Loading data…')
df_raw  = pd.read_csv(CSV)
df_word = df_raw.groupby(['article_idx','word_pos','level','p_cloze'],
                         as_index=False)['n400'].mean()

rows_meta, rows_acts = [], []
for ai in range(5):
    with open(ACT_DIR / f'article_{ai}.pkl','rb') as f:
        d = pickle.load(f)
    act_dict = d['activations']
    for _, row in df_word[df_word['article_idx']==ai].iterrows():
        wp = int(row['word_pos'])
        if wp in act_dict:
            rows_meta.append({'level': row['level']})
            rows_acts.append(act_dict[wp])

df_meta  = pd.DataFrame(rows_meta)
acts     = np.stack(rows_acts, axis=0).astype(np.float32)
n_words, n_layers, hidden = acts.shape
levels   = df_meta['level'].values
masks    = {'all':    np.ones(n_words, dtype=bool),
            'low':    levels=='low',
            'medium': levels=='medium',
            'high':   levels=='high'}
print(f'  {n_words} words, {n_layers} layers')

# ──────────────────────────────────────────────
# LOAD ENCODING R²
# ──────────────────────────────────────────────
df_enc = pd.read_csv(ENC_CSV)
r2_all = df_enc[df_enc['group']=='all'].sort_values('layer')['r2'].values

# ──────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────
def participation_ratio(lambdas):
    """PR = (Σλ)² / Σλ²  — effective dimensionality, no threshold."""
    s1 = float(np.sum(lambdas))
    s2 = float(np.sum(lambdas**2))
    return s1**2 / (s2 + 1e-12)

def n_pcs_for_var(cumvar, thr):
    """Number of PCs to reach thr of total variance (capped at len)."""
    return min(int(np.searchsorted(cumvar, thr)) + 1, len(cumvar))

# ──────────────────────────────────────────────
# MAIN LOOP (sequential over layers, fast bootstrap via pre-computed projections)
# ──────────────────────────────────────────────
print(f'\nComputing PR + n80 per layer (N_BOOT={N_BOOT})…')
t0 = time.time()

pr_obs    = np.empty(n_layers)
n80_obs   = np.empty(n_layers, dtype=int)
pr_ci_lo  = np.empty(n_layers)
pr_ci_hi  = np.empty(n_layers)
n80_ci_lo = np.empty(n_layers)
n80_ci_hi = np.empty(n_layers)
pr_group  = {g: np.empty(n_layers) for g in ['low','medium','high']}
n80_group = {g: np.empty(n_layers, dtype=int) for g in ['low','medium','high']}

for l in range(n_layers):
    X_l  = acts[:, l, :].astype(np.float64)
    nc   = min(N_COMP, X_l.shape[0]-1, X_l.shape[1])

    # ── Observed: fit PCA ──
    pca  = PCA(n_components=nc, svd_solver='randomized', random_state=SEED)
    pca.fit(X_l)
    lam  = pca.explained_variance_          # eigenvalues (nc,)
    cumv = np.cumsum(pca.explained_variance_ratio_)
    pr_obs[l]  = participation_ratio(lam)
    n80_obs[l] = n_pcs_for_var(cumv, VAR_THR)

    # ── Pre-project for fast bootstrap ──
    Xr = pca.transform(X_l)                # (n_words, nc)

    boot_pr  = np.empty(N_BOOT)
    boot_n80 = np.empty(N_BOOT, dtype=int)
    total_var = float(lam.sum())            # normaliser = total var from full PCA

    for b in range(N_BOOT):
        idx      = rng.choice(n_words, n_words, replace=True)
        var_b    = Xr[idx].var(axis=0)     # (nc,) column variances — O(n×nc) fast
        pr_b     = participation_ratio(var_b)
        boot_var_total = float(var_b.sum())
        cumv_b   = np.cumsum(var_b) / (boot_var_total + 1e-12)
        boot_pr[b]  = pr_b
        boot_n80[b] = n_pcs_for_var(cumv_b, VAR_THR)

    pr_ci_lo[l]  = np.percentile(boot_pr,  2.5)
    pr_ci_hi[l]  = np.percentile(boot_pr,  97.5)
    n80_ci_lo[l] = np.percentile(boot_n80, 2.5)
    n80_ci_hi[l] = np.percentile(boot_n80, 97.5)

    # ── Per-group observed ──
    for g in ['low','medium','high']:
        X_g   = acts[masks[g], l, :].astype(np.float64)
        nc_g  = min(N_COMP, X_g.shape[0]-1, X_g.shape[1])
        pg    = PCA(n_components=nc_g, svd_solver='randomized', random_state=SEED)
        pg.fit(X_g)
        lam_g = pg.explained_variance_
        cumv_g = np.cumsum(pg.explained_variance_ratio_)
        pr_group[g][l]  = participation_ratio(lam_g)
        n80_group[g][l] = n_pcs_for_var(cumv_g, VAR_THR)

    elapsed = time.time()-t0
    print(f'  L{l:02d}: PR={pr_obs[l]:.1f}  n80={n80_obs[l]}  '
          f'CI_PR=[{pr_ci_lo[l]:.1f},{pr_ci_hi[l]:.1f}]  ({elapsed:.0f}s)')

print(f'All layers done in {time.time()-t0:.1f}s')

# ──────────────────────────────────────────────
# MINIMUM LAYER (PR minimum = most "compressed")
# ──────────────────────────────────────────────
min_layer   = int(np.argmin(pr_obs))
dist_to_L10 = abs(min_layer - 10)
layers      = np.arange(n_layers)

# ──────────────────────────────────────────────
# PR vs R² CORRELATION
# ──────────────────────────────────────────────
r_pr, p_pr = stats.pearsonr(pr_obs, r2_all)
print(f'\nPR vs R²:  r={r_pr:.3f}  p={p_pr:.4f}  '
      f'(CANN predicts r<0: {"✓" if r_pr<0 else "✗"})')

# ──────────────────────────────────────────────
# SAVE CSV
# ──────────────────────────────────────────────
pd.DataFrame({
    'layer':         layers,
    'eff_dim':       pr_obs,           # PR as primary metric
    'ci_low':        pr_ci_lo,
    'ci_high':       pr_ci_hi,
    'n80':           n80_obs,
    'n80_ci_low':    n80_ci_lo,
    'n80_ci_high':   n80_ci_hi,
    'eff_dim_low':   pr_group['low'],
    'eff_dim_medium':pr_group['medium'],
    'eff_dim_high':  pr_group['high'],
}).to_csv(OUT_DIR / 'dimensionality_results.csv', index=False)
print(f'Saved: {OUT_DIR}/dimensionality_results.csv')

# ──────────────────────────────────────────────
# PLOT
# ──────────────────────────────────────────────
COLORS    = {'low':'#2196F3','medium':'#FF9800','high':'#4CAF50'}
L10_COLOR = '#E91E63'
GRAY      = '#444444'

fig, axes = plt.subplots(3, 1, figsize=(13, 14))
fig.subplots_adjust(hspace=0.5)

# Panel A: PR + CI
ax = axes[0]
ax.fill_between(layers, pr_ci_lo, pr_ci_hi, alpha=0.25, color=GRAY, label='95% CI')
ax.plot(layers, pr_obs, color=GRAY, lw=2, marker='o', ms=4, label='Participation Ratio')
ax.axvline(min_layer, color='#FF9800', lw=1.8, ls=':', alpha=0.9,
           label=f'PR minimum L{min_layer}')
ax.axvline(10, color=L10_COLOR, lw=1.8, ls='--', alpha=0.9,
           label='Encoding peak (L10)')
ax.set(xlabel='Llama 3.1 8B Layer', ylabel='Participation Ratio (PR)',
       title=f'A.  Effective Dimensionality (PR) — All Words\n'
             f'PR minimum=L{min_layer}  |  Encoding peak=L10  |  Δ={dist_to_L10} layers',
       xlim=(-0.5, n_layers-0.5))
ax.set_xticks(layers[::2])
ax.legend(fontsize=9)

# Panel B: per-group PR
ax = axes[1]
for g in ['low','medium','high']:
    ax.plot(layers, pr_group[g], color=COLORS[g], lw=2, marker='o', ms=3,
            label=g.capitalize())
ax.axvline(10, color=L10_COLOR, lw=1.8, ls='--', alpha=0.9, label='L10')
ax.set(xlabel='Llama 3.1 8B Layer', ylabel='Participation Ratio (PR)',
       title='B.  Effective Dimensionality by Cloze Group',
       xlim=(-0.5, n_layers-0.5))
ax.set_xticks(layers[::2])
ax.legend(fontsize=9)

# Panel C: PR vs R² scatter
ax = axes[2]
sc = ax.scatter(pr_obs, r2_all, c=layers, cmap='viridis', s=55, zorder=3)
plt.colorbar(sc, ax=ax, label='Layer index')
m_fit, b_fit = np.polyfit(pr_obs, r2_all, 1)
x_fit = np.linspace(pr_obs.min(), pr_obs.max(), 100)
ax.plot(x_fit, m_fit*x_fit+b_fit, color=L10_COLOR, lw=2, zorder=2)
for l in [0, 5, 10, 15, 20, 25, 32]:
    ax.annotate(f'L{l}', (pr_obs[l], r2_all[l]),
                textcoords='offset points', xytext=(4,3), fontsize=7)
ax.text(0.05, 0.95, f'r = {r_pr:.3f}\np = {p_pr:.4f}',
        transform=ax.transAxes, va='top', fontsize=11,
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.6))
ax.set(xlabel='Participation Ratio (PR)',
       ylabel='Encoding R² (group=all)',
       title=f'C.  PR vs Encoding R²  (r={r_pr:.3f}, p={p_pr:.4f})')

fig.suptitle('DERCo — Manifold Effective Dimensionality (Participation Ratio) across Llama 3.1 8B Layers',
             fontsize=12, fontweight='bold', y=1.01)
fig.savefig(OUT_DIR / 'manifold_dimensionality.png', dpi=150, bbox_inches='tight')
print(f'Saved: {OUT_DIR}/manifold_dimensionality.png')

# ──────────────────────────────────────────────
# INDIVIDUAL SUMMARY
# ──────────────────────────────────────────────
print('\n' + '='*60)
print('DIMENSIONALITY SUMMARY  (Participation Ratio)')
print('='*60)
print(f'  PR minimum layer:      L{min_layer}  (PR={pr_obs[min_layer]:.1f})')
print(f'  Encoding R² peak:      L10')
print(f'  Distance:              {dist_to_L10} layers')
print(f'  PR vs R²:              r={r_pr:.3f}  p={p_pr:.4f}')
for g in ['low','medium','high']:
    mn = int(np.argmin(pr_group[g]))
    print(f'  {g:8s} PR minimum:  L{mn}  (mean PR={pr_group[g].mean():.1f})')
low_hi_diff_pr = float(np.mean(pr_group['low']) - np.mean(pr_group['high']))
print(f'  Low vs High mean PR diff: {low_hi_diff_pr:.1f}')

# ──────────────────────────────────────────────
# COMPREHENSIVE JOINT SUMMARY
# ──────────────────────────────────────────────
print('\n' + '='*60)
print('COMPREHENSIVE JOINT SUMMARY  (CANN predictions)')
print('='*60)

try:
    df_dft    = pd.read_csv(DFT_CSV)
    drift_arr = df_dft['drift_mean'].values
    n_p       = len(drift_arr)
    def sse_pw(bp, x, y):
        sse = 0.0
        for m in [x<=bp, x>bp]:
            if m.sum() < 2: return 1e10
            c = np.polyfit(x[m].astype(float), y[m], 1)
            sse += float(np.sum((y[m]-np.polyval(c,x[m]))**2))
        return sse
    xp       = np.arange(n_p, dtype=float)
    drift_bp = int(np.argmin([sse_pw(bp,xp,drift_arr) for bp in range(2,n_p-2)]))+2
    r_dr, p_dr = stats.pearsonr(drift_arr, r2_all[:n_p])          # source layer L_l
    r_dr_t, p_dr_t = stats.pearsonr(drift_arr, r2_all[1:n_p+1])   # target layer L_l+1
    drift_low  = df_dft['drift_low'].values.mean()
    drift_high = df_dft['drift_high'].values.mean()
    drift_ok   = True
except Exception as e:
    drift_ok = False
    print(f'  (Drift CSV not found: {e})')

print('\n1. Drift analysis:')
if drift_ok:
    print(f'   Piecewise breakpoint:        L{drift_bp}  (dist to L10: {abs(drift_bp-10)})')
    print(f'   Drift vs R² Pearson (src):   r={r_dr:.3f}  p={p_dr:.4f}')
    print(f'   Drift vs R² Pearson (tgt):   r={r_dr_t:.3f}  p={p_dr_t:.4f}')
    print(f'   Low vs High mean drift:      {drift_low:.4f} vs {drift_high:.4f}  '
          f'(Δ={drift_low-drift_high:+.4f})')

print('\n2. Dimensionality (PR) analysis:')
print(f'   PR minimum layer:            L{min_layer}  (dist to L10: {dist_to_L10})')
print(f'   PR vs R² Pearson:            r={r_pr:.3f}  p={p_pr:.4f}')
print(f'   Low vs High mean PR:         {pr_group["low"].mean():.1f} vs {pr_group["high"].mean():.1f}  '
      f'(Δ={low_hi_diff_pr:+.1f})')

print('\n3. CANN alignment (within ±2 layers of L10):')
if drift_ok:
    print(f'   Drift breakpoint ≈ L10:      '
          f'{"YES" if abs(drift_bp-10)<=2 else "NO"}  (Δ={abs(drift_bp-10)})')
print(f'   PR minimum ≈ L10:            '
      f'{"YES" if dist_to_L10<=2 else "NO"}  (Δ={dist_to_L10})')
if drift_ok:
    print(f'   Drift ↓ → R² ↑ (r<0,p<.05): '
          f'{"CONFIRMED" if r_dr<0 and p_dr<0.05 else "not confirmed"}  '
          f'(r={r_dr:.3f}, p={p_dr:.4f})')
print(f'   PR ↓ → R² ↑ (r<0,p<.05):    '
      f'{"CONFIRMED" if r_pr<0 and p_pr<0.05 else "not confirmed"}  '
      f'(r={r_pr:.3f}, p={p_pr:.4f})')

print('\n4. Low vs High cloze observable differences:')
if drift_ok:
    print(f'   Drift:  low {">" if drift_low>drift_high else "<"} high  '
          f'(Δ={drift_low-drift_high:+.4f})')
print(f'   PR:     low {">" if low_hi_diff_pr>0 else "<"} high  '
      f'(Δ={low_hi_diff_pr:+.1f})')

print('\n' + '='*60)
print(f'ALL DONE – results in {OUT_DIR}')
print('='*60)
