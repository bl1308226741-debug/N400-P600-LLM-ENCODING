"""
splithalf_reliability.py — Task 3: Split-Half Reliability Analysis
N400 and P600 grand-average split-half reliability (1000 iterations).
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats

BASE     = Path('/root/autodl-tmp/derco_pipeline')
CSV      = BASE / 'results_v3' / 'n400_p600_roi.csv'
OUT_DIR  = BASE / 'results_splithalf'
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_ITER = 1000
SEED   = 42

# ── load CSV and inspect ─────────────────────────────────────────────────────
print('Loading CSV …')
df = pd.read_csv(CSV)
print(f'  Columns: {df.columns.tolist()}')
print(f'  Shape:   {df.shape}')

# identify subject column
subj_col = None
for candidate in ['subject', 'Subject', 'sub', 'participant', 'participant_id']:
    if candidate in df.columns:
        subj_col = candidate
        break
if subj_col is None:
    raise ValueError(f'Cannot find subject column. Columns are: {df.columns.tolist()}')

subjects = df[subj_col].unique()
n_subj   = len(subjects)
print(f'  Subject column: "{subj_col}"  |  N = {n_subj} subjects')
if n_subj != 22:
    print(f'  WARNING: expected 22 subjects, found {n_subj}')

# ── check whether n400/p600 are already time-window averages ─────────────────
if 'n400' in df.columns and 'p600' in df.columns:
    print('\n  NOTE: CSV already contains pre-computed n400 and p600 columns')
    print('  (ROI + time-window averaging already applied).')
    print('  Using these columns directly for split-half analysis.\n')
    erp_ready = True
else:
    raise ValueError('Expected pre-computed n400/p600 columns. '
                     f'Available columns: {df.columns.tolist()}')

# ── build per-subject × per-word grand average table ────────────────────────
# average across trials/repetitions within subject (if any)
df_sw = (df.dropna(subset=[subj_col, 'article_idx', 'word_pos', 'n400', 'p600'])
           .groupby([subj_col, 'article_idx', 'word_pos'])[['n400', 'p600']]
           .mean()
           .reset_index())

# pivot to (subject × word) matrices
pivot_n400 = (df_sw.pivot_table(index=[subj_col],
                                columns=['article_idx', 'word_pos'],
                                values='n400'))
pivot_p600 = (df_sw.pivot_table(index=[subj_col],
                                columns=['article_idx', 'word_pos'],
                                values='p600'))

# keep only words with data from all subjects
pivot_n400 = pivot_n400.dropna(axis=1, how='any')
pivot_p600 = pivot_p600.dropna(axis=1, how='any')

mat_n400 = pivot_n400.values   # (n_subj, n_words)
mat_p600 = pivot_p600.values

print(f'  Words with full coverage: N400={mat_n400.shape[1]}  P600={mat_p600.shape[1]}')
print(f'  Subjects in matrix:       {mat_n400.shape[0]}')

# ── split-half function ──────────────────────────────────────────────────────
def split_half_reliability(mat, n_iter=N_ITER):
    """
    Randomly split subjects into two halves 1000 times.
    Each iteration: compute grand average of each half → Pearson r.
    Returns array of r values (length n_iter).
    """
    rng = np.random.default_rng()   # no fixed seed — each run is different
    n   = mat.shape[0]
    half = n // 2
    r_vals = np.empty(n_iter)
    for i in range(n_iter):
        idx = rng.permutation(n)
        g1  = mat[idx[:half]].mean(axis=0)
        g2  = mat[idx[half:half*2]].mean(axis=0)
        r_vals[i], _ = stats.pearsonr(g1, g2)
    return r_vals

def spearman_brown(r):
    return (2 * r) / (1 + r)

# ── run ───────────────────────────────────────────────────────────────────────
print(f'\nRunning {N_ITER} split-half iterations …')
r_n400 = split_half_reliability(mat_n400)
r_p600 = split_half_reliability(mat_p600)

r_mean_n400 = float(np.mean(r_n400))
r_mean_p600 = float(np.mean(r_p600))
r_std_n400  = float(np.std(r_n400))
r_std_p600  = float(np.std(r_p600))
r_sb_n400   = spearman_brown(r_mean_n400)
r_sb_p600   = spearman_brown(r_mean_p600)

# ── print results ─────────────────────────────────────────────────────────────
print('\n' + '=' * 55)
print('SPLIT-HALF RELIABILITY RESULTS')
print('=' * 55)
print(f'  N400: r_mean = {r_mean_n400:.3f}  |  r_SB = {r_sb_n400:.3f}  '
      f'|  r_std = {r_std_n400:.3f}')
print(f'  P600: r_mean = {r_mean_p600:.3f}  |  r_SB = {r_sb_p600:.3f}  '
      f'|  r_std = {r_std_p600:.3f}')

diff_sb = abs(r_sb_n400 - r_sb_p600)
print(f'\n  |r_SB(N400) - r_SB(P600)| = {diff_sb:.3f}')
if diff_sb < 0.05:
    print('  → 两时间窗信号可靠性相当，排除信号质量差异对双分离的替代解释。')
else:
    print(f'  → 注意：两时间窗 Spearman-Brown 信度差异为 {diff_sb:.3f}，')
    print(f'    N400 r_SB={r_sb_n400:.3f}，P600 r_SB={r_sb_p600:.3f}。')
    print('    建议在讨论中说明该差异对双分离结论的潜在影响。')
print('=' * 55)

# ── save CSV ──────────────────────────────────────────────────────────────────
df_out = pd.DataFrame([
    dict(component='N400', r_mean=r_mean_n400, r_sb=r_sb_n400, r_std=r_std_n400),
    dict(component='P600', r_mean=r_mean_p600, r_sb=r_sb_p600, r_std=r_std_p600),
])
df_out.to_csv(OUT_DIR / 'splithalf_results.csv', index=False)
print(f'\nSaved: {OUT_DIR}/splithalf_results.csv')

# ── plot ───────────────────────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
fig.subplots_adjust(wspace=0.3)

for ax, r_vals, r_mean, r_sb, color, label in [
    (ax1, r_n400, r_mean_n400, r_sb_n400, '#1565C0', 'N400'),
    (ax2, r_p600, r_mean_p600, r_sb_p600, '#B71C1C', 'P600'),
]:
    ax.hist(r_vals, bins=40, color=color, alpha=0.7, edgecolor='white', linewidth=0.5)
    ax.axvline(r_mean, color=color,   lw=2,   ls='-',  label=f'r_mean={r_mean:.3f}')
    ax.axvline(r_sb,   color='black', lw=1.8, ls='--', label=f'r_SB={r_sb:.3f}')
    ax.set_xlabel('Pearson r (split-half)', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title(f'{label} Split-Half Reliability\n({N_ITER} iterations)', fontsize=12)
    ax.legend(fontsize=10)
    ax.text(0.03, 0.96, f'std={r_vals.std():.3f}',
            transform=ax.transAxes, va='top', fontsize=9, color='gray')

fig.suptitle('DERCo ERP Split-Half Reliability (N400 & P600)',
             fontsize=14, fontweight='bold')
fig.savefig(OUT_DIR / 'splithalf_reliability.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print(f'Saved: {OUT_DIR}/splithalf_reliability.png')

print('\nALL DONE')
