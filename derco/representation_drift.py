"""
representation_drift.py  —  DERCo Layer-to-layer Representation Drift
Cosine distance between adjacent Llama 3.1 8B layers; piecewise regression breakpoint;
correlation with encoding R²; per-cloze-group comparison.
"""

import pickle, time
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE    = Path('/root/autodl-tmp/derco_pipeline')
ACT_DIR = BASE / 'llm_activations'
CSV     = BASE / 'results_v3' / 'n400_p600_roi.csv'
ENC_CSV = BASE / 'results_encoding_v2' / 'encoding_results_v2.csv'
OUT_DIR = BASE / 'results_drift'
OUT_DIR.mkdir(exist_ok=True, parents=True)

N_BOOT = 1000
SEED   = 42
rng    = np.random.default_rng(SEED)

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
            rows_acts.append(act_dict[wp])   # (33, 4096)

df_meta  = pd.DataFrame(rows_meta)
acts     = np.stack(rows_acts, axis=0).astype(np.float32)  # (n_words, 33, 4096)
n_words, n_layers, _ = acts.shape
n_pairs  = n_layers - 1   # 32 layer transitions
levels   = df_meta['level'].values
masks    = {'all':    np.ones(n_words, dtype=bool),
            'low':    levels=='low',
            'medium': levels=='medium',
            'high':   levels=='high'}
print(f'  {n_words} words, {n_layers} layers → {n_pairs} transitions')

# ──────────────────────────────────────────────
# LOAD ENCODING R²
# ──────────────────────────────────────────────
df_enc    = pd.read_csv(ENC_CSV)
r2_all    = df_enc[df_enc['group']=='all'].sort_values('layer')['r2'].values  # (33,)
r2_pairs  = r2_all[:n_pairs]         # L0…L31: drift[l] paired with SOURCE layer R²
r2_pairs_next = r2_all[1:n_pairs+1]  # L1…L32: drift[l] paired with TARGET layer R²

# ──────────────────────────────────────────────
# COMPUTE DRIFT  (vectorized cosine distance)
# ──────────────────────────────────────────────
print('Computing drift…')
t0 = time.time()

def cosine_drift_vec(a, b):
    """1 - cosine_similarity for paired rows; returns (n_words,) float64."""
    a = a.astype(np.float64); b = b.astype(np.float64)
    na = np.linalg.norm(a, axis=1)
    nb = np.linalg.norm(b, axis=1)
    sim = np.einsum('ij,ij->i', a, b) / (na * nb + 1e-12)
    return 1.0 - sim

# drift_words[l, i] = drift of word i between layer l and l+1
drift_words = np.empty((n_pairs, n_words), dtype=np.float32)
for l in range(n_pairs):
    drift_words[l] = cosine_drift_vec(acts[:, l, :], acts[:, l+1, :])

drift_mean_all = drift_words.mean(axis=1)   # (32,)
drift_group    = {g: drift_words[:, masks[g]].mean(axis=1)
                  for g in ['low','medium','high']}
print(f'  Drift computed in {time.time()-t0:.1f}s')

# ──────────────────────────────────────────────
# BOOTSTRAP CI
# ──────────────────────────────────────────────
print(f'Bootstrap CI ({N_BOOT} samples)…')
t0 = time.time()
boot_drift = np.empty((N_BOOT, n_pairs), dtype=np.float32)
for b in range(N_BOOT):
    idx = rng.choice(n_words, n_words, replace=True)
    boot_drift[b] = drift_words[:, idx].mean(axis=1)
ci_low  = np.percentile(boot_drift, 2.5,  axis=0)
ci_high = np.percentile(boot_drift, 97.5, axis=0)
print(f'  Bootstrap done in {time.time()-t0:.1f}s')

# ──────────────────────────────────────────────
# PIECEWISE LINEAR REGRESSION — breakpoint detection
# ──────────────────────────────────────────────
def sse_piecewise(bp, x, y):
    sse = 0.0
    for mask in [x <= bp, x > bp]:
        if mask.sum() < 2:
            return 1e10
        c = np.polyfit(x[mask].astype(float), y[mask], 1)
        sse += float(np.sum((y[mask] - np.polyval(c, x[mask]))**2))
    return sse

x_pairs    = np.arange(n_pairs, dtype=float)
sse_list   = [sse_piecewise(bp, x_pairs, drift_mean_all) for bp in range(2, n_pairs-2)]
best_bp    = int(np.argmin(sse_list)) + 2
dist_to_L10 = abs(best_bp - 10)
print(f'  Piecewise breakpoint: L{best_bp}  |  dist to L10 = {dist_to_L10} layers')

# ──────────────────────────────────────────────
# DRIFT vs R² CORRELATION
# ──────────────────────────────────────────────
# The pairing is not neutral: drift[l] spans L_l -> L_l+1. Report both the
# source-layer pairing (primary) and the target-layer pairing (robustness).
r_dr, p_dr = stats.pearsonr(drift_mean_all, r2_pairs)
r_dr_t, p_dr_t = stats.pearsonr(drift_mean_all, r2_pairs_next)
print(f'  Drift vs R² (source L_l):   r={r_dr:.3f}  p={p_dr:.4f}  '
      f'(CANN predicts r<0: {"✓" if r_dr<0 else "✗"})')
print(f'  Drift vs R² (target L_l+1): r={r_dr_t:.3f}  p={p_dr_t:.4f}  '
      f'(CANN predicts r<0: {"✓" if r_dr_t<0 else "✗"})')

# ──────────────────────────────────────────────
# SAVE CSV
# ──────────────────────────────────────────────
pd.DataFrame({
    'layer_pair':   [f'L{l}-L{l+1}' for l in range(n_pairs)],
    'layer':        list(range(n_pairs)),
    'drift_mean':   drift_mean_all,
    'ci_low':       ci_low,
    'ci_high':      ci_high,
    'drift_low':    drift_group['low'],
    'drift_medium': drift_group['medium'],
    'drift_high':   drift_group['high'],
    'r2_source':    r2_pairs,       # drift[l] vs R²(L_l)    (primary pairing)
    'r2_target':    r2_pairs_next,  # drift[l] vs R²(L_l+1)  (robustness pairing)
}).to_csv(OUT_DIR / 'drift_results.csv', index=False)
print(f'Saved: {OUT_DIR}/drift_results.csv')

# ──────────────────────────────────────────────
# PLOT
# ──────────────────────────────────────────────
COLORS    = {'low':'#2196F3','medium':'#FF9800','high':'#4CAF50'}
L10_COLOR = '#E91E63'
GRAY      = '#444444'
xticks    = x_pairs[::2]
xlabels   = [f'L{int(l)}→{int(l)+1}' for l in xticks]

fig, axes = plt.subplots(3, 1, figsize=(13, 14))
fig.subplots_adjust(hspace=0.5)

# ── Panel A: all-words drift + CI ──
ax = axes[0]
ax.fill_between(x_pairs, ci_low, ci_high, alpha=0.25, color=GRAY, label='95% CI')
ax.plot(x_pairs, drift_mean_all, color=GRAY, lw=2, marker='o', ms=4, label='Mean drift')
ax.axvline(best_bp, color='#FF9800', lw=1.8, ls=':', alpha=0.9,
           label=f'Breakpoint L{best_bp}')
ax.axvline(10, color=L10_COLOR, lw=1.8, ls='--', alpha=0.9,
           label='Encoding peak (L10)')
# Piecewise fit lines
for mask_b, mask_e in [(x_pairs <= best_bp, x_pairs >= best_bp)]:
    pass
for seg_mask in [x_pairs <= best_bp, x_pairs > best_bp]:
    if seg_mask.sum() >= 2:
        c = np.polyfit(x_pairs[seg_mask], drift_mean_all[seg_mask], 1)
        ax.plot(x_pairs[seg_mask], np.polyval(c, x_pairs[seg_mask]),
                color='#FF6B6B', lw=1.2, ls='-', alpha=0.6)
ax.set(xlabel='Layer transition', ylabel='Cosine distance (drift)',
       title=f'A.  Representation Drift — All Words\n'
             f'Breakpoint=L{best_bp}  |  Encoding peak=L10  |  Δ={dist_to_L10} layers',
       xlim=(-0.5, n_pairs-0.5))
ax.set_xticks(xticks); ax.set_xticklabels(xlabels, rotation=40, ha='right', fontsize=7)
ax.legend(fontsize=9)

# ── Panel B: per-cloze-group ──
ax = axes[1]
for g in ['low','medium','high']:
    ax.plot(x_pairs, drift_group[g], color=COLORS[g], lw=2, marker='o', ms=3,
            label=g.capitalize())
ax.axvline(10, color=L10_COLOR, lw=1.8, ls='--', alpha=0.9, label='L10')
ax.set(xlabel='Layer transition', ylabel='Cosine distance (drift)',
       title='B.  Representation Drift by Cloze Group',
       xlim=(-0.5, n_pairs-0.5))
ax.set_xticks(xticks); ax.set_xticklabels(xlabels, rotation=40, ha='right', fontsize=7)
ax.legend(fontsize=9)

# ── Panel C: drift vs R² scatter ──
ax = axes[2]
sc = ax.scatter(drift_mean_all, r2_pairs, c=x_pairs, cmap='viridis', s=55, zorder=3)
plt.colorbar(sc, ax=ax, label='Layer index')
m_fit, b_fit = np.polyfit(drift_mean_all, r2_pairs, 1)
x_fit = np.linspace(drift_mean_all.min(), drift_mean_all.max(), 100)
ax.plot(x_fit, m_fit*x_fit+b_fit, color=L10_COLOR, lw=2, zorder=2)
for l in [0, 5, 10, 15, 20, 25, 31]:
    ax.annotate(f'L{l}', (drift_mean_all[l], r2_pairs[l]),
                textcoords='offset points', xytext=(4,3), fontsize=7)
ax.text(0.05, 0.95, f'r = {r_dr:.3f}\np = {p_dr:.4f}',
        transform=ax.transAxes, va='top', fontsize=11,
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.6))
ax.set(xlabel='Cosine drift (L→L+1)', ylabel='Encoding R² (group=all)',
       title=f'C.  Drift vs Encoding R²  '
             f'(r={r_dr:.3f}, p={p_dr:.4f})')

fig.suptitle('DERCo — Representation Drift across Llama 3.1 8B Layers',
             fontsize=13, fontweight='bold', y=1.01)
fig.savefig(OUT_DIR / 'representation_drift.png', dpi=150, bbox_inches='tight')
print(f'Saved: {OUT_DIR}/representation_drift.png')

# ──────────────────────────────────────────────
# SUMMARY
# ──────────────────────────────────────────────
print('\n' + '='*60)
print('DRIFT SUMMARY')
print('='*60)
print(f'  Piecewise breakpoint:  L{best_bp}')
print(f'  Encoding R² peak:      L10')
print(f'  Distance:              {dist_to_L10} layers')
print(f'  Drift vs R²:           r={r_dr:.3f}  p={p_dr:.4f}')
for g in ['low','medium','high']:
    pk = int(np.argmax(drift_group[g]))
    print(f'  {g:8s} peak drift:   L{pk}  (mean={drift_group[g].mean():.4f})')
print(f'  Low vs High mean drift diff: '
      f'{drift_group["low"].mean()-drift_group["high"].mean():.4f}')
print('='*60)
