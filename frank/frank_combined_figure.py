#!/usr/bin/env python3
"""Frank combined figure: update magnitude at L04/L17 correlated with surp_rnn."""
import pickle, numpy as np, pandas as pd, matplotlib, matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import pearsonr
matplotlib.use('Agg')
matplotlib.rcParams.update({'font.family': 'sans-serif', 'font.size': 11})

BASE    = Path('/root/autodl-tmp/frank_pipeline')
ACT_DIR = BASE / 'llm_activations'
DATA    = BASE / 'data'
OUT_DIR = BASE / 'results_frank'
OUT_DIR.mkdir(exist_ok=True)

# ── Rebuild df_out ────────────────────────────────────────────────────
df = pd.read_csv(DATA / 'frank_erp_grand.csv')
df = df.dropna(subset=['n400', 'p600', 'surp_rnn'])
df['key'] = list(zip(df['sentence_id'].astype(int), df['word_pos'].astype(int)))
key2surp = dict(zip(df['key'], df['surp_rnn']))
key2n400 = dict(zip(df['key'], df['n400']))
key2p600 = dict(zip(df['key'], df['p600']))

records = []
for sent_idx in range(1, 206):
    pkl_path = ACT_DIR / f'sentence_{sent_idx}.pkl'
    if not pkl_path.exists(): continue
    with open(pkl_path, 'rb') as f:
        d = pickle.load(f)
    acts       = d['activations']
    word_pos_l = d['word_pos_list']
    for wp_entry in word_pos_l:
        wp  = wp_entry[0] if isinstance(wp_entry, (tuple, list)) else int(wp_entry)
        key = (sent_idx, wp)
        if key not in key2surp: continue
        h = acts[wp]
        if h.shape[0] < 18: continue
        records.append({
            'surp_rnn': key2surp[key], 'n400': key2n400[key], 'p600': key2p600[key],
            'upd_L04': float(np.linalg.norm(h[4].astype(np.float64) - h[3].astype(np.float64))),
            'upd_L17': float(np.linalg.norm(h[17].astype(np.float64) - h[16].astype(np.float64))),
        })

df_out = pd.DataFrame(records)
print(f'Words: {len(df_out)}')

rng = np.random.default_rng(42)
def boot_ci(x, y, n_boot=5000):
    rs = [pearsonr(x[rng.choice(len(x), len(x), replace=True)],
                   y[rng.choice(len(x), len(x), replace=True)])[0] for _ in range(n_boot)]
    return np.percentile(rs, 2.5), np.percentile(rs, 97.5)

C_N400 = '#1565C0'
C_P600 = '#B71C1C'

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
fig.suptitle('Figure — Frank et al.: Update Magnitude × RNN Surprisal  (Llama 3.1 8B)',
             fontsize=13, fontweight='bold')

for ax, col, label, peak_label, color in [
    (axes[0], 'upd_L04', 'A.  N400 Peak Layer (L04)', 'N400 peak', C_N400),
    (axes[1], 'upd_L17', 'B.  P600 Peak Layer (L17)', 'P600 peak', C_P600),
]:
    x = df_out['surp_rnn'].values
    y = df_out[col].values
    r, p = pearsonr(x, y)
    lo, hi = boot_ci(x, y)
    sig = '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else 'n.s.'))

    ax.scatter(x, y, alpha=0.2, s=8, color=color, rasterized=True)
    m, b = np.polyfit(x, y, 1)
    xr = np.linspace(x.min(), x.max(), 200)
    ax.plot(xr, m * xr + b, color=color, lw=2.2)

    ax.set_xlabel('RNN Surprisal', fontsize=11)
    ax.set_ylabel(f'||Δh|| update magnitude', fontsize=11)
    ax.set_title(label, fontsize=11, loc='left', fontweight='bold')
    ax.text(0.97, 0.97,
            f'r = {r:.3f}  {sig}\n95% CI [{lo:.3f}, {hi:.3f}]\np = {p:.4f}',
            transform=ax.transAxes, va='top', ha='right', fontsize=9,
            bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.85, ec=color, lw=0.8))
    ax.spines[['top', 'right']].set_visible(False)

fig.tight_layout()
fig.savefig(OUT_DIR / 'frank_combined.png', dpi=300, bbox_inches='tight')
fig.savefig(OUT_DIR / 'frank_combined.pdf', bbox_inches='tight')
plt.close(fig)
print(f'Saved {OUT_DIR}/frank_combined.png')
