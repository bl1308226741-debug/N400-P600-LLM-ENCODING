#!/usr/bin/env python3
"""Figure 3: Cross-model comparison of N400 and P600 encoding (1B / 3B / 8B).
Uses real per-layer R² data; 8B N400 includes bootstrap 95% CI shading."""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from pathlib import Path

BASE = Path(r'C:\Users\ZhuanZ（无密码）\OneDrive\Desktop\DERCo_Pipeline\result')
OUT  = BASE / 'figures'
OUT.mkdir(parents=True, exist_ok=True)

# ── Style ─────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family': 'Arial',
    'font.size': 8,
    'axes.linewidth': 0.8,
    'xtick.major.width': 0.8, 'ytick.major.width': 0.8,
    'xtick.major.size': 3,    'ytick.major.size': 3,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
})
N400_C = '#4878CF'
P600_C = '#E87722'
RED    = '#CC2222'

# ── Load real R² data ─────────────────────────────────────────────────────────
# 1B
df_1b_n4 = pd.read_csv(BASE / 'llama1b_n400_encoding.csv').sort_values('layer').reset_index(drop=True)
df_1b_p6 = pd.read_csv(BASE / 'llama1b_p600_encoding.csv').sort_values('layer').reset_index(drop=True)
# 3B
df_3b_n4 = pd.read_csv(BASE / 'llama32_n400_encoding.csv').sort_values('layer').reset_index(drop=True)
df_3b_p6 = pd.read_csv(BASE / 'llama32_p600_encoding.csv').sort_values('layer').reset_index(drop=True)
# 8B (filter group='all' for N400; P600 has no group column)
df_8b_n4 = (pd.read_csv(BASE / 'encoding_model/encoding_results_v2.csv')
              .pipe(lambda d: d[d['group']=='all'] if 'group' in d.columns else d)
              .sort_values('layer').reset_index(drop=True))
df_8b_p6 = pd.read_csv(BASE / 'encoding_model/p600_encoding_results_v2.csv').sort_values('layer').reset_index(drop=True)

models = [
    dict(name='Llama 3.2 1B (17L)', n_layers=17,
         n4=df_1b_n4, p6=df_1b_p6,
         n400_peak=10, p600_peak=10,
         t=11.33, df=16, p=4.7e-9,  emergent=False,
         has_ci=False),
    dict(name='Llama 3.2 3B (29L)', n_layers=29,
         n4=df_3b_n4, p6=df_3b_p6,
         n400_peak=14, p600_peak=14,
         t=23.00, df=28, p=1.0e-19, emergent=False,
         has_ci=False),
    dict(name='Llama 3.1 8B (33L)', n_layers=33,
         n4=df_8b_n4, p6=df_8b_p6,
         n400_peak=10, p600_peak=15,
         t=23.96, df=32, p=5.2e-22, emergent=True,
         has_ci=True),   # 8B has ci_low / ci_high
]

def fmt_p(p):
    if p < 1e-20: return 'p < 10^-20'
    exp = int(np.floor(np.log10(p)))
    man = p / 10 ** exp
    return f'p = {man:.1f}x10^{exp}'

# ── Figure ────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(180/25.4, 138/25.4))
gs  = gridspec.GridSpec(2, 3, height_ratios=[2.6, 1.0],
                         hspace=0.52, wspace=0.30,
                         left=0.10, right=0.94, top=0.88, bottom=0.10)

for col, m in enumerate(models):
    n_lay    = m['n_layers']
    n4_df    = m['n4']
    p6_df    = m['p6']
    # X axis: relative depth (%)
    x_n4 = n4_df['layer'].values / n_lay * 100
    x_p6 = p6_df['layer'].values / n_lay * 100
    n400_pct = m['n400_peak'] / n_lay * 100
    p600_pct = m['p600_peak'] / n_lay * 100

    # ── Row 1: R² curves ─────────────────────────────────────────────────────
    ax = fig.add_subplot(gs[0, col])

    if m['emergent'] and m['has_ci']:
        # N400: line + CI shading
        ax.fill_between(x_n4, n4_df['ci_low'], n4_df['ci_high'],
                         alpha=0.18, color=N400_C, zorder=2)
        # P600: line + CI shading (P600 csv also has ci_low/ci_high)
        if 'ci_low' in p6_df.columns:
            ax.fill_between(x_p6, p6_df['ci_low'], p6_df['ci_high'],
                             alpha=0.18, color=P600_C, zorder=2)
    else:
        # lighter fill under the curve
        ax.fill_between(x_n4, 0, n4_df['r2'], alpha=0.13, color=N400_C, zorder=2)
        ax.fill_between(x_p6, 0, p6_df['r2'], alpha=0.13, color=P600_C, zorder=2)

    ax.plot(x_n4, n4_df['r2'], color=N400_C, lw=1.6, zorder=3, label='N400')
    ax.plot(x_p6, p6_df['r2'], color=P600_C, lw=1.6, zorder=3, label='P600')

    ax.axvline(n400_pct, color=N400_C, lw=0.9, ls='--', alpha=0.65, zorder=2)
    ax.axvline(p600_pct, color=P600_C, lw=0.9, ls='--', alpha=0.65, zorder=2)

    ax.set_xlim(0, 100)
    ax.set_ylim(0, 0.185)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(['0%', '25%', '50%', '75%', '100%'], fontsize=6.5)
    ax.set_yticks([0, 0.05, 0.10, 0.15])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    if col == 0:
        ax.set_ylabel('R²', fontsize=8.5)
    else:
        ax.set_yticklabels([])

    # stats box
    stats = f"t({m['df']}) = {m['t']:.2f}\n{fmt_p(m['p'])}"
    ax.text(0.03, 0.97, stats, transform=ax.transAxes, fontsize=6.2,
            va='top', ha='left', family='monospace',
            bbox=dict(boxstyle='round,pad=0.25', fc='white', alpha=0.85,
                      ec='#cccccc', lw=0.6))

    # peak % labels
    if abs(n400_pct - p600_pct) < 3:
        peak_r2 = max(n4_df['r2'].max(), p6_df['r2'].max())
        ax.text(n400_pct, peak_r2 * 1.06, f'{n400_pct:.0f}%',
                fontsize=6.5, ha='center', va='bottom', color='#555555')
    else:
        ax.text(n400_pct - 2, n4_df['r2'].max() * 1.07, f'{n400_pct:.0f}%',
                fontsize=6.5, ha='right', va='bottom', color=N400_C)
        ax.text(p600_pct + 2, p6_df['r2'].max() * 1.07, f'{p600_pct:.0f}%',
                fontsize=6.5, ha='left',  va='bottom', color=P600_C)

    # 8B highlight + emergent annotation
    if m['emergent']:
        ax.set_facecolor('#FFF6F6')
        for side in ('left', 'bottom', 'top', 'right'):
            ax.spines[side].set_visible(True)
            ax.spines[side].set_edgecolor(RED)
            ax.spines[side].set_linewidth(1.4)

        mid    = (n400_pct + p600_pct) / 2
        y_arr  = (n4_df['r2'].max() + p6_df['r2'].max()) / 2 * 0.55
        ax.annotate('', xy=(p600_pct, y_arr), xytext=(n400_pct, y_arr),
                    arrowprops=dict(arrowstyle='<->', color=RED, lw=1.2))
        ax.text(mid, y_arr + 0.007,
                'Layer-depth\nsegregation\nemerges',
                fontsize=5.8, ha='center', va='bottom', color=RED,
                bbox=dict(boxstyle='round,pad=0.22', fc='white', ec=RED, lw=0.7, alpha=0.95))

    title_c = RED if m['emergent'] else 'black'
    ax.set_title(m['name'], fontsize=8.5, fontweight='bold', pad=4, color=title_c)

    # ── Row 2: Peak strip ────────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1, col])
    ax2.set_xlim(-3, 103); ax2.set_ylim(-1.3, 1.5)
    ax2.axhline(0, color='#333333', lw=1.0, zorder=1)
    ax2.set_yticks([])
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.set_xticklabels(['0%', '', '50%', '', '100%'], fontsize=6.5)
    ax2.set_xlabel('Relative layer depth', fontsize=7.5)
    for sp in ax2.spines.values():
        sp.set_visible(False)
    ax2.text(-2, 0.03,  'Shallow', fontsize=5.8, ha='right', va='bottom', color='#999999')
    ax2.text(102, 0.03, 'Deep',    fontsize=5.8, ha='left',  va='bottom', color='#999999')
    if col == 0:
        ax2.set_ylabel('Peak\nLayer', fontsize=7.5, labelpad=2)

    MK   = 90
    same = abs(n400_pct - p600_pct) < 3

    if same:
        VOFF = 0.55
        ax2.scatter([n400_pct], [ VOFF], marker='v', s=MK, color=N400_C, zorder=4, clip_on=False)
        ax2.scatter([p600_pct], [-VOFF], marker='^', s=MK, color=P600_C, zorder=4, clip_on=False)
        ax2.text(n400_pct,  VOFF+0.28, f'N400  {n400_pct:.0f}%',
                 fontsize=6, ha='center', va='bottom', color=N400_C)
        ax2.text(p600_pct, -VOFF-0.28, f'P600  {p600_pct:.0f}%',
                 fontsize=6, ha='center', va='top',    color=P600_C)
        ax2.text(min(n400_pct+10, 88), 0.06, 'Δ = 0',
                 fontsize=7, ha='left', va='bottom', color='#666666',
                 bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='#cccccc', lw=0.6))
    else:
        # Separated (8B): N400 triangle high, Δ label in middle, P600 triangle low
        ax2.scatter([n400_pct], [1.05], marker='v', s=MK, color=N400_C, zorder=4, clip_on=False)
        ax2.scatter([p600_pct], [-0.55], marker='^', s=MK, color=P600_C, zorder=4, clip_on=False)
        ax2.text(n400_pct,  1.23, f'N400  {n400_pct:.0f}%',
                 fontsize=6, ha='center', va='bottom', color=N400_C)
        ax2.text(p600_pct, -0.83, f'P600  {p600_pct:.0f}%',
                 fontsize=6, ha='center', va='top',    color=P600_C)
        ax2.annotate('', xy=(p600_pct, 0), xytext=(n400_pct, 0),
                     arrowprops=dict(arrowstyle='<->', color=RED, lw=1.3))
        mid = (n400_pct + p600_pct) / 2
        ax2.text(mid, 0.18, 'Δ = 5 layers\n(+15% depth)',
                 fontsize=6.2, ha='center', va='bottom', color=RED,
                 bbox=dict(boxstyle='round,pad=0.22', fc='white', ec=RED, lw=0.7))

# ── Legend ────────────────────────────────────────────────────────────────────
h_n = mpatches.Patch(facecolor=N400_C, label='N400  (300–500 ms)')
h_p = mpatches.Patch(facecolor=P600_C, label='P600  (600–1000 ms)')
fig.legend(handles=[h_n, h_p], loc='upper right',
           bbox_to_anchor=(0.99, 0.99), fontsize=7.5,
           frameon=True, framealpha=0.9, edgecolor='#cccccc',
           handlelength=1.4, handleheight=0.9, ncol=2)

# ── Row labels ────────────────────────────────────────────────────────────────
fig.text(0.015, 0.71, 'R² by Layer',        fontsize=8.5, fontweight='bold',
         rotation=90, va='center', ha='center')
fig.text(0.015, 0.27, 'Peak Layer\nPosition', fontsize=8.5, fontweight='bold',
         rotation=90, va='center', ha='center')


# ── Save ──────────────────────────────────────────────────────────────────────
for ext in ('pdf', 'png'):
    fn = OUT / f'Figure3_CrossModel_Comparison.{ext}'
    fig.savefig(fn, dpi=300, bbox_inches='tight')
    print(f'Saved: {fn}')
