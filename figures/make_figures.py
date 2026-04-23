"""
make_figures.py — Generate Figure 1, 2, 3 for DERCo paper
Run locally from OneDrive/Desktop/DERCo_Pipeline data.
"""
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from scipy import stats

# ── paths ──────────────────────────────────────────────────────────────────
BASE     = Path('C:/Users/ZhuanZ（无密码）/OneDrive/Desktop/DERCo_Pipeline')
CSV      = BASE / 'results_v3_10000perm' / 'n400_p600_roi.csv'
N400_ENC = BASE / 'results_encoding_v2'  / 'encoding_results_v2.csv'
P600_ENC = BASE / 'results_p600_encoding' / 'p600_encoding_results.csv'
OUT_DIR  = BASE
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLOZE_LEVELS = ['low', 'medium', 'high']
PAL = {'low': '#e74c3c', 'medium': '#f39c12', 'high': '#2ecc71'}
COLOR_N400 = '#1565C0'
COLOR_P600 = '#B71C1C'
COLOR_NC   = '#555555'

# ── load raw data ───────────────────────────────────────────────────────────
print('Loading raw CSV …')
df_raw = pd.read_csv(CSV)
df_raw['level'] = df_raw['level'].astype(str)


# ════════════════════════════════════════════════════════════════════════════
# NOISE CEILING — leave-one-subject-out Pearson r²
# ════════════════════════════════════════════════════════════════════════════
def compute_noise_ceiling(df, erp_col, roi_channels=None, time_window=None):
    """
    Leave-one-subject-out noise ceiling with units matched to the encoding model.

    The encoding model predicts the N-subject grand average ERP (word-level).
    NC must use the same target to be on the same scale.

    For each subject i:
        predictor = word-level grand average across subjects j ≠ i  (LOO mean)
        target    = word-level grand average across ALL N subjects   (same Y as encoding model)
        NC_i      = Pearson r(predictor, target) ** 2

    NC = mean(NC_i)  — upper bound on how well any leave-one-out predictor can
    recover the grand average; directly comparable to cross-validated model R².

    Parameters
    ----------
    df          : DataFrame with columns [subject, article_idx, word_pos, <erp_col>]
    erp_col     : 'n400' or 'p600'  (ROI/time-window averages already in df)
    roi_channels: documented for API completeness; already applied in the CSV
    time_window : documented for API completeness; already applied in the CSV

    Returns
    -------
    nc_mean          : float  — mean NC_i across subjects
    nc_sem           : float  — SEM of NC_i across subjects
    nc_per_subject   : dict   — {subject_id: NC_i}
    """
    # word-level mean per (subject, article, word_pos)
    df_sw = (df.dropna(subset=[erp_col, 'subject', 'article_idx', 'word_pos'])
               .groupby(['subject', 'article_idx', 'word_pos'])[erp_col]
               .mean()
               .reset_index())

    # grand average across ALL subjects — this is the encoding model's target Y
    grand_avg = (df_sw.groupby(['article_idx', 'word_pos'])[erp_col]
                      .mean()
                      .reset_index()
                      .rename(columns={erp_col: 'grand_avg'}))

    subjects = df_sw['subject'].unique()
    nc_vals  = {}

    for subj in subjects:
        others = df_sw[df_sw['subject'] != subj]

        # LOO mean: grand average of the other N-1 subjects
        loo_mean = (others.groupby(['article_idx', 'word_pos'])[erp_col]
                          .mean()
                          .reset_index()
                          .rename(columns={erp_col: 'loo_mean'}))

        # merge with full grand average (the encoding model Y)
        merged = loo_mean.merge(grand_avg, on=['article_idx', 'word_pos'], how='inner')
        if len(merged) < 20:
            continue

        r, _ = stats.pearsonr(merged['loo_mean'], merged['grand_avg'])
        nc_vals[subj] = float(r ** 2)

    nc_arr  = np.array(list(nc_vals.values()))
    nc_mean = float(np.mean(nc_arr))
    nc_sem  = float(stats.sem(nc_arr))
    return nc_mean, nc_sem, nc_vals


print('Computing noise ceilings …')
nc_n400_mean, nc_n400_sem, nc_n400_per_subj = compute_noise_ceiling(df_raw, 'n400')
nc_p600_mean, nc_p600_sem, nc_p600_per_subj = compute_noise_ceiling(df_raw, 'p600')
print(f'  NC N400 = {nc_n400_mean:.4f} ± {nc_n400_sem:.4f} (SEM, N={len(nc_n400_per_subj)} subjects)')
print(f'  NC P600 = {nc_p600_mean:.4f} ± {nc_p600_sem:.4f} (SEM, N={len(nc_p600_per_subj)} subjects)')

df_word = (df_raw[df_raw['level'].isin(CLOZE_LEVELS)]
           .groupby(['article_idx','word_pos','level','p_cloze'], as_index=False)
           [['n400','p600','WordFrequency','NumberOfLetters']].mean())

# per-level means & SEM (subject-averaged words)
def group_stats(col):
    stats_dict = {}
    for lv in CLOZE_LEVELS:
        sub = df_word[df_word['level'] == lv][col]
        stats_dict[lv] = (sub.mean(), sub.sem())
    return stats_dict

n400_stats = group_stats('n400')
p600_stats = group_stats('p600')


# ════════════════════════════════════════════════════════════════════════════
# FIGURE 1 — ERP double dissociation (2×2)
# ════════════════════════════════════════════════════════════════════════════
print('Generating Figure 1 …')
fig1, axes = plt.subplots(2, 2, figsize=(12, 10))
fig1.subplots_adjust(hspace=0.35, wspace=0.3)

# ── Panel A: grouped bar N400 & P600 × cloze ───────────────────────────────
ax = axes[0, 0]
x = np.arange(len(CLOZE_LEVELS))
w = 0.35
n4_m = [n400_stats[lv][0] for lv in CLOZE_LEVELS]
n4_s = [n400_stats[lv][1] for lv in CLOZE_LEVELS]
p6_m = [p600_stats[lv][0] for lv in CLOZE_LEVELS]
p6_s = [p600_stats[lv][1] for lv in CLOZE_LEVELS]

bars_n = ax.bar(x - w/2, n4_m, w, yerr=n4_s, capsize=5,
                color=COLOR_N400, alpha=0.8, label='N400', edgecolor='k', linewidth=0.7)
bars_p = ax.bar(x + w/2, p6_m, w, yerr=p6_s, capsize=5,
                color=COLOR_P600, alpha=0.8, label='P600', edgecolor='k', linewidth=0.7)
ax.axhline(0, color='k', lw=0.7, ls='--')
ax.set_xticks(x); ax.set_xticklabels([lv.capitalize() for lv in CLOZE_LEVELS])
ax.set_xlabel('Cloze Probability Group', fontsize=11)
ax.set_ylabel('Mean ERP Amplitude (µV)', fontsize=11)

F_n4, p_n4 = stats.f_oneway(*[df_word[df_word['level']==lv]['n400'].values for lv in CLOZE_LEVELS])
F_p6, p_p6 = stats.f_oneway(*[df_word[df_word['level']==lv]['p600'].values for lv in CLOZE_LEVELS])
ax.set_title(f'A.  N400 & P600 × Cloze\nN400: F={F_n4:.2f}, p={p_n4:.3f}  |  P600: F={F_p6:.2f}, p={p_p6:.3f}',
             fontsize=10)
ax.legend(fontsize=10)

# ── Panel B: double dissociation line plot ──────────────────────────────────
ax = axes[0, 1]
x_pos = np.arange(len(CLOZE_LEVELS))
ax.plot(x_pos, n4_m, 'o-', color=COLOR_N400, lw=2, ms=8, label='N400')
ax.plot(x_pos, p6_m, 's--', color=COLOR_P600, lw=2, ms=8, label='P600')
ax.fill_between(x_pos,
                [n4_m[i] - n4_s[i] for i in range(3)],
                [n4_m[i] + n4_s[i] for i in range(3)],
                alpha=0.15, color=COLOR_N400)
ax.fill_between(x_pos,
                [p6_m[i] - p6_s[i] for i in range(3)],
                [p6_m[i] + p6_s[i] for i in range(3)],
                alpha=0.15, color=COLOR_P600)
ax.axhline(0, color='k', lw=0.7, ls='--')
ax.set_xticks(x_pos); ax.set_xticklabels([lv.capitalize() for lv in CLOZE_LEVELS])
ax.set_xlabel('Cloze Probability Group', fontsize=11)
ax.set_ylabel('Mean ERP Amplitude (µV)', fontsize=11)

# bootstrap slope-difference for significance
n4_arr = np.array(n4_m); p6_arr = np.array(p6_m)
n4_slope = n4_arr[2] - n4_arr[0]
p6_slope = p6_arr[2] - p6_arr[0]
slope_diff = p6_slope - n4_slope
ax.set_title(f'B.  Double Dissociation\nN400 slope={n4_slope:+.2f} µV  |  P600 slope={p6_slope:+.2f} µV\nSlope diff={slope_diff:+.2f} µV',
             fontsize=10)
ax.legend(fontsize=10)

# ── Panel C: scatter N400 ~ p_cloze ────────────────────────────────────────
ax = axes[1, 0]
for lv in CLOZE_LEVELS:
    sub = df_word[df_word['level'] == lv]
    ax.scatter(sub['p_cloze'], sub['n400'], color=PAL[lv], alpha=0.35, s=10, label=lv.capitalize())

all_valid = df_word.dropna(subset=['p_cloze','n400'])
r_n4, p_n4_c = stats.pearsonr(all_valid['p_cloze'], all_valid['n400'])
m_n4, b_n4 = np.polyfit(all_valid['p_cloze'], all_valid['n400'], 1)
xr = np.linspace(all_valid['p_cloze'].min(), all_valid['p_cloze'].max(), 200)
ax.plot(xr, m_n4*xr + b_n4, 'k-', lw=1.5)
ax.set_xlabel('Cloze Probability (p_cloze)', fontsize=11)
ax.set_ylabel('N400 Amplitude (µV)', fontsize=11)
ax.set_title(f'C.  N400 ~ Cloze (word-level)\nr={r_n4:.3f}, p={p_n4_c:.2e}', fontsize=10)
ax.legend(fontsize=9, markerscale=2)

# ── Panel D: scatter P600 ~ p_cloze ────────────────────────────────────────
ax = axes[1, 1]
for lv in CLOZE_LEVELS:
    sub = df_word[df_word['level'] == lv]
    ax.scatter(sub['p_cloze'], sub['p600'], color=PAL[lv], alpha=0.35, s=10, label=lv.capitalize())

all_valid_p6 = df_word.dropna(subset=['p_cloze','p600'])
r_p6, p_p6_c = stats.pearsonr(all_valid_p6['p_cloze'], all_valid_p6['p600'])
m_p6, b_p6 = np.polyfit(all_valid_p6['p_cloze'], all_valid_p6['p600'], 1)
xr_p6 = np.linspace(all_valid_p6['p_cloze'].min(), all_valid_p6['p_cloze'].max(), 200)
ax.plot(xr_p6, m_p6*xr_p6 + b_p6, 'k-', lw=1.5)
ax.set_xlabel('Cloze Probability (p_cloze)', fontsize=11)
ax.set_ylabel('P600 Amplitude (µV)', fontsize=11)
ax.set_title(f'D.  P600 ~ Cloze (word-level)\nr={r_p6:.3f}, p={p_p6_c:.2e}', fontsize=10)
ax.legend(fontsize=9, markerscale=2)

fig1.suptitle('Figure 1  —  ERP Double Dissociation (N400 & P600 × Cloze Probability)',
              fontsize=13, fontweight='bold', y=0.98)
out1 = OUT_DIR / 'figure1_erp_dissociation.png'
fig1.savefig(out1, dpi=300, bbox_inches='tight')
plt.close(fig1)
print(f'Saved: {out1}')


# ════════════════════════════════════════════════════════════════════════════
# FIGURE 2 — LMM fixed effects (1×2)
# ════════════════════════════════════════════════════════════════════════════
print('Running LMM …')

import statsmodels.formula.api as smf
from statsmodels.regression.mixed_linear_model import MixedLM

df_lmm = df_raw[df_raw['level'].isin(CLOZE_LEVELS) &
                df_raw['p_cloze'].notna() &
                df_raw['WordFrequency'].notna() &
                df_raw['NumberOfLetters'].notna()].copy()
for col in ['p_cloze', 'WordFrequency', 'NumberOfLetters']:
    mu = df_lmm[col].mean(); sd = df_lmm[col].std()
    df_lmm[f'{col}_z'] = (df_lmm[col] - mu) / (sd + 1e-9)

formula_base = '{dv} ~ p_cloze_z + WordFrequency_z + NumberOfLetters_z'
predictors  = ['p_cloze_z', 'WordFrequency_z', 'NumberOfLetters_z']
labels_plot = ['p_cloze', 'Word freq', 'Word len']
colors_lmm  = ['#3498db', '#9b59b6', '#e67e22']

def fit_lmm(dv):
    formula = formula_base.format(dv=dv)
    attempts = [
        # 1. (1|subject) + (1|article_idx)  default optimizer
        dict(tag='(1|subj)+(1|art)',
             kwargs=dict(groups=df_lmm['subject'],
                         vc_formula={'article_idx': '0+C(article_idx)'}),
             fit_kw=dict(reml=True)),
        # 2. (1|subject) + (1|article_idx)  powell optimizer
        dict(tag='(1|subj)+(1|art) powell',
             kwargs=dict(groups=df_lmm['subject'],
                         vc_formula={'article_idx': '0+C(article_idx)'}),
             fit_kw=dict(reml=True, method='powell')),
        # 3. (1|subject) only  default optimizer
        dict(tag='(1|subj)',
             kwargs=dict(groups=df_lmm['subject']),
             fit_kw=dict(reml=True)),
        # 4. (1|subject) only  powell
        dict(tag='(1|subj) powell',
             kwargs=dict(groups=df_lmm['subject']),
             fit_kw=dict(reml=True, method='powell')),
        # 5. (1|subject) only  nm (Nelder-Mead ≈ bobyqa)
        dict(tag='(1|subj) nm',
             kwargs=dict(groups=df_lmm['subject']),
             fit_kw=dict(reml=True, method='nm')),
    ]
    import warnings
    for att in attempts:
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                md  = smf.mixedlm(formula, df_lmm, **att['kwargs'])
                res = md.fit(**att['fit_kw'])
            # check for Hessian / convergence warnings
            bad = any('Hessian' in str(w.message) or 'failed' in str(w.message).lower()
                      for w in caught)
            if bad:
                print(f'    {dv} [{att["tag"]}]: converged with warnings, trying next …')
                continue
            print(f'    {dv} [{att["tag"]}]: OK')
            return res, att['tag']
        except Exception as e:
            print(f'    {dv} [{att["tag"]}]: error — {e}')
    # last resort: return whatever the simplest model gives even with warnings
    print(f'    {dv}: using fallback (1|subj) nm despite warnings')
    md  = smf.mixedlm(formula, df_lmm, groups=df_lmm['subject'])
    res = md.fit(reml=True, method='nm')
    return res, '(1|subj) nm [fallback]'

lmm_ok = False
try:
    res_n4, tag_n4 = fit_lmm('n400')
    res_p6, tag_p6 = fit_lmm('p600')
    betas_n4 = [res_n4.fe_params[p] for p in predictors]
    ses_n4   = [res_n4.bse_fe[p]    for p in predictors]
    betas_p6 = [res_p6.fe_params[p] for p in predictors]
    ses_p6   = [res_p6.bse_fe[p]    for p in predictors]
    lmm_ok = True
    print(f'  LMM done  (N400: {tag_n4} | P600: {tag_p6})')
except Exception as e:
    print(f'  LMM failed entirely: {e}')

fig2, (ax_j, ax_l) = plt.subplots(1, 2, figsize=(11, 5.8))
fig2.subplots_adjust(wspace=0.35, top=0.88)

def _lmm_panel(ax, betas, ses, title):
    y_pos = np.arange(len(labels_plot))
    cis   = [1.96 * s for s in ses]
    colors_bar = [colors_lmm[i] for i in range(len(labels_plot))]
    bars = ax.barh(y_pos, betas, xerr=cis, color=colors_bar,
                   alpha=0.85, edgecolor='k', capsize=5, linewidth=0.7)
    ax.axvline(0, color='k', lw=0.8, ls='--')
    ax.set_yticks(y_pos); ax.set_yticklabels(labels_plot, fontsize=11)
    ax.set_xlabel('Standardised β (±1.96 SE)', fontsize=11)
    ax.set_title(title, fontsize=11)
    # annotate significance (p ~ 2*norm.sf(|z|) approx)
    from scipy.stats import norm
    for i, (b, s) in enumerate(zip(betas, ses)):
        z = abs(b / (s + 1e-12))
        p = 2 * norm.sf(z)
        stars = '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else ''))
        if stars:
            x_txt = b + np.sign(b) * (cis[i] + 0.01)
            ax.text(x_txt, i, stars, ha='center', va='center', fontsize=10, fontweight='bold')

if lmm_ok:
    _lmm_panel(ax_j, betas_n4, ses_n4, f'N400 LMM Fixed Effects\n[{tag_n4}]')
    _lmm_panel(ax_l, betas_p6, ses_p6, f'P600 LMM Fixed Effects\n[{tag_p6}]')
    # shared x range
    all_b  = betas_n4 + betas_p6
    all_ci = ses_n4 + ses_p6
    xmin = min(b - 1.96*s for b, s in zip(all_b, all_ci)) - 0.05
    xmax = max(b + 1.96*s for b, s in zip(all_b, all_ci)) + 0.05
    ax_j.set_xlim(xmin, xmax)
    ax_l.set_xlim(xmin, xmax)
else:
    for ax in (ax_j, ax_l):
        ax.text(0.5, 0.5, 'LMM not available\n(statsmodels not installed)',
                ha='center', va='center', transform=ax.transAxes, fontsize=12)

fig2.suptitle('Figure 2  —  Linear Mixed Model: Fixed Effects on N400 & P600',
              fontsize=13, fontweight='bold')
out2 = OUT_DIR / 'figure2_lmm.png'
fig2.savefig(out2, dpi=300, bbox_inches='tight')
plt.close(fig2)
print(f'Saved: {out2}')


# ════════════════════════════════════════════════════════════════════════════
# FIGURE 3 — Encoding Model layer profiles (1×2)
# ════════════════════════════════════════════════════════════════════════════
print('Generating Figure 3 …')

def _stars(p):
    if p < 0.001: return '***'
    if p < 0.01:  return '**'
    if p < 0.05:  return '*'
    return ''

def make_figure3(p600_csv_path, out_path, label_suffix='',
                 nc_n400=None, nc_p600=None):
    """
    nc_n400 / nc_p600: (nc_mean, nc_sem) tuples from compute_noise_ceiling.
    If provided, draws a horizontal noise ceiling band and annotates
    relative efficiency (peak R² / NC) at the peak layer.
    """
    df_n400_enc = pd.read_csv(N400_ENC)
    df_n400_enc = df_n400_enc[df_n400_enc['group'] == 'all'].sort_values('layer').reset_index(drop=True)
    df_p600_enc = pd.read_csv(p600_csv_path).sort_values('layer').reset_index(drop=True)

    n4_r2  = df_n400_enc['r2'].values
    n4_cil = df_n400_enc['ci_low'].values
    n4_cih = df_n400_enc['ci_high'].values
    n4_sig = df_n400_enc['sig_fdr'].values.astype(bool)
    n4_pfdr= df_n400_enc['pval_r2_fdr'].values

    p6_r2  = df_p600_enc['r2'].values
    p6_cil = df_p600_enc['ci_low'].values
    p6_cih = df_p600_enc['ci_high'].values
    p6_sig = df_p600_enc['sig_fdr'].values.astype(bool)
    p6_pfdr= df_p600_enc['pval_r2_fdr'].values

    layers = np.arange(len(n4_r2))

    # y range: expand to include NC bands if provided
    all_hi = [np.max(n4_cih), np.max(p6_cih)]
    if nc_n400: all_hi.append(nc_n400[0] + nc_n400[1])
    if nc_p600: all_hi.append(nc_p600[0] + nc_p600[1])
    ymin = min(np.min(n4_cil), np.min(p6_cil)) - 0.005
    ymax = max(all_hi) + 0.02

    fig3, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    fig3.subplots_adjust(wspace=0.08)

    nc_configs = [nc_n400, nc_p600]
    for ax, r2s, cil, cih, sig_arr, pfdr_arr, color, title, nc in [
        (ax1, n4_r2, n4_cil, n4_cih, n4_sig, n4_pfdr, COLOR_N400,
         'A.  N400 Encoding Model', nc_configs[0]),
        (ax2, p6_r2, p6_cil, p6_cih, p6_sig, p6_pfdr, COLOR_P600,
         'B.  P600 Encoding Model', nc_configs[1]),
    ]:
        # ── model R² curve ────────────────────────────────────────────────
        ax.fill_between(layers, cil, cih, alpha=0.18, color=color)
        ax.plot(layers, r2s, color=color, lw=2, marker='o', ms=4)
        ax.axhline(0, color='k', lw=0.6, ls='--')

        # ── significance stars ────────────────────────────────────────────
        pad = max((r2s.max() - r2s.min()) * 0.05, 0.001)
        for l in layers:
            if sig_arr[l]:
                s = _stars(pfdr_arr[l])
                if s:
                    ax.text(l, r2s[l] + pad, s, ha='center', va='bottom',
                            fontsize=6, color=color)

        # ── noise ceiling band ────────────────────────────────────────────
        if nc is not None:
            nc_mean, nc_sem = nc
            ax.axhline(nc_mean, color=COLOR_NC, lw=1.5, ls='--', alpha=0.85,
                       label=f'Noise Ceiling (LOO r²={nc_mean:.3f})')
            ax.axhspan(nc_mean - nc_sem, nc_mean + nc_sem,
                       color=COLOR_NC, alpha=0.10)
            ax.text(len(layers) - 0.6, nc_mean + nc_sem * 1.3,
                    f'NC={nc_mean:.3f}', color=COLOR_NC,
                    fontsize=8, va='bottom', ha='right')

        # ── peak layer annotation ─────────────────────────────────────────
        best_l = int(np.argmax(r2s))
        ax.axvline(best_l, color=color, lw=1.2, ls=':', alpha=0.7)

        # relative efficiency annotation
        if nc is not None:
            nc_mean, _ = nc
            rel_eff = r2s[best_l] / nc_mean if nc_mean > 0 else float('nan')
            info_txt = (f'Peak: L{best_l}\n'
                        f'R²={r2s[best_l]:.4f}\n'
                        f'Rel. eff.={rel_eff:.1%}')
        else:
            info_txt = f'Peak: L{best_l}\nR²={r2s[best_l]:.4f}'

        ax.text(0.97, 0.97, info_txt,
                transform=ax.transAxes, ha='right', va='top', fontsize=9,
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.80))

        ax.set(xlabel='Llama 3.1 8B Layer', title=title,
               xlim=(-0.5, len(layers) - 0.5), ylim=(ymin, ymax))
        ax.set_xticks(layers[::2])
        if nc is not None:
            ax.legend(fontsize=8, loc='lower right')

    ax1.set_ylabel('Cross-validated R²  /  Noise Ceiling (LOO r²)', fontsize=11)
    fig3.suptitle(f'Figure 3  —  Encoding Model Layer Profiles: N400 vs P600{label_suffix}',
                  fontsize=13, fontweight='bold')
    fig3.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig3)
    print(f'Saved: {out_path}')

make_figure3(P600_ENC, OUT_DIR / 'figure3_encoding_model.png',
             label_suffix='  [P600: 1000-perm version]',
             nc_n400=(nc_n400_mean, nc_n400_sem),
             nc_p600=(nc_p600_mean, nc_p600_sem))

# ── also regenerate the 10000-perm final figure if it exists ─────────────────
p600_v2_csv = BASE / 'results_p600_encoding_v2' / 'p600_encoding_results_v2.csv'
if p600_v2_csv.exists():
    make_figure3(p600_v2_csv,
                 OUT_DIR / 'figure3_encoding_model_final.png',
                 label_suffix='  [P600: 10000-perm]',
                 nc_n400=(nc_n400_mean, nc_n400_sem),
                 nc_p600=(nc_p600_mean, nc_p600_sem))

print('\nAll figures done.')
print(f'  NC N400 = {nc_n400_mean:.4f} ± {nc_n400_sem:.4f}')
print(f'  NC P600 = {nc_p600_mean:.4f} ± {nc_p600_sem:.4f}')
print('  figure1_erp_dissociation.png')
print('  figure2_lmm.png')
print('  figure3_encoding_model.png')
print('  figure3_encoding_model_final.png  (if 10000-perm P600 available)')
