"""
DERCo Comprehensive Analysis v3
Adds on top of v2:
  - ROI electrodes: Cz, CPz, Pz, CP1, CP2 (confirmed from DERCo montage)
  - P600 window 600-1000ms analysis + cloze stratification
  - P600 vs N400 slope-difference test (linregress slope + bootstrap on the
    slope difference; this is NOT a 2×3 mixed ANOVA — see audit item A4)
  - Topomaps: N400 (300-500ms) and P600 (600-1000ms) per cloze group
  - RSA permutation test upgraded to 10000 iterations with joblib parallel
"""
import os, sys, pickle, warnings, time
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from scipy import stats
from scipy.spatial.distance import pdist, squareform
from statsmodels.stats.multitest import fdrcorrection
import statsmodels.formula.api as smf
import statsmodels.api as sm
from joblib import Parallel, delayed

warnings.filterwarnings('ignore')

BASE     = Path('/root/autodl-tmp/derco_pipeline')
EEG_DIR  = BASE / 'data' / 'eeg' / 'preprocessed'
ACT_DIR  = BASE / 'llm_activations'
OUT_DIR  = BASE / 'results_v3_10000perm'
OUT_DIR.mkdir(exist_ok=True)

N400_TMIN, N400_TMAX   = 0.300, 0.500
P600_TMIN,  P600_TMAX  = 0.600, 1.000
BASELINE_TMIN, BASELINE_TMAX = -0.200, 0.000

# ROI: central-parietal electrodes for N400/P600
ROI_CH = ['Cz', 'CPz', 'Pz', 'CP1', 'CP2']
# Fallback broader set if some ROI electrodes missing
BROAD_CH = ['Cz','CPz','FCz','Pz','Fz','CP1','CP2','FC1','FC2',
            'C3','C4','P3','P4','C1','C2','CP3','CP4']

CLOZE_LEVELS = ['low', 'medium', 'high']
N_PERM       = 10000
N_BOOT       = 1000
SEED         = 42
rng          = np.random.default_rng(SEED)

SUBJECT_FILES = {
  "RRO98":{"article_4":"65d78b5d47a5b700534100fe","article_1":"65d78b386d0cb80ab11aa0a2","article_3":"65d78b580d9acb0054c2dfd7","article_2":"65d78b4c0d9acb0055c2e06a","article_0":"65d78b326d0cb80aab1aa329"},
  "QPF42":{"article_3":"65d788c1c3ab490ab746b6a5","article_1":"65d788b24e602e005e40fe21","article_4":"65d788da4e602e005e40fe41","article_0":"65d788b047a5b7005340fe61","article_2":"65d788c2c3ab490ab746b6a7"},
  "MRB47":{"article_1":"65d787a06d0cb80aab1aa1ea","article_2":"65d787a96d0cb80ab21aa01a","article_4":"65d787c0c3ab490ab446b53e","article_3":"65d787bdc3ab490ab846bc8d","article_0":"65d787954e602e004f40ff4e"},
  "JPY86":{"article_1":"65d784de4e602e005740ff52","article_2":"65d784f20d9acb004bc2e947","article_0":"65d784dd47a5b7004c410b99","article_3":"65d7850147a5b7004b4106b1","article_4":"65d784fb0d9acb0046c2e631"},
  "SIT48":{"article_4":"65d78e0147a5b7005840ffba","article_2":"65d78df16d0cb80ab91a96a5","article_0":"65d78dda6d0cb80abe1a9249","article_3":"65d78dfac3ab490ac646b044","article_1":"65d78de10d9acb0046c2e8fd"},
  "WJX11":{"article_0":"65d78f7f47a5b7005b41024f","article_2":"65d78f9047a5b700584100a5","article_3":"65d78f970d9acb0061c2df56","article_1":"65d78f8547a5b7005b410254","article_4":"65d78f9fc3ab490ac646b21f"},
  "QFT39":{"article_1":"65d7886e6d0cb80aaa1a9b99","article_2":"65d788750d9acb0054c2dea0","article_3":"65d788836d0cb80ab11a9ec7","article_0":"65d7886b4e602e00574100e2","article_4":"65d7889e6d0cb80ab11a9ecb"},
  "TRA37":{"article_1":"65d78e236d0cb80abe1a9284","article_3":"65d78e41c3ab490ab446b791","article_2":"65d78e3647a5b7005840ffe1","article_0":"65d78e150d9acb0055c2e208","article_4":"65d78e514e602e0057410416"},
  "SAB93":{"article_0":"65d78d47c3ab490abf46affa","article_3":"65d78dbe6d0cb80abe1a9239","article_1":"65d78d7fc3ab490abf46b034","article_4":"65d78dd047a5b700524100fc","article_2":"65d78da86d0cb80ab91a9685"},
  "ACB71":{"article_4":"65d78468c3ab490ab446b3a5","article_2":"65d7844c47a5b7004c410a2c","article_1":"65d7844247a5b7004b410647","article_3":"65d7845747a5b70042410c21","article_0":"65d784390d9acb004cc2ee83"},
  "OLW10":{"article_4":"65d7885ac3ab490ab746b63a","article_1":"65d78829c3ab490ab746b621","article_2":"65d7883d4e602e005e40fdcf","article_3":"65d788490d9acb0045c2e527","article_0":"65d7881f0d9acb0054c2de68"},
  "LRK01":{"article_2":"65d786d76d0cb80ab11a9d6e","article_1":"65d786c2c3ab490ab746b4d6","article_3":"65d786d84e602e005e40fc33","article_0":"65d786b90d9acb004bc2eb52","article_4":"65d786eb4e602e005e40fc5d"},
  "QPI83":{"article_4":"65d789206d0cb80aab1aa278","article_2":"65d788f647a5b7005340fee2","article_0":"65d788eec3ab490ab746b6be","article_3":"65d7890f0d9acb0055c2deef","article_1":"65d788f747a5b7004b410ac3"},
  "HMK96":{"article_0":"65d7847e47a5b7004b410663","article_3":"65d784a3c3ab490ab446b3af","article_2":"65d784976d0cb80ab21a9ca6","article_1":"65d7848747a5b7004c410b40","article_4":"65d784c76d0cb80ab11a9baa"},
  "LYY64":{"article_2":"65d787100d9acb0054c2ddb7","article_4":"65d7873c4e602e005e40fcd1","article_3":"65d7871f0d9acb0054c2ddc0","article_1":"65d787044e602e005640fe60","article_0":"65d7870447a5b7004c410d30"},
  "WHR08":{"article_4":"65d78f6447a5b7005b410228","article_3":"65d78f58c3ab490ab746b943","article_2":"65d78f4c0d9acb0055c2e23d","article_0":"65d78f37c3ab490ac646b163","article_1":"65d78f426d0cb80ab11aa31a"},
  "USQ95":{"article_2":"65d78ed447a5b7005b4101af","article_1":"65d78ec2c3ab490abf46b127","article_0":"65d78eac6d0cb80abe1a9309","article_4":"65d78ee80d9acb005bc2e385","article_3":"65d78edc47a5b7005b4101bf"},
  "MNY88":{"article_2":"65d787586d0cb80ab11a9db3","article_3":"65d787660d9acb005bc2dd7b","article_1":"65d78757c3ab490ab846bc8a","article_0":"65d7874c6d0cb80ab11a9daf","article_4":"65d78772c3ab490ab746b554"},
  "WAL74":{"article_1":"65d78eff4e602e005d41019f","article_3":"65d78f19c3ab490ac646b14f","article_0":"65d78ef54e602e005e41050f","article_2":"65d78f1047a5b7005841006b","article_4":"65d78f240d9acb0061c2df0f"},
  "NXB64":{"article_3":"65d788084e602e005d40fb76","article_0":"65d787e24e602e005e40fd8b","article_2":"65d787f90d9acb0055c2de50","article_4":"65d7880c47a5b7004b41098b","article_1":"65d787e40d9acb0055c2de49"},
  "DGR11":{"article_1":"65d77c124e602e005740f87f","article_4":"65d77c37c3ab490ab446afce","article_2":"65d77c194e602e005640f88c","article_3":"65d77c21c3ab490aaf46b171","article_0":"65d77bdd4e602e004e40fb01"},
  "UJM92":{"article_1":"65d78e714e602e005d410146","article_4":"65d78e9a0d9acb0060c2dd75","article_0":"65d78e6b47a5b70052410145","article_3":"65d78e8f4e602e005d410151","article_2":"65d78e7d47a5b7005241014f"},
}

def parse_pos(w):
    try:    return int(str(w).rsplit('_',1)[-1])
    except: return np.nan

def parse_art(w):
    try:    return int(str(w).rsplit('_',2)[-2])
    except: return np.nan

def pick_roi(ep, roi=ROI_CH, fallback=BROAD_CH):
    avail = [c for c in roi if c in ep.ch_names]
    if len(avail) == 0:
        avail = [c for c in fallback if c in ep.ch_names] or ep.ch_names[:5]
    return avail

# ══════════════════════════════════════════════
# PART 0 – Baseline check + electrode verification
# ══════════════════════════════════════════════
print('='*62)
print('PART 0: Baseline check + electrode verification')
print('='*62)
import mne
mne.set_log_level('ERROR')

sample_fif = EEG_DIR / 'RRO98' / 'article_0' / 'preprocessed_epoch.fif'
ep_tmp = mne.read_epochs(str(sample_fif), preload=True, verbose=False)
print(f'Baseline from .fif metadata: {ep_tmp.baseline}')
print(f'Epoch time range: {ep_tmp.times[0]:.3f} to {ep_tmp.times[-1]:.3f} s')
print(f'Available channels ({len(ep_tmp.ch_names)}): {ep_tmp.ch_names[:20]}')
roi_found = [c for c in ROI_CH if c in ep_tmp.ch_names]
roi_miss   = [c for c in ROI_CH if c not in ep_tmp.ch_names]
print(f'ROI found:   {roi_found}')
print(f'ROI missing: {roi_miss}')
if len(roi_miss) > 0:
    # Try case-insensitive match
    ch_lower = {c.lower(): c for c in ep_tmp.ch_names}
    for m in roi_miss:
        if m.lower() in ch_lower:
            print(f'  -> case match: {m} -> {ch_lower[m.lower()]}')
            ROI_CH = [ch_lower[m.lower()] if c==m else c for c in ROI_CH]
del ep_tmp

# ══════════════════════════════════════════════
# PART 1 – Reload EEG: N400 + P600 + topomaps
# ══════════════════════════════════════════════
print('\n' + '='*62)
print('PART 1: Extracting N400 (300-500ms) and P600 (600-1000ms)')
print('  ROI electrodes:', ROI_CH)
print('='*62)

n400_cache = BASE / 'results_v3' / 'n400_p600_roi.csv'
topo_cache = BASE / 'results_v3' / 'topo_data.pkl'

if n400_cache.exists() and topo_cache.exists():
    print('  Loading cached N400/P600 data...')
    df_n400 = pd.read_csv(n400_cache)
    with open(topo_cache, 'rb') as f:
        topo_data = pickle.load(f)
else:
    records = []
    # topo_data[comp][lv] = list of (evoked_data, times, info) per subject-article
    topo_data = {
        'n400': {lv: [] for lv in CLOZE_LEVELS},
        'p600': {lv: [] for lv in CLOZE_LEVELS},
    }
    subjects = list(SUBJECT_FILES.keys())
    for si, subj in enumerate(subjects):
        print(f'  {subj} ({si+1}/{len(subjects)})', flush=True)
        for art, _ in SUBJECT_FILES[subj].items():
            fif = EEG_DIR / subj / art / 'preprocessed_epoch.fif'
            if not fif.exists(): continue
            try:
                ep = mne.read_epochs(str(fif), preload=True, verbose=False)
                ep.apply_baseline((BASELINE_TMIN, BASELINE_TMAX))
            except Exception as e:
                print(f'    WARN {subj}/{art}: {e}'); continue

            roi   = pick_roi(ep)
            art_idx = int(art.split('_')[1])
            meta  = ep.metadata
            if meta is None: continue

            # ROI N400 and P600
            ep_roi = ep.copy().pick(roi)
            t_n4   = (ep.times >= N400_TMIN) & (ep.times <= N400_TMAX)
            t_p6   = (ep.times >= P600_TMIN)  & (ep.times <= P600_TMAX)
            amp_n4 = ep_roi.get_data()[:, :, t_n4].mean(axis=(1,2)) * 1e6
            amp_p6 = ep_roi.get_data()[:, :, t_p6].mean(axis=(1,2)) * 1e6

            for i, row in enumerate(meta.itertuples()):
                lv  = getattr(row, 'level',   np.nan)
                pc  = getattr(row, 'p_cloze', np.nan)
                wf  = getattr(row, 'WordFrequency',  np.nan)
                nl  = getattr(row, 'NumberOfLetters', np.nan)
                wk  = str(getattr(row, 'word', ''))
                pos = parse_pos(wk)
                records.append({'subject': subj, 'article_idx': art_idx,
                                 'word_pos': pos, 'word': wk,
                                 'p_cloze': pc, 'level': lv,
                                 'WordFrequency': wf, 'NumberOfLetters': nl,
                                 'n400': amp_n4[i], 'p600': amp_p6[i]})

            # Topomap data: per-level evoked (full scalp)
            for lv in CLOZE_LEVELS:
                if meta is None: continue
                lv_mask = [str(getattr(row,'level',''))== lv
                           for row in meta.itertuples()]
                if sum(lv_mask) < 2: continue
                ep_lv = ep[lv_mask]
                # Average across trials → evoked, store data + info
                ev = ep_lv.average()
                topo_data['n400'][lv].append({
                    'data': ev.data,   # (n_ch, n_times)
                    'times': ev.times,
                    'info': ev.info,
                })
                topo_data['p600'][lv].append({
                    'data': ev.data,
                    'times': ev.times,
                    'info': ev.info,
                })

    df_n400 = pd.DataFrame(records)
    df_n400.to_csv(n400_cache, index=False)
    with open(topo_cache, 'wb') as f:
        pickle.dump(topo_data, f)
    print(f'  Saved {len(df_n400)} rows + topomap data')

df_n400['surprisal'] = -np.log2(df_n400['p_cloze'].clip(lower=1e-4))
df_valid = df_n400[df_n400['level'].isin(CLOZE_LEVELS) & df_n400['word_pos'].notna()].copy()

# Word-level means
word_mean = (df_valid.groupby(['article_idx','word_pos','level','p_cloze',
                                'WordFrequency','NumberOfLetters'])
                     .agg(n400_mean=('n400','mean'),
                          n400_sem=('n400', lambda x: x.std(ddof=1)/np.sqrt(len(x))),
                          p600_mean=('p600','mean'),
                          p600_sem=('p600', lambda x: x.std(ddof=1)/np.sqrt(len(x))),
                          n_subj=('n400','count'))
                     .reset_index())
word_mean['surprisal'] = -np.log2(word_mean['p_cloze'].clip(lower=1e-4))

# ── N400 group stats ──
group_n4 = word_mean.groupby('level').agg(
    mean=('n400_mean','mean'),
    sem=('n400_mean', lambda x: x.std(ddof=1)/np.sqrt(len(x))),
    n=('n400_mean','count')
).reindex(CLOZE_LEVELS)

groups_n4 = [word_mean[word_mean['level']==lv]['n400_mean'].values for lv in CLOZE_LEVELS]
F_n4, p_n4 = stats.f_oneway(*groups_n4)
pairs = [('low','medium'),('medium','high'),('low','high')]
t_n4 = [stats.ttest_ind(word_mean[word_mean['level']==a]['n400_mean'],
                         word_mean[word_mean['level']==b]['n400_mean']) for a,b in pairs]
raw_p_n4 = [t[1] for t in t_n4]
rej_n4, pfdr_n4 = fdrcorrection(raw_p_n4, alpha=0.05)

print(f'\nN400 (ROI, baseline-corrected):')
print(group_n4[['mean','sem','n']].to_string())
print(f'ANOVA: F={F_n4:.3f}, p={p_n4:.4f}')
for i,(a,b) in enumerate(pairs):
    print(f'  {a} vs {b}: t={t_n4[i][0]:.3f}, p_FDR={pfdr_n4[i]:.4f}, sig={rej_n4[i]}')

# ── P600 group stats ──
group_p6 = word_mean.groupby('level').agg(
    mean=('p600_mean','mean'),
    sem=('p600_mean', lambda x: x.std(ddof=1)/np.sqrt(len(x))),
    n=('p600_mean','count')
).reindex(CLOZE_LEVELS)

groups_p6 = [word_mean[word_mean['level']==lv]['p600_mean'].values for lv in CLOZE_LEVELS]
F_p6, p_p6 = stats.f_oneway(*groups_p6)
t_p6 = [stats.ttest_ind(word_mean[word_mean['level']==a]['p600_mean'],
                         word_mean[word_mean['level']==b]['p600_mean']) for a,b in pairs]
raw_p_p6 = [t[1] for t in t_p6]
rej_p6, pfdr_p6 = fdrcorrection(raw_p_p6, alpha=0.05)

print(f'\nP600 (ROI, baseline-corrected):')
print(group_p6[['mean','sem','n']].to_string())
print(f'ANOVA: F={F_p6:.3f}, p={p_p6:.4f}')
for i,(a,b) in enumerate(pairs):
    print(f'  {a} vs {b}: t={t_p6[i][0]:.3f}, p_FDR={pfdr_p6[i]:.4f}, sig={rej_p6[i]}')

# ══════════════════════════════════════════════
# PART 2 – P600 vs N400 slope difference
# ══════════════════════════════════════════════
print('\n' + '='*62)
print('PART 2: P600 vs N400 slope-difference analysis')
print('='*62)

# Slope-difference test: N400 slope − P600 slope over cloze rank, bootstrap CI.
# NOT a 2×3 mixed ANOVA (no component×cloze interaction term is fit). See audit A4.
df_wide = word_mean[['level','n400_mean','p600_mean']].copy()
df_wide_long = pd.melt(df_wide, id_vars=['level'],
                        value_vars=['n400_mean','p600_mean'],
                        var_name='component', value_name='amplitude')
df_wide_long['component'] = df_wide_long['component'].map({'n400_mean':'N400','p600_mean':'P600'})

# Interaction test: (N400 gradient) vs (P600 gradient)
# Use cloze as ordered: low<medium<high (0,1,2)
cloze_order = {'low':0,'medium':1,'high':2}
wm_test = word_mean[['level','n400_mean','p600_mean']].dropna().copy()
wm_test['cloze_rank'] = wm_test['level'].map(cloze_order)

r_n4_slope, _, _, _, _ = stats.linregress(wm_test['cloze_rank'], wm_test['n400_mean'])
r_p6_slope, _, _, _, _ = stats.linregress(wm_test['cloze_rank'], wm_test['p600_mean'])

# Per-group means for dissociation test
n4_means = [group_n4.loc[lv,'mean'] for lv in CLOZE_LEVELS]
p6_means = [group_p6.loc[lv,'mean'] for lv in CLOZE_LEVELS]

# Compute component × cloze interaction on per-word data
# Stack into long format for words
n4_vals = [word_mean[word_mean['level']==lv]['n400_mean'].values for lv in CLOZE_LEVELS]
p6_vals = [word_mean[word_mean['level']==lv]['p600_mean'].values for lv in CLOZE_LEVELS]

# Pearson correlation between N400 and P600 by group (dissociation probe)
for lv in CLOZE_LEVELS:
    sub = word_mean[word_mean['level']==lv][['n400_mean','p600_mean']].dropna()
    r_diss, p_diss = stats.pearsonr(sub['n400_mean'], sub['p600_mean'])
    print(f'  N400 ~ P600 correlation [{lv}]: r={r_diss:.4f}, p={p_diss:.4e}')

print(f'\n  N400 slope across cloze: {r_n4_slope:+.4f} µV/rank')
print(f'  P600 slope across cloze: {r_p6_slope:+.4f} µV/rank')
slope_diff = r_n4_slope - r_p6_slope
print(f'  Slope difference (N400−P600): {slope_diff:+.4f}')

# Bootstrap test: is slope difference significant?
boot_diffs = []
n_words_total = len(wm_test)
for _ in range(5000):
    idx = rng.integers(0, n_words_total, size=n_words_total)
    samp = wm_test.iloc[idx]
    b_n4, _, _, _, _ = stats.linregress(samp['cloze_rank'], samp['n400_mean'])
    b_p6, _, _, _, _ = stats.linregress(samp['cloze_rank'], samp['p600_mean'])
    boot_diffs.append(b_n4 - b_p6)
boot_diffs = np.array(boot_diffs)
ci_lo_diss = np.percentile(boot_diffs, 2.5)
ci_hi_diss = np.percentile(boot_diffs, 97.5)
p_diss_boot = np.mean(boot_diffs >= 0) if slope_diff < 0 else np.mean(boot_diffs <= 0)
p_diss_boot = min(p_diss_boot*2, 1.0)  # two-tailed
print(f'  Bootstrap 95% CI on slope diff: [{ci_lo_diss:.4f}, {ci_hi_diss:.4f}]')
print(f'  Bootstrap p (two-tailed): {p_diss_boot:.4f}')
dissociation_exists = ci_lo_diss * ci_hi_diss > 0  # CI doesn't cross 0
print(f'  Double dissociation: {"YES" if dissociation_exists else "NO"} (CI {"doesn\'t cross" if dissociation_exists else "crosses"} 0)')

# ══════════════════════════════════════════════
# PART 3 – Continuous Spearman
# ══════════════════════════════════════════════
print('\n' + '='*62)
print('PART 3: Continuous word-level Spearman')
print('='*62)

wm = word_mean.dropna(subset=['p_cloze','n400_mean','p600_mean'])
r_n4_cont, p_n4_cont = stats.spearmanr(wm['p_cloze'], wm['n400_mean'])
r_p6_cont, p_p6_cont = stats.spearmanr(wm['p_cloze'], wm['p600_mean'])
print(f'N400 ~ cloze (word-level): r={r_n4_cont:.4f}, p={p_n4_cont:.4e}, n={len(wm)}')
print(f'P600 ~ cloze (word-level): r={r_p6_cont:.4f}, p={p_p6_cont:.4e}, n={len(wm)}')
r_n4_freq, p_n4_freq = stats.spearmanr(wm['WordFrequency'].dropna(),
                                        wm.loc[wm['WordFrequency'].notna(),'n400_mean'])
r_n4_surp, p_n4_surp = stats.spearmanr(wm['surprisal'], wm['n400_mean'])
print(f'N400 ~ word_frequency: r={r_n4_freq:.4f}, p={p_n4_freq:.4e}')
print(f'N400 ~ surprisal:      r={r_n4_surp:.4f}, p={p_n4_surp:.4e}')

# ══════════════════════════════════════════════
# PART 4 – Load LLM activations + EEG patterns
# ══════════════════════════════════════════════
print('\n' + '='*62)
print('PART 4: Loading LLM activations + building EEG patterns')
print('='*62)

llm_acts = {}
for ai in range(5):
    p = ACT_DIR / f'article_{ai}.pkl'
    if p.exists():
        with open(p,'rb') as f: d = pickle.load(f)
        llm_acts[ai] = d['activations']
n_layers = next(iter(next(iter(llm_acts.values())).values())).shape[0]
print(f'Llama layers: {n_layers}')

eeg_subj  = {ai:{lv:{} for lv in CLOZE_LEVELS} for ai in range(5)}
eeg_mean  = {ai:{} for ai in range(5)}
word_meta = {ai:{} for ai in range(5)}

for si, subj in enumerate(list(SUBJECT_FILES.keys())):
    print(f'  EEG patterns: {subj} ({si+1}/{len(SUBJECT_FILES)})', flush=True)
    for art, _ in SUBJECT_FILES[subj].items():
        fif = EEG_DIR / subj / art / 'preprocessed_epoch.fif'
        if not fif.exists(): continue
        ai = int(art.split('_')[1])
        if ai not in llm_acts: continue
        try:
            ep = mne.read_epochs(str(fif), preload=True, verbose=False)
            ep.apply_baseline((BASELINE_TMIN, BASELINE_TMAX))
        except: continue
        roi = pick_roi(ep)
        ep2 = ep.copy().pick(roi)
        tm  = (ep.times >= N400_TMIN) & (ep.times <= N400_TMAX)
        dat = ep2.get_data()[:,:,tm]
        meta = ep.metadata
        if meta is None: continue
        for i, row in enumerate(meta.itertuples()):
            lv = getattr(row,'level', np.nan)
            pc = getattr(row,'p_cloze', np.nan)
            if not isinstance(lv,str) or lv not in CLOZE_LEVELS: continue
            pos = parse_pos(str(getattr(row,'word','')))
            if np.isnan(pos) or int(pos) not in llm_acts[ai]: continue
            pos = int(pos)
            eeg_subj[ai][lv].setdefault(pos,{})[subj] = dat[i]
            word_meta[ai].setdefault(pos,{'level':lv,'p_cloze':float(pc) if pd.notna(pc) else np.nan})

for ai in range(5):
    for lv in CLOZE_LEVELS:
        for pos, sd in eeg_subj[ai][lv].items():
            eeg_mean[ai][pos] = np.mean(list(sd.values()), axis=0)

total = sum(len(eeg_mean[ai]) for ai in range(5))
print(f'  Total unique word positions: {total}')

# ══════════════════════════════════════════════
# PART 5 – Noise ceiling
# ══════════════════════════════════════════════
print('\n' + '='*62)
print('PART 5: Noise ceiling (leave-one-out subjects)')
print('='*62)

def noise_ceiling(subj_pat):
    pos_list = sorted(subj_pat.keys())
    all_s    = sorted({s for p in pos_list for s in subj_pat[p]})
    min_s = max(3, len(all_s)//2)
    pos_list = [p for p in pos_list if len(subj_pat[p]) >= min_s]
    all_s = [s for s in all_s
             if sum(1 for p in pos_list if s in subj_pat[p]) >= 0.8*len(pos_list)]
    if len(all_s) < 3 or len(pos_list) < 5: return np.nan, np.nan
    group_mean = {p: np.mean([subj_pat[p][s] for s in all_s if s in subj_pat[p]], axis=0)
                  for p in pos_list}
    def get_vec(s):
        mat = np.array([subj_pat[p].get(s, group_mean[p]).flatten() for p in pos_list])
        return squareform(pdist(mat,'correlation'))[np.triu_indices(len(pos_list),k=1)]
    rdm_vecs = {s: get_vec(s) for s in all_s}
    ups, los = [], []
    for s in all_s:
        others = [o for o in all_s if o!=s]
        m_all  = np.mean([rdm_vecs[o] for o in all_s], axis=0)
        m_loo  = np.mean([rdm_vecs[o] for o in others], axis=0)
        ups.append(stats.spearmanr(rdm_vecs[s], m_all)[0])
        los.append(stats.spearmanr(rdm_vecs[s], m_loo)[0])
    return float(np.nanmean(los)), float(np.nanmean(ups))

nc = {}
for lv in CLOZE_LEVELS:
    lo_list, up_list = [], []
    for ai in range(5):
        lo, up = noise_ceiling(eeg_subj[ai][lv])
        if not np.isnan(lo): lo_list.append(lo); up_list.append(up)
    nc[lv] = (np.nanmean(lo_list) if lo_list else np.nan,
              np.nanmean(up_list) if up_list else np.nan)
    print(f'  {lv}: NC=[{nc[lv][0]:.4f}, {nc[lv][1]:.4f}]')

nc_lo_avg = np.nanmean([nc[lv][0] for lv in CLOZE_LEVELS])
nc_up_avg = np.nanmean([nc[lv][1] for lv in CLOZE_LEVELS])

# ══════════════════════════════════════════════
# PART 6 – RSA + 10000-perm (joblib) + bootstrap CI + FDR
# ══════════════════════════════════════════════
print('\n' + '='*62)
print(f'PART 6: RSA + {N_PERM}-perm (joblib) + {N_BOOT}-boot CI + FDR')
print('='*62)

rsa_obs_per_art  = {lv: {l:[] for l in range(n_layers)} for lv in CLOZE_LEVELS}
rsa_null_per_art = {lv: {l:[] for l in range(n_layers)} for lv in CLOZE_LEVELS}
word_rsa_scores  = []

def _one_perm(seed, llm_mats, eeg_vec, tri, n_layers):
    """Single permutation: returns array(n_layers) of null RSA r values."""
    rng_p = np.random.default_rng(seed)
    n_w   = llm_mats.shape[1]
    pm    = rng_p.permutation(n_w)
    out   = np.zeros(n_layers)
    for l in range(n_layers):
        lp = squareform(pdist(llm_mats[l][pm],'cosine'))
        r, _ = stats.spearmanr(eeg_vec, lp[tri])
        out[l] = r if not np.isnan(r) else 0.0
    return out

t0 = time.time()
for ai in range(5):
    if ai not in llm_acts: continue
    for lv in CLOZE_LEVELS:
        pos_list = sorted([p for p, m in word_meta[ai].items()
                           if m['level']==lv
                           and p in eeg_mean[ai]
                           and p in llm_acts[ai]])
        if len(pos_list) < 5:
            print(f'  article_{ai}/{lv}: {len(pos_list)} words – skip'); continue
        print(f'  article_{ai}/{lv}: {len(pos_list)} words  (perm={N_PERM})', flush=True)

        eeg_mat  = np.array([eeg_mean[ai][p].flatten() for p in pos_list])
        eeg_rdm  = squareform(pdist(eeg_mat,'correlation'))
        tri      = np.triu_indices(len(pos_list), k=1)
        eeg_vec  = eeg_rdm[tri]
        llm_mats = np.array([[llm_acts[ai][p][l] for p in pos_list]
                              for l in range(n_layers)])

        for l in range(n_layers):
            llm_rdm = squareform(pdist(llm_mats[l],'cosine'))
            r, _    = stats.spearmanr(eeg_vec, llm_rdm[tri])
            rsa_obs_per_art[lv][l].append(r if not np.isnan(r) else 0.0)

        for l in [12, 15]:
            llm_rdm = squareform(pdist(llm_mats[l],'cosine'))
            for wi, p in enumerate(pos_list):
                row_r, _ = stats.spearmanr(eeg_rdm[wi], llm_rdm[wi])
                word_rsa_scores.append({'article_idx':ai,'layer':l,'word_pos':p,
                                        'p_cloze': word_meta[ai][p]['p_cloze'],
                                        'level': lv, 'rsa_row':row_r})

        # Parallel permutation test using joblib
        seeds = rng.integers(0, 2**31, size=N_PERM)
        null_results = Parallel(n_jobs=4, backend='loky', timeout=300)(
            delayed(_one_perm)(int(s), llm_mats, eeg_vec, tri, n_layers)
            for s in seeds
        )
        null_arr = np.array(null_results).T  # (n_layers, N_PERM)
        for l in range(n_layers):
            rsa_null_per_art[lv][l].append(null_arr[l])

print(f'  RSA+perm done in {(time.time()-t0)/60:.1f} min')

# Save RSA checkpoint immediately so results aren't lost on crash
rsa_ckpt = OUT_DIR / 'rsa_checkpoint.pkl'
with open(rsa_ckpt, 'wb') as f:
    pickle.dump({'rsa_obs_per_art': rsa_obs_per_art,
                 'rsa_null_per_art': rsa_null_per_art,
                 'word_rsa_scores': word_rsa_scores,
                 'n_layers': n_layers}, f)
print(f'  RSA checkpoint saved: {rsa_ckpt}')

# Aggregate
rsa_mean_val = {}; rsa_ci_lo = {}; rsa_ci_hi = {}; rsa_pval_raw = {}
for lv in CLOZE_LEVELS:
    rsa_mean_val[lv]=[]; rsa_ci_lo[lv]=[]; rsa_ci_hi[lv]=[]; rsa_pval_raw[lv]=[]
    for l in range(n_layers):
        obs = np.array(rsa_obs_per_art[lv][l])
        if len(obs)==0:
            for d in [rsa_mean_val,rsa_ci_lo,rsa_ci_hi,rsa_pval_raw]: d[lv].append(np.nan)
            continue
        obs_mean = obs.mean()
        boot = np.array([rng.choice(obs,size=len(obs),replace=True).mean() for _ in range(N_BOOT)])
        ci_lo = np.percentile(boot, 2.5); ci_hi = np.percentile(boot, 97.5)
        null_pool = np.concatenate(rsa_null_per_art[lv][l]) if rsa_null_per_art[lv][l] else np.array([0.])
        pv = np.mean(null_pool >= obs_mean)
        rsa_mean_val[lv].append(obs_mean); rsa_ci_lo[lv].append(ci_lo)
        rsa_ci_hi[lv].append(ci_hi); rsa_pval_raw[lv].append(pv)

rsa_sig = {}; rsa_pfdr = {}
for lv in CLOZE_LEVELS:
    raw = np.array(rsa_pval_raw[lv]); ok = ~np.isnan(raw)
    sigs = np.zeros(n_layers, bool); pfdr = np.full(n_layers, np.nan)
    if ok.sum() > 0:
        rej, pf = fdrcorrection(raw[ok], alpha=0.05); sigs[ok]=rej; pfdr[ok]=pf
    rsa_sig[lv]=sigs; rsa_pfdr[lv]=pfdr

layers  = np.arange(n_layers)
rsa_arr = np.array([[rsa_mean_val[lv][l] for l in range(n_layers)] for lv in CLOZE_LEVELS])
best_lay= int(np.nanargmax(np.nanmean(rsa_arr, axis=0)))
print(f'Best layer: {best_lay}')
for lv in CLOZE_LEVELS:
    v  = np.array(rsa_mean_val[lv])
    pl = int(np.nanargmax(v))
    print(f'  {lv}: peak L{pl} r={np.nanmax(v):.4f}, FDR-sig={rsa_sig[lv][pl]}, '
          f'NC=[{nc[lv][0]:.4f},{nc[lv][1]:.4f}]')

# Layer-15 medium anomaly
print('\n[PART 6b] Layer-15 medium anomaly check')
med15 = np.array(rsa_obs_per_art['medium'][15])
for ai, r in enumerate(med15):
    print(f'  article_{ai}: r={r:.5f}')
if len(med15) > 0:
    z = (med15 - med15.mean()) / (med15.std()+1e-9)
    outlier = np.where(np.abs(z) > 2.5)[0]
    print(f'  Mean={med15.mean():.5f}, std={med15.std():.5f}')
    print(f'  Outlier articles: {list(outlier)} -> {"OUTLIER FOUND" if len(outlier) else "none"}')

df_wrs = pd.DataFrame(word_rsa_scores).dropna(subset=['p_cloze','rsa_row'])
for l in [12, 15]:
    sub = df_wrs[df_wrs['layer']==l]
    if len(sub) < 5: continue
    r_rc, p_rc = stats.spearmanr(sub['p_cloze'], sub['rsa_row'])
    print(f'  RSA_row ~ p_cloze at L{l}: r={r_rc:.4f}, p={p_rc:.4e}, n={len(sub)}')

# ══════════════════════════════════════════════
# PART 7 – LMM
# ══════════════════════════════════════════════
print('\n' + '='*62)
print('PART 7: Linear Mixed-Effects Models')
print('='*62)

df_lmm = df_n400[df_n400['level'].isin(CLOZE_LEVELS)
                  & df_n400['word_pos'].notna()
                  & df_n400['p_cloze'].notna()
                  & df_n400['WordFrequency'].notna()
                  & df_n400['NumberOfLetters'].notna()].copy()
df_lmm['surprisal'] = -np.log2(df_lmm['p_cloze'].clip(lower=1e-4))
for col in ['p_cloze','WordFrequency','NumberOfLetters','surprisal']:
    mu = df_lmm[col].mean(); sd = df_lmm[col].std()
    df_lmm[f'{col}_z'] = (df_lmm[col]-mu)/(sd+1e-9)

# [FIX 2026-09-16] LMM 拆成"主模型 + 稳健模型"两个公式：原先把 p_cloze_z 与 surprisal_z

# 放进同一个模型，二者互为单调变换、高度共线，单独系数不可解释。res_n4 / res_p6 保留为主模型结果（供图 J/L 使用）。

print('\n--- N400 LMM (main: p_cloze) ---')

try:

    md_n4 = smf.mixedlm('n400 ~ p_cloze_z + WordFrequency_z + NumberOfLetters_z',

                          df_lmm, groups=df_lmm['subject'])

    res_n4 = md_n4.fit(reml=True)

    fe = res_n4.fe_params; se = res_n4.bse_fe

    tv = fe/se; pv = 2*(1-stats.t.cdf(np.abs(tv), df=res_n4.df_resid))

    for name in fe.index:

        print(f'  {name:<30} β={fe[name]:+.4f}  SE={se[name]:.4f}  t={tv[name]:+.3f}  p={pv[name]:.4f}')

    lmm_ok = True

except Exception as e:

    print(f'  N400 LMM error: {e}'); lmm_ok = False



print('\n--- N400 LMM (robustness: surprisal) ---')

try:

    md_n4s = smf.mixedlm('n400 ~ surprisal_z + WordFrequency_z + NumberOfLetters_z',

                           df_lmm, groups=df_lmm['subject'])

    res_n4s = md_n4s.fit(reml=True)

    fe_s = res_n4s.fe_params; se_s = res_n4s.bse_fe

    tv_s = fe_s/se_s; pv_s = 2*(1-stats.t.cdf(np.abs(tv_s), df=res_n4s.df_resid))

    for name in fe_s.index:

        print(f'  {name:<30} β={fe_s[name]:+.4f}  SE={se_s[name]:.4f}  t={tv_s[name]:+.3f}  p={pv_s[name]:.4f}')

except Exception as e:

    print(f'  N400 LMM (surprisal) error: {e}')



print('\n--- P600 LMM (main: p_cloze) ---')

df_lmm_p6 = df_lmm.copy()

try:

    md_p6 = smf.mixedlm('p600 ~ p_cloze_z + WordFrequency_z + NumberOfLetters_z',

                          df_lmm_p6, groups=df_lmm_p6['subject'])

    res_p6 = md_p6.fit(reml=True)

    fe_p6 = res_p6.fe_params; se_p6 = res_p6.bse_fe

    tv_p6 = fe_p6/se_p6; pv_p6 = 2*(1-stats.t.cdf(np.abs(tv_p6), df=res_p6.df_resid))

    for name in fe_p6.index:

        print(f'  {name:<30} β={fe_p6[name]:+.4f}  SE={se_p6[name]:.4f}  t={tv_p6[name]:+.3f}  p={pv_p6[name]:.4f}')

    lmm_p6_ok = True

except Exception as e:

    print(f'  P600 LMM error: {e}'); lmm_p6_ok = False



print('\n--- P600 LMM (robustness: surprisal) ---')

try:

    md_p6s = smf.mixedlm('p600 ~ surprisal_z + WordFrequency_z + NumberOfLetters_z',

                           df_lmm_p6, groups=df_lmm_p6['subject'])

    res_p6s = md_p6s.fit(reml=True)

    fe_p6s = res_p6s.fe_params; se_p6s = res_p6s.bse_fe

    tv_p6s = fe_p6s/se_p6s; pv_p6s = 2*(1-stats.t.cdf(np.abs(tv_p6s), df=res_p6s.df_resid))

    for name in fe_p6s.index:

        print(f'  {name:<30} β={fe_p6s[name]:+.4f}  SE={se_p6s[name]:.4f}  t={tv_p6s[name]:+.3f}  p={pv_p6s[name]:.4f}')

except Exception as e:

    print(f'  P600 LMM (surprisal) error: {e}')


# RSA LMM
rsa_long_rows = []
for lv_i, lv in enumerate(CLOZE_LEVELS):
    for ai in range(5):
        for l in range(n_layers):
            obs = rsa_obs_per_art[lv][l]
            if ai < len(obs):
                rsa_long_rows.append({'article': ai, 'level': lv, 'level_num': lv_i,
                                       'layer': l, 'rsa': obs[ai]})
df_rsa_long = pd.DataFrame(rsa_long_rows).dropna(subset=['rsa'])
df_rsa_long['layer_z'] = (df_rsa_long['layer']-df_rsa_long['layer'].mean())/df_rsa_long['layer'].std()
df_rsa_long['article_str'] = df_rsa_long['article'].astype(str)

print('\n--- RSA LMM: rsa ~ C(level) * layer_z + (1|article) ---')
try:
    md_rsa = smf.mixedlm('rsa ~ C(level, Treatment("low")) * layer_z',
                           df_rsa_long, groups=df_rsa_long['article_str'])
    res_rsa = md_rsa.fit(reml=True)
    fe_r = res_rsa.fe_params; se_r = res_rsa.bse_fe
    tv_r = fe_r/se_r; pv_r = 2*(1-stats.t.cdf(np.abs(tv_r), df=res_rsa.df_resid))
    for name in fe_r.index:
        print(f'  {name:<50} β={fe_r[name]:+.5f}  SE={se_r[name]:.5f}  t={tv_r[name]:+.3f}  p={pv_r[name]:.4f}')
except Exception as e:
    print(f'  RSA LMM error: {e}')

# ══════════════════════════════════════════════
# PART 8 – Topomaps
# ══════════════════════════════════════════════
print('\n' + '='*62)
print('PART 8: Generating topomaps')
print('='*62)

def make_topomap_data(topo_list, tmin, tmax):
    """Average across all stored evoked objects within time window."""
    all_data = []
    ref_info = None
    for item in topo_list:
        t_mask = (item['times'] >= tmin) & (item['times'] <= tmax)
        if t_mask.sum() == 0: continue
        avg = item['data'][:, t_mask].mean(axis=1)  # (n_ch,)
        all_data.append(avg)
        if ref_info is None: ref_info = item['info']
    if not all_data or ref_info is None: return None, None, None
    return np.mean(all_data, axis=0), ref_info, len(all_data)

# Generate topo figure: 2 components × 3 cloze groups = 6 panels
fig_topo, axes_topo = plt.subplots(2, 3, figsize=(15, 9))
comp_names = ['N400 (300–500ms)', 'P600 (600–1000ms)']
comp_keys  = ['n400', 'p600']
comp_ranges= [(N400_TMIN, N400_TMAX), (P600_TMIN, P600_TMAX)]
PAL = {'low':'#e74c3c', 'medium':'#f39c12', 'high':'#2ecc71'}

# Compute vmin/vmax across all panels for common colorscale
all_topos = []
topo_results = {}
for ci, (ckey, (tm0, tm1)) in enumerate(zip(comp_keys, comp_ranges)):
    topo_results[ckey] = {}
    for lv in CLOZE_LEVELS:
        data, info, n = make_topomap_data(topo_data[ckey][lv], tm0, tm1)
        topo_results[ckey][lv] = (data, info, n)
        if data is not None: all_topos.append(data * 1e6)
if all_topos:
    vabs = np.percentile(np.abs(np.concatenate(all_topos)), 95)
    vmin, vmax_t = -vabs, vabs
else:
    vmin, vmax_t = -2, 2

for ci, (ckey, (tm0, tm1)) in enumerate(zip(comp_keys, comp_ranges)):
    for li, lv in enumerate(CLOZE_LEVELS):
        ax = axes_topo[ci, li]
        data, info, n = topo_results[ckey][lv]
        if data is None:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes)
            ax.set_title(f'{comp_names[ci]}\n{lv} (n=0)', fontsize=9)
            continue
        data_uv = data * 1e6
        try:
            im, _ = mne.viz.plot_topomap(data_uv, info, axes=ax, show=False,
                                          vmin=vmin, vmax=vmax_t, cmap='RdBu_r',
                                          contours=6, sensors=True)
        except Exception as e:
            ax.text(0.5, 0.5, f'Topo error:\n{str(e)[:40]}', ha='center', va='center',
                    fontsize=7, transform=ax.transAxes)
        ax.set_title(f'{comp_names[ci]}\n{lv.capitalize()} cloze (n={n})', fontsize=9)

# Shared colorbar
fig_topo.subplots_adjust(right=0.88, hspace=0.4, wspace=0.3)
cbar_ax = fig_topo.add_axes([0.91, 0.15, 0.02, 0.7])
sm = plt.cm.ScalarMappable(cmap='RdBu_r', norm=plt.Normalize(vmin=vmin, vmax=vmax_t))
sm.set_array([])
fig_topo.colorbar(sm, cax=cbar_ax, label='µV')
fig_topo.suptitle('Topomaps: N400 (300–500ms) and P600 (600–1000ms) per Cloze Group\n'
                  '(Grand average across all subjects and articles; baseline −200–0ms)',
                  fontsize=12, fontweight='bold')
topo_path = OUT_DIR / 'topomaps_n400_p600.png'
plt.savefig(topo_path, dpi=150, bbox_inches='tight')
print(f'Saved: {topo_path}')
plt.close()

# ══════════════════════════════════════════════
# PART 9 – Comprehensive figure (14 panels)
# ══════════════════════════════════════════════
print('\n' + '='*62)
print('PART 9: Generating comprehensive 14-panel figure')
print('='*62)

fig = plt.figure(figsize=(28, 22))
gs  = gridspec.GridSpec(4, 4, figure=fig, hspace=0.55, wspace=0.42)

# Row 0: N400 & P600 group bars + slope difference
ax = fig.add_subplot(gs[0, 0])
x  = np.arange(3); w = 0.35
mn4 = [group_n4.loc[lv,'mean'] for lv in CLOZE_LEVELS]
sn4 = [group_n4.loc[lv,'sem']  for lv in CLOZE_LEVELS]
mp6 = [group_p6.loc[lv,'mean'] for lv in CLOZE_LEVELS]
sp6 = [group_p6.loc[lv,'sem']  for lv in CLOZE_LEVELS]
ax.bar(x-w/2, mn4, w, yerr=sn4, capsize=5, color=[PAL[lv] for lv in CLOZE_LEVELS],
       alpha=0.85, edgecolor='black', label='N400')
ax.bar(x+w/2, mp6, w, yerr=sp6, capsize=5, color=[PAL[lv] for lv in CLOZE_LEVELS],
       alpha=0.45, edgecolor='black', hatch='//', label='P600')
ax.axhline(0, color='gray', lw=0.8, ls='--')
ax.set_xticks(x); ax.set_xticklabels(CLOZE_LEVELS, fontsize=9)
ax.set_ylabel('Amplitude (µV)')
ax.set_title(f'A. N400 & P600 × Cloze\n[N400:F={F_n4:.2f},p={p_n4:.3f} | P600:F={F_p6:.2f},p={p_p6:.3f}]', fontsize=9)
ax.legend(fontsize=8)

# B: Double dissociation bar
ax = fig.add_subplot(gs[0, 1])
x2 = np.arange(3)
ax.plot(x2, mn4, 'o-', color='#2980b9', lw=2, ms=7, label='N400')
ax.plot(x2, mp6, 's--', color='#e74c3c', lw=2, ms=7, label='P600')
ax.fill_between(x2, [mn4[i]-sn4[i] for i in range(3)],
                    [mn4[i]+sn4[i] for i in range(3)], alpha=0.2, color='#2980b9')
ax.fill_between(x2, [mp6[i]-sp6[i] for i in range(3)],
                    [mp6[i]+sp6[i] for i in range(3)], alpha=0.2, color='#e74c3c')
ax.set_xticks(x2); ax.set_xticklabels(CLOZE_LEVELS, fontsize=9)
ax.axhline(0, color='gray', lw=0.5, ls=':')
diss_label = f'Slope difference: {"YES" if dissociation_exists else "NO"}\n(Δslope={slope_diff:+.3f}, p={p_diss_boot:.3f})'
ax.set_title(f'B. N400 vs P600 Slope Difference\n{diss_label}', fontsize=9)
ax.set_ylabel('Amplitude (µV)'); ax.legend(fontsize=8)

# C: Word-level scatter N400 ~ p_cloze
ax = fig.add_subplot(gs[0, 2])
for lv in CLOZE_LEVELS:
    sub = wm[wm['level']==lv]
    ax.scatter(sub['p_cloze'], sub['n400_mean'], color=PAL[lv], alpha=0.35, s=8, label=lv)
m, b = np.polyfit(wm['p_cloze'], wm['n400_mean'], 1)
xl = np.linspace(0,1,100)
ax.plot(xl, m*xl+b, 'k--', lw=1.5)
ax.set_xlabel('Cloze probability'); ax.set_ylabel('N400 (µV)')
ax.set_title(f'C. N400 ~ Cloze (word-level)\nr={r_n4_cont:.3f}, p={p_n4_cont:.2e}', fontsize=9)
ax.legend(fontsize=7, markerscale=2)

# D: Word-level scatter P600 ~ p_cloze
ax = fig.add_subplot(gs[0, 3])
for lv in CLOZE_LEVELS:
    sub = wm[wm['level']==lv]
    ax.scatter(sub['p_cloze'], sub['p600_mean'], color=PAL[lv], alpha=0.35, s=8, label=lv)
m6, b6 = np.polyfit(wm['p_cloze'], wm['p600_mean'], 1)
ax.plot(xl, m6*xl+b6, 'k--', lw=1.5)
ax.set_xlabel('Cloze probability'); ax.set_ylabel('P600 (µV)')
ax.set_title(f'D. P600 ~ Cloze (word-level)\nr={r_p6_cont:.3f}, p={p_p6_cont:.2e}', fontsize=9)
ax.legend(fontsize=7, markerscale=2)

# Row 1: RSA layer profile + CI + noise ceiling
ax = fig.add_subplot(gs[1, :3])
ax.axhspan(nc_lo_avg, nc_up_avg, alpha=0.12, color='gray',
           label=f'Noise ceiling [{nc_lo_avg:.3f},{nc_up_avg:.3f}]')
for lv in CLOZE_LEVELS:
    v  = np.array(rsa_mean_val[lv])
    lo = np.array(rsa_ci_lo[lv])
    hi = np.array(rsa_ci_hi[lv])
    sg = rsa_sig[lv]
    ax.plot(layers, v, color=PAL[lv], lw=2, marker='o', ms=3, label=lv)
    ax.fill_between(layers, lo, hi, color=PAL[lv], alpha=0.2)
    sig_idx = np.where(sg)[0]
    if len(sig_idx):
        ax.scatter(sig_idx, v[sig_idx], color=PAL[lv], marker='*', s=100, zorder=6)
ax.axvline(best_lay, color='black', ls='--', lw=1.2, label=f'Peak L{best_lay}')
ax.axhline(0, color='gray', lw=0.5, ls=':')
ax.set_xlabel('Llama 3.1 8B Layer'); ax.set_ylabel('Spearman r')
ax.set_title(f'E. RSA × Layer × Cloze  [{N_PERM}-perm | 95% CI | ★=FDR-sig | noise ceiling]', fontsize=10)
ax.legend(fontsize=9, loc='upper right')

# F: RSA heatmap
ax = fig.add_subplot(gs[1, 3])
vmax = np.nanmax(np.abs(rsa_arr))
im   = ax.imshow(rsa_arr, aspect='auto', cmap='RdBu_r', origin='lower', vmin=-vmax, vmax=vmax,
                 extent=[-0.5, n_layers-0.5, -0.5, 2.5])
ax.set_yticks([0,1,2]); ax.set_yticklabels(CLOZE_LEVELS, fontsize=9)
ax.set_xlabel('Layer'); ax.set_title('F. RSA Heatmap (★=FDR-sig)', fontsize=10)
plt.colorbar(im, ax=ax, label='r', shrink=0.9)
ax.axvline(best_lay, color='white', ls='--', lw=1.5)
ax.axvline(15, color='yellow', ls=':', lw=1.5, alpha=0.7)
for li, lv in enumerate(CLOZE_LEVELS):
    for l in range(n_layers):
        if rsa_sig[lv][l]:
            ax.text(l, li, '★', ha='center', va='center', fontsize=6, color='white')

# Row 2: synchrony scatter + L15 anomaly + permutation null + LMM
ax = fig.add_subplot(gs[2, 0])
sub_wrs = df_wrs[df_wrs['layer']==best_lay]
for lv in CLOZE_LEVELS:
    s = sub_wrs[sub_wrs['level']==lv]
    ax.scatter(s['p_cloze'], s['rsa_row'], color=PAL[lv], alpha=0.35, s=10, label=lv)
r_wrs, p_wrs = stats.spearmanr(sub_wrs['p_cloze'], sub_wrs['rsa_row'])
mm, bb = np.polyfit(sub_wrs['p_cloze'], sub_wrs['rsa_row'], 1)
xl2 = np.linspace(0,1,100)
ax.plot(xl2, mm*xl2+bb, 'k--', lw=1.5)
ax.set_xlabel('Cloze probability'); ax.set_ylabel(f'RSA row-score L{best_lay}')
ax.set_title(f'G. RSA ~ Cloze (word-level)\nr={r_wrs:.3f}, p={p_wrs:.3e}', fontsize=9)
ax.legend(fontsize=7, markerscale=2)

ax = fig.add_subplot(gs[2, 1])
colors_art = plt.cm.Set2(np.linspace(0,1,5))
for lv in CLOZE_LEVELS:
    vals_15 = rsa_obs_per_art[lv][15]
    for ai_i, v in enumerate(vals_15):
        ax.scatter(CLOZE_LEVELS.index(lv), v, color=colors_art[ai_i], s=70, zorder=5,
                   label=f'art_{ai_i}' if lv=='low' else '')
ax.set_xticks([0,1,2]); ax.set_xticklabels(CLOZE_LEVELS)
ax.set_ylabel('RSA r at Layer 15'); ax.set_title('H. L15 anomaly: per-article RSA', fontsize=9)
ax.legend(fontsize=7, loc='upper right')

ax = fig.add_subplot(gs[2, 2])
for lv in CLOZE_LEVELS:
    null_pool = np.concatenate(rsa_null_per_art[lv][best_lay]) if rsa_null_per_art[lv][best_lay] else np.array([0.])
    obs_mean  = rsa_mean_val[lv][best_lay]
    ax.hist(null_pool, bins=80, alpha=0.4, color=PAL[lv], density=True, label=f'{lv}')
    ax.axvline(obs_mean, color=PAL[lv], lw=2, ls='-')
ax.set_xlabel('Null RSA r'); ax.set_ylabel('Density')
ax.set_title(f'I. Permutation null ({N_PERM} perms)\n@ Peak Layer {best_lay}', fontsize=9)
ax.legend(fontsize=8)

ax = fig.add_subplot(gs[2, 3])
try:
    predictors = ['p_cloze_z','WordFrequency_z','NumberOfLetters_z']
    betas = [res_n4.fe_params[p] for p in predictors]
    ses   = [res_n4.bse_fe[p] for p in predictors]
    labels_lmm = ['p_cloze','Word\nfreq','Word\nlen']
    colors_lmm = ['#3498db','#9b59b6','#e67e22']
    ax.barh(labels_lmm, betas, xerr=[1.96*s for s in ses], color=colors_lmm,
            alpha=0.8, edgecolor='black', capsize=4)
    ax.axvline(0, color='black', lw=0.8, ls='--')
    ax.set_xlabel('Standardised β'); ax.set_title('J. LMM: N400 fixed effects\n(±1.96 SE)', fontsize=9)
except:
    ax.text(0.5,0.5,'LMM not available',ha='center',va='center',transform=ax.transAxes)
    ax.set_title('J. LMM fixed effects', fontsize=9)

# Row 3: N400 surprisal scatter + P600 LMM + per-cloze RSA detail (medium)
ax = fig.add_subplot(gs[3, 0])
for lv in CLOZE_LEVELS:
    sub = wm[wm['level']==lv]
    ax.scatter(sub['surprisal'], sub['n400_mean'], color=PAL[lv], alpha=0.35, s=8, label=lv)
ms, bs = np.polyfit(wm['surprisal'], wm['n400_mean'], 1)
xs = np.linspace(wm['surprisal'].min(), wm['surprisal'].max(), 100)
ax.plot(xs, ms*xs+bs, 'k--', lw=1.5)
ax.set_xlabel('Surprisal (−log₂ p)'); ax.set_ylabel('N400 (µV)')
ax.set_title(f'K. N400 ~ Surprisal\nr={r_n4_surp:.3f}, p={p_n4_surp:.2e}', fontsize=9)
ax.legend(fontsize=7, markerscale=2)

ax = fig.add_subplot(gs[3, 1])
try:
    predictors_p6 = ['p_cloze_z','WordFrequency_z','NumberOfLetters_z']
    betas_p6 = [res_p6.fe_params[p] for p in predictors_p6]
    ses_p6   = [res_p6.bse_fe[p] for p in predictors_p6]
    ax.barh(labels_lmm, betas_p6, xerr=[1.96*s for s in ses_p6],
            color=colors_lmm, alpha=0.8, edgecolor='black', capsize=4)
    ax.axvline(0, color='black', lw=0.8, ls='--')
    ax.set_xlabel('Standardised β'); ax.set_title('L. LMM: P600 fixed effects\n(±1.96 SE)', fontsize=9)
except:
    ax.text(0.5,0.5,'P600 LMM not available',ha='center',va='center',transform=ax.transAxes)
    ax.set_title('L. LMM P600 fixed effects', fontsize=9)

# M: RSA per-cloze detail at best layer
ax = fig.add_subplot(gs[3, 2])
for lv in CLOZE_LEVELS:
    obs_arr = np.array(rsa_obs_per_art[lv][best_lay])
    if len(obs_arr)==0: continue
    null_pool = np.concatenate(rsa_null_per_art[lv][best_lay])
    pv = np.mean(null_pool >= obs_arr.mean())
    ax.bar(CLOZE_LEVELS.index(lv), obs_arr.mean(), yerr=obs_arr.std()/np.sqrt(len(obs_arr)),
           color=PAL[lv], edgecolor='black', capsize=5,
           label=f'{lv} (p_perm={pv:.3f})')
ax.axhline(0, color='gray', lw=0.5, ls=':')
ax.set_xticks([0,1,2]); ax.set_xticklabels(CLOZE_LEVELS, fontsize=9)
ax.set_ylabel('RSA r'); ax.set_title(f'M. RSA at Peak L{best_lay} × Cloze', fontsize=9)
ax.legend(fontsize=7)

# N: Noise ceiling per group
ax = fig.add_subplot(gs[3, 3])
x_nc = np.arange(3)
nc_lo_vals = [nc[lv][0] for lv in CLOZE_LEVELS]
nc_up_vals = [nc[lv][1] for lv in CLOZE_LEVELS]
rsa_peak_by_lv = [rsa_mean_val[lv][best_lay] for lv in CLOZE_LEVELS]
for i, lv in enumerate(CLOZE_LEVELS):
    ax.bar(i, nc_up_vals[i], color=PAL[lv], alpha=0.3, edgecolor='none')
    ax.bar(i, nc_lo_vals[i], color=PAL[lv], alpha=0.6, edgecolor='black', label=lv)
    ax.scatter(i, rsa_peak_by_lv[i], color='black', s=80, zorder=5, marker='D')
ax.set_xticks(x_nc); ax.set_xticklabels(CLOZE_LEVELS, fontsize=9)
ax.set_ylabel('Spearman r')
ax.set_title('N. Noise Ceiling × Cloze\n(◆=observed RSA peak)', fontsize=9)
ax.legend(fontsize=7)

fig.suptitle('DERCo Full Analysis v3  |  ROI: Cz/CPz/Pz/CP1/CP2  |  '
             f'Baseline-corrected N400 & P600 × Llama 3.1 8B\n'
             f'[FDR-BH | {N_PERM}-perm (joblib) | Noise ceiling | LMM | Double dissociation]',
             fontsize=12, fontweight='bold')

out_main = OUT_DIR / 'derco_full_v3.png'
plt.savefig(out_main, dpi=150, bbox_inches='tight')
print(f'Saved: {out_main}')
plt.close()

# Per-cloze RSA detail
fig2, axs = plt.subplots(1, 3, figsize=(21, 5), sharey=True)
fig2.suptitle(f'RSA per Cloze Group: Layer Profile + 95% CI + Noise Ceiling + FDR ({N_PERM} perms)', fontsize=12)
for li, lv in enumerate(CLOZE_LEVELS):
    ax = axs[li]
    v  = np.array(rsa_mean_val[lv]); lo = np.array(rsa_ci_lo[lv]); hi = np.array(rsa_ci_hi[lv])
    sg = rsa_sig[lv]; nc_lo_v, nc_up_v = nc[lv]
    ax.fill_between(layers, nc_lo_v, nc_up_v, alpha=0.15, color='gray',
                    label=f'Noise ceiling\n[{nc_lo_v:.3f},{nc_up_v:.3f}]')
    ax.fill_between(layers, lo, hi, color=PAL[lv], alpha=0.25, label='95% CI')
    ax.plot(layers, v, color=PAL[lv], lw=2, marker='o', ms=3.5, label='RSA r')
    if sg.any(): ax.scatter(layers[sg], v[sg], color=PAL[lv], marker='*', s=100, zorder=6, label='FDR p<0.05')
    ax.axhline(0, color='gray', lw=0.5, ls=':')
    ax.axvline(best_lay, color='black', ls='--', lw=1, alpha=0.6)
    ax.set_xlabel('Llama 3.1 8B Layer')
    if li==0: ax.set_ylabel('Spearman r')
    ax.set_title(f'{lv.capitalize()} cloze', fontsize=11)
    ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(OUT_DIR / 'rsa_per_cloze_v3.png', dpi=150, bbox_inches='tight')
print(f'Saved: {OUT_DIR}/rsa_per_cloze_v3.png')
plt.close()

print('\n' + '='*62)
print('ALL DONE  –  results in:', OUT_DIR)
print('='*62)
