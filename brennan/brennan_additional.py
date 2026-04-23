#!/usr/bin/env python3
"""
brennan_additional_analyses.py
ANOVA + LMM + split-half reliability for Brennan dataset.
Works without datasets.mat/proc.zip — uses brennan_erp_grand.csv for ANOVA/LMM
and re-epochs raw mats for split-half.
"""
import numpy as np, pandas as pd, scipy.io, scipy.stats, pickle
import scipy.signal
from pathlib import Path
from scipy.stats import pearsonr

BASE = Path('/root/autodl-tmp/brennan_pipeline')
DATA = BASE / 'data'
OUT  = BASE / 'additional_results'
OUT.mkdir(exist_ok=True)

STIM = DATA / 'AliceChapterOne-EEG.csv'
df_stim = pd.read_csv(STIM)
df_stim['word_idx'] = df_stim['Order'].astype(int)

# Load grand average
df = pd.read_csv(DATA / 'brennan_erp_grand.csv')
df = df.merge(df_stim[['word_idx','RNN']], on='word_idx', how='inner')
df = df.dropna(subset=['n400','p600','RNN'])
print(f'Grand avg: {len(df)} words with N400+P600+RNN')

# ── 1. ANOVA: RNN tertile groups ─────────────────────────────────────
print('\n=== 1. One-way ANOVA (RNN surprisal tertiles) on grand avg ===')
df_ga = df.copy()
df_ga['rnn_group'] = pd.qcut(df_ga['RNN'], 3, labels=['low','medium','high'])
for comp in ['n400','p600']:
    groups = [grp[comp].dropna().values
              for _, grp in df_ga.groupby('rnn_group', observed=True)]
    F, p = scipy.stats.f_oneway(*groups)
    means = df_ga.groupby('rnn_group', observed=True)[comp].mean()
    print(f'{comp.upper()}: F={F:.3f}  p={p:.4f}')
    print(f'  means: {dict(means.round(4))}')

# ── 2. LMM using grand avg (word-level, no random subject effect) ────
print('\n=== 2. Linear Regression (word-level grand avg) ===')
try:
    import statsmodels.formula.api as smf
    import warnings

    df_lmm = df.copy()
    df_lmm['rnn_z'] = scipy.stats.zscore(df_lmm['RNN'].astype(float))

    for comp in ['n400','p600']:
        print(f'\n{comp.upper()} ~ rnn_z (OLS, word-level):')
        formula = f'{comp} ~ rnn_z'
        try:
            model  = smf.ols(formula, df_lmm)
            fitted = model.fit()
            res    = fitted.summary().tables[1]
            print(str(res))
            with open(OUT / f'brennan_{comp}_ols_summary.txt', 'w') as f:
                f.write(str(fitted.summary()))
        except Exception as e:
            print(f'  OLS failed: {e}')

except ImportError:
    print('statsmodels not available')

# ── 3. Per-subject re-epoch for split-half ───────────────────────────
print('\n=== 3. Split-half reliability (1000 iterations) ===')

FS = 500
b_hp, a_hp = scipy.signal.butter(2, 0.1/(FS/2), btype='high')
AUDIO_START_S = 15.0
EPOCH_PRE = 0.2; EPOCH_POST = 1.2
pre_samp  = int(EPOCH_PRE * FS); post_samp = int(EPOCH_POST * FS)
epoch_len = pre_samp + post_samp
t_axis = np.linspace(-EPOCH_PRE, EPOCH_POST, epoch_len, endpoint=False)
t_n400 = (t_axis >= 0.300) & (t_axis <= 0.500)
t_p600 = (t_axis >= 0.500) & (t_axis <= 0.900)

# Build abs_onset
seg_dur    = df_stim.groupby('Segment')['offset'].max()
seg_starts = {1: 0.0}
for seg in range(2, 13):
    seg_starts[seg] = seg_starts[seg-1] + seg_dur.get(seg-1, 0)
df_stim['abs_onset'] = df_stim.apply(
    lambda r: AUDIO_START_S + seg_starts[int(r['Segment'])] + r['onset'], axis=1)

# Get subject mat files
mat_files = sorted(DATA.glob('S*.mat'))
print(f'Found {len(mat_files)} subject mat files')

subj_grand = {}  # sid -> DataFrame(word_idx, n400, p600)
for mat_path in mat_files:
    sid = mat_path.stem
    try:
        mat    = scipy.io.loadmat(str(mat_path), squeeze_me=True, struct_as_record=False)
        raw    = mat['raw']
        eeg    = raw.trial.astype(np.float64)
        labels = list(raw.label.astype(str) if hasattr(raw.label, 'astype') else raw.label)
        n_samp = eeg.shape[1]

        eeg_idx = [i for i,l in enumerate(labels) if l not in ('VEOG','Aux5')]
        eeg_ref = eeg[eeg_idx].copy()
        for i in range(eeg_ref.shape[0]):
            eeg_ref[i] = scipy.signal.filtfilt(b_hp, a_hp, eeg_ref[i])

        ch_stds    = eeg_ref.std(axis=1)
        good_ch    = ch_stds <= 3*np.median(ch_stds)
        eeg_good   = eeg_ref[good_ch]
        art_thresh = 9 * np.median(eeg_good.std(axis=1))

        rows = []
        for _, row in df_stim.iterrows():
            onset = int(round(row['abs_onset'] * FS))
            s, e  = onset - pre_samp, onset + post_samp
            if s < 0 or e > n_samp: continue
            epoch = eeg_good[:, s:e]
            if np.any(np.abs(epoch) > art_thresh): continue
            bl  = epoch[:, :pre_samp].mean(axis=1, keepdims=True)
            avg = (epoch - bl).mean(axis=0)
            rows.append({'word_idx': int(row['word_idx']),
                         'n400': float(avg[t_n400].mean()),
                         'p600': float(avg[t_p600].mean())})
        if len(rows) >= 100:
            subj_grand[sid] = pd.DataFrame(rows)
            print(f'  {sid}: {len(rows)} epochs', flush=True)
    except Exception as e:
        print(f'  {sid} error: {e}', flush=True)

subjects = list(subj_grand.keys())
n_subj   = len(subjects)
print(f'Usable subjects: {n_subj}')

rng = np.random.default_rng(42)

def spearman_brown(r):
    return 2*r / (1+r)

results_sh = {'n400': [], 'p600': []}

for _ in range(1000):
    perm  = rng.permutation(subjects)
    half1 = perm[:n_subj//2]
    half2 = perm[n_subj//2:]

    for comp in ['n400','p600']:
        ga1_parts = [subj_grand[s][['word_idx',comp]] for s in half1]
        ga2_parts = [subj_grand[s][['word_idx',comp]] for s in half2]
        ga1 = (pd.concat(ga1_parts).groupby('word_idx')[comp].mean())
        ga2 = (pd.concat(ga2_parts).groupby('word_idx')[comp].mean())
        common = ga1.index.intersection(ga2.index)
        if len(common) < 50:
            results_sh[comp].append(np.nan); continue
        r, _ = pearsonr(ga1[common].values, ga2[common].values)
        results_sh[comp].append(spearman_brown(r))

for comp in ['n400','p600']:
    arr = np.array(results_sh[comp])
    arr = arr[~np.isnan(arr)]
    print(f'{comp.upper()} split-half (Spearman-Brown):')
    print(f'  mean={arr.mean():.4f}  median={np.median(arr):.4f}  '
          f'95% CI=[{np.percentile(arr,2.5):.4f}, {np.percentile(arr,97.5):.4f}]')

with open(OUT/'brennan_split_half.pkl','wb') as f:
    pickle.dump(results_sh, f)

print(f'\nAll results saved to {OUT}')
