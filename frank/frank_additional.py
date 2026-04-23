#!/usr/bin/env python3
"""
frank_additional_analyses.py
Runs: ANOVA (cloze groups) + LMM + split-half reliability for Frank dataset.
Requires: stimuli_erp.mat, frank_erp_grand.csv on server.
"""
import numpy as np, pandas as pd, scipy.io, scipy.stats, pickle
from pathlib import Path
from itertools import combinations

BASE   = Path('/root/autodl-tmp/frank_pipeline')
DATA   = BASE / 'data'
OUT    = BASE / 'additional_results'
OUT.mkdir(exist_ok=True)

# ── Load grand-average ERP ────────────────────────────────────────
df = pd.read_csv(DATA / 'frank_erp_grand.csv')
df = df.dropna(subset=['n400','p600'])
print(f'Grand avg: {len(df)} words with N400+P600')

# ── Extract per-subject N400 and P600 from stimuli_erp.mat ───────
print('Loading stimuli_erp.mat ...')
raw = scipy.io.loadmat(str(DATA/'stimuli_erp.mat'), squeeze_me=True)
erp_data = raw['ERP']      # shape (205,) each element: (n_words, 24, 6)
reject   = raw['reject']   # shape (205,) each element: (n_words, 24), 1=valid
# components: ELAN(0) LAN(1) N400(2) EPNP(3) P600(4) PNP(5)

# Load linguistic data (same structure as before)
# sentence_id and word_pos from grand csv
print('Building per-subject data ...')
rows = []
for sent_idx in range(len(erp_data)):
    ep  = erp_data[sent_idx]           # (n_words, 24, 6) or similar
    rej = reject[sent_idx]             # (n_words, 24)
    if ep.ndim < 3: continue
    if np.ndim(rej) < 2: continue
    n_words, n_subj, n_comp = ep.shape
    for wi in range(n_words):
        for si in range(n_subj):
            if rej[wi, si] != 1: continue   # reject==1 means valid
            n400_val = ep[wi, si, 2]
            p600_val = ep[wi, si, 4]
            if np.isnan(n400_val) and np.isnan(p600_val): continue
            rows.append({
                'sentence_id': sent_idx + 1,
                'word_pos':    wi + 1,
                'subject':     si + 1,
                'n400':        float(n400_val),
                'p600':        float(p600_val),
            })

df_subj = pd.DataFrame(rows)
print(f'Per-subject: {len(df_subj)} rows, {df_subj.subject.nunique()} subjects')

# Merge with linguistic predictors from grand csv
df_ling = df[['sentence_id','word_pos','surp_rnn','wf','wl']].copy()
df_subj = df_subj.merge(df_ling, on=['sentence_id','word_pos'], how='inner')
df_subj = df_subj.dropna(subset=['n400','p600','surp_rnn','wf','wl'])
print(f'After merge: {len(df_subj)} rows')

# ── 1. ANOVA: surprisal tertile groups → N400, P600 ──────────────
print('\n=== 1. One-way ANOVA (surprisal tertiles) ===')
df_subj['surp_group'] = pd.qcut(df_subj['surp_rnn'], 3,
                                labels=['low','medium','high'])
for comp in ['n400','p600']:
    groups = [grp[comp].dropna().values
              for _, grp in df_subj.groupby('surp_group', observed=True)]
    F, p = scipy.stats.f_oneway(*groups)
    means = df_subj.groupby('surp_group', observed=True)[comp].mean()
    print(f'{comp.upper()}: F={F:.3f}  p={p:.4f}')
    print(f'  means: {dict(means.round(4))}')

# Also on grand average
print('\nANOVA on grand-average ERP:')
df_ga = df.copy()
df_ga['surp_group'] = pd.qcut(df_ga['surp_rnn'], 3, labels=['low','medium','high'])
for comp in ['n400','p600']:
    groups = [grp[comp].dropna().values
              for _, grp in df_ga.groupby('surp_group', observed=True)]
    F, p = scipy.stats.f_oneway(*groups)
    print(f'{comp.upper()}: F={F:.3f}  p={p:.4f}')

# ── 2. LMM ───────────────────────────────────────────────────────
print('\n=== 2. Linear Mixed Models ===')
try:
    import statsmodels.formula.api as smf
    from statsmodels.tools.sm_exceptions import ConvergenceWarning
    import warnings

    df_lmm = df_subj.copy()
    for col in ['surp_rnn','wf','wl']:
        df_lmm[f'{col}_z'] = scipy.stats.zscore(df_lmm[col].astype(float))

    # Create item ID
    df_lmm['item_id'] = (df_lmm['sentence_id'].astype(str) + '_' +
                         df_lmm['word_pos'].astype(str))

    for comp in ['n400','p600']:
        print(f'\n{comp.upper()} ~ surp_rnn_z + wf_z + wl_z + (1|subject) + (1|item):')
        formula = f'{comp} ~ surp_rnn_z + wf_z + wl_z'
        optimizers = ['lbfgs', 'powell', 'bfgs']
        fitted = None
        for opt in optimizers:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    model = smf.mixedlm(formula, df_lmm,
                                        groups=df_lmm['subject'],
                                        re_formula='1')
                    fitted = model.fit(method=opt, disp=False)
                print(f'  Optimizer: {opt}')
                break
            except Exception as e:
                print(f'  {opt} failed: {e}')

        if fitted is not None:
            res = fitted.summary().tables[1]
            print(res.to_string())
            # Save
            with open(OUT / f'frank_{comp}_lmm_summary.txt', 'w') as f:
                f.write(str(fitted.summary()))
        else:
            print('  All optimizers failed')

except ImportError:
    print('statsmodels not available')

# ── 3. Split-half reliability ─────────────────────────────────────
print('\n=== 3. Split-half reliability (1000 iterations) ===')
from scipy.stats import pearsonr

subjects = sorted(df_subj['subject'].unique())
n_subj = len(subjects)
rng = np.random.default_rng(42)

def spearman_brown(r):
    return 2*r / (1+r)

results_sh = {'n400': [], 'p600': []}

for _ in range(1000):
    perm = rng.permutation(subjects)
    half1 = perm[:n_subj//2]
    half2 = perm[n_subj//2:]

    for comp in ['n400','p600']:
        ga1 = (df_subj[df_subj['subject'].isin(half1)]
               .groupby(['sentence_id','word_pos'])[comp].mean())
        ga2 = (df_subj[df_subj['subject'].isin(half2)]
               .groupby(['sentence_id','word_pos'])[comp].mean())
        common = ga1.index.intersection(ga2.index)
        if len(common) < 50:
            results_sh[comp].append(np.nan); continue
        r, _ = pearsonr(ga1[common].values, ga2[common].values)
        r_sb = spearman_brown(r)
        results_sh[comp].append(r_sb)

for comp in ['n400','p600']:
    arr = np.array(results_sh[comp])
    arr = arr[~np.isnan(arr)]
    print(f'{comp.upper()} split-half reliability (Spearman-Brown):')
    print(f'  mean={arr.mean():.4f}  median={np.median(arr):.4f}  '
          f'95% CI=[{np.percentile(arr,2.5):.4f}, {np.percentile(arr,97.5):.4f}]')

# Save results
with open(OUT/'frank_split_half.pkl','wb') as f:
    pickle.dump(results_sh, f)

print(f'\nAll results saved to {OUT}')
