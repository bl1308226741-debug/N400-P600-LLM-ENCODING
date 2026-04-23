"""
lmm_analysis.py — LMM two-model comparison for N400 and P600
Model 1 (main):   DV ~ p_cloze_z + WordFrequency_z + NumberOfLetters_z + (1|subject) + (1|article_idx)
Model 2 (robust): DV ~ surprisal_z + WordFrequency_z + NumberOfLetters_z + (1|subject) + (1|article_idx)
"""
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import norm

import statsmodels.formula.api as smf

BASE    = Path('/root/autodl-tmp/derco_pipeline')
CSV     = BASE / 'results_v3' / 'n400_p600_roi.csv'
OUT_DIR = BASE / 'results_lmm'
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── load & prepare ───────────────────────────────────────────────────────────
print('Loading CSV …')
df = pd.read_csv(CSV)
print(f'  Columns: {df.columns.tolist()}')
print(f'  Shape:   {df.shape}')

df = df.dropna(subset=['n400', 'p600', 'p_cloze', 'WordFrequency', 'NumberOfLetters',
                        'subject', 'article_idx']).copy()
df['article_idx'] = df['article_idx'].astype(str)   # treat as categorical for vc_formula
df['surprisal']   = -np.log2(df['p_cloze'].clip(1e-10, 1))

for col in ['p_cloze', 'WordFrequency', 'NumberOfLetters', 'surprisal']:
    mu = df[col].mean(); sd = df[col].std()
    df[f'{col}_z'] = (df[col] - mu) / (sd + 1e-12)

print(f'  Rows after dropna: {len(df)}  |  Subjects: {df["subject"].nunique()}  '
      f'|  Articles: {df["article_idx"].nunique()}')

# ── convergence-aware fit ────────────────────────────────────────────────────
OPTIMIZERS = [
    ('default', dict()),
    ('powell',  dict(method='powell')),
    ('nm',      dict(method='nm')),       # Nelder-Mead ≈ bobyqa
]

def fit_with_fallback(formula, df, tag):
    """Try optimizers in order; return (result, optimizer_name, converged:bool)."""
    for opt_name, fit_kw in OPTIMIZERS:
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                md  = smf.mixedlm(formula, df,
                                  groups=df['subject'],
                                  vc_formula={'article_idx': '0 + C(article_idx)'})
                res = md.fit(reml=True, **fit_kw)
            bad = any(
                'Hessian' in str(w.message) or
                'failed'  in str(w.message).lower() or
                'did not converge' in str(w.message).lower()
                for w in caught
            )
            if bad:
                print(f'    [{tag}] {opt_name}: converged with warnings → trying next')
                continue
            print(f'    [{tag}] {opt_name}: OK')
            return res, opt_name, True
        except Exception as e:
            print(f'    [{tag}] {opt_name}: error — {e}')

    # fallback: return last attempt regardless
    print(f'    [{tag}] nm (fallback, warnings accepted)')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        md  = smf.mixedlm(formula, df,
                          groups=df['subject'],
                          vc_formula={'article_idx': '0 + C(article_idx)'})
        res = md.fit(reml=True, method='nm')
    return res, 'nm [fallback]', False

# ── extract fixed-effects table ───────────────────────────────────────────────
def extract_fe(res, predictors):
    rows = []
    for pred in predictors:
        if pred not in res.fe_params:
            continue
        b   = float(res.fe_params[pred])
        se  = float(res.bse_fe[pred])
        t   = b / (se + 1e-12)
        p   = float(2 * norm.sf(abs(t)))
        ci_low  = b - 1.96 * se
        ci_high = b + 1.96 * se
        rows.append(dict(predictor=pred, beta=round(b,4), SE=round(se,4),
                         t=round(t,3), p=round(p,4),
                         CI_low=round(ci_low,4), CI_high=round(ci_high,4)))
    return pd.DataFrame(rows)

# ── run all four models ───────────────────────────────────────────────────────
models = {
    'n400_pcloze':    ('n400 ~ p_cloze_z + WordFrequency_z + NumberOfLetters_z',
                       ['p_cloze_z',   'WordFrequency_z', 'NumberOfLetters_z']),
    'p600_pcloze':    ('p600 ~ p_cloze_z + WordFrequency_z + NumberOfLetters_z',
                       ['p_cloze_z',   'WordFrequency_z', 'NumberOfLetters_z']),
    'n400_surprisal': ('n400 ~ surprisal_z + WordFrequency_z + NumberOfLetters_z',
                       ['surprisal_z', 'WordFrequency_z', 'NumberOfLetters_z']),
    'p600_surprisal': ('p600 ~ surprisal_z + WordFrequency_z + NumberOfLetters_z',
                       ['surprisal_z', 'WordFrequency_z', 'NumberOfLetters_z']),
}

results   = {}
opt_used  = {}
fe_tables = {}

for key, (formula, preds) in models.items():
    print(f'\nFitting {key} …')
    res, opt, conv = fit_with_fallback(formula, df, key)
    results[key]   = res
    opt_used[key]  = opt
    fe_tables[key] = extract_fe(res, preds)
    fe_tables[key].to_csv(OUT_DIR / f'lmm_{key}.csv', index=False)
    print(f'  Saved: results_lmm/lmm_{key}.csv')

# ── print comparison summary ──────────────────────────────────────────────────
def fmt_row(df_fe, pred):
    row = df_fe[df_fe['predictor'] == pred]
    if row.empty:
        return '—'
    r = row.iloc[0]
    p_str = f'{r["p"]:.4f}' if r['p'] >= 0.0001 else '<.0001'
    return f'β={r["beta"]:+.3f} SE={r["SE"]:.3f} t={r["t"]:+.2f} p={p_str}'

print('\n\n' + '='*70)
print('=== N400 LMM结果对比 ===')
print(f'{"变量":<16} {"主模型(p_cloze)":<36} {"鲁棒性(surprisal)":<36}')
print('-'*88)
for p1, p2 in [('p_cloze_z', 'surprisal_z'),
               ('WordFrequency_z', 'WordFrequency_z'),
               ('NumberOfLetters_z', 'NumberOfLetters_z')]:
    label = p1 if p1 == p2 else f'{p1}/{p2}'
    c1 = fmt_row(fe_tables['n400_pcloze'],    p1)
    c2 = fmt_row(fe_tables['n400_surprisal'], p2)
    print(f'{label:<16} {c1:<36} {c2:<36}')

print('\n=== P600 LMM结果对比 ===')
print(f'{"变量":<16} {"主模型(p_cloze)":<36} {"鲁棒性(surprisal)":<36}')
print('-'*88)
for p1, p2 in [('p_cloze_z', 'surprisal_z'),
               ('WordFrequency_z', 'WordFrequency_z'),
               ('NumberOfLetters_z', 'NumberOfLetters_z')]:
    label = p1 if p1 == p2 else f'{p1}/{p2}'
    c1 = fmt_row(fe_tables['p600_pcloze'],    p1)
    c2 = fmt_row(fe_tables['p600_surprisal'], p2)
    print(f'{label:<16} {c1:<36} {c2:<36}')

print('\n=== 收敛情况 ===')
for key, opt in opt_used.items():
    print(f'  {key:<20}: {opt}')
print('='*70)
print('ALL DONE')
