"""
pca_sensitivity_test.py — Task 1: Global PCA vs Nested PCA sensitivity check
Only tests L10 (N400 peak) and L15 (P600 peak).
"""
import pickle, time
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score

BASE    = Path('/root/autodl-tmp/derco_pipeline')
ACT_DIR = BASE / 'llm_activations'
CSV     = BASE / 'results_v3' / 'n400_p600_roi.csv'

N_COMP   = 50
CV_FOLDS = 5
ALPHAS   = [0.01, 0.1, 1, 10, 100, 1000]
SEED     = 42
TEST_LAYERS = [10, 15]

# ── load CSV ────────────────────────────────────────────────────────────────
print('Loading CSV …')
df_raw  = pd.read_csv(CSV)
print(f'  Columns: {df_raw.columns.tolist()}')
df_word = (df_raw
           .groupby(['article_idx', 'word_pos', 'level', 'p_cloze'], as_index=False)
           [['n400', 'p600']].mean())
print(f'  Word-level rows: {len(df_word)}')

# ── load activations ────────────────────────────────────────────────────────
print('Loading activations …')
rows_meta, rows_acts = [], []
for ai in range(5):
    fpath = ACT_DIR / f'article_{ai}.pkl'
    if not fpath.exists():
        print(f'  WARN: {fpath} not found, skipping')
        continue
    with open(fpath, 'rb') as f:
        d = pickle.load(f)
    act_dict = d['activations']
    for _, row in df_word[df_word['article_idx'] == ai].iterrows():
        wp = int(row['word_pos'])
        if wp in act_dict:
            rows_meta.append({'n400': row['n400'], 'p600': row['p600']})
            rows_acts.append(act_dict[wp])

df_aligned    = pd.DataFrame(rows_meta)
acts_3d       = np.stack(rows_acts, axis=0)           # (n_words, n_layers, hidden)
acts_by_layer = acts_3d.transpose(1, 0, 2)            # (n_layers, n_words, hidden)
n_layers, n_words, _ = acts_by_layer.shape
y_n400 = df_aligned['n400'].values.astype(np.float64)
y_p600 = df_aligned['p600'].values.astype(np.float64)
print(f'  {n_words} words, {n_layers} layers')

# ── comparison function ──────────────────────────────────────────────────────
def compare_pca_methods(X_raw, y, layer_idx, seed=SEED):
    """Returns (global_r2, nested_r2)"""
    rng = np.random.default_rng(seed)
    outer = list(KFold(CV_FOLDS, shuffle=True, random_state=seed).split(X_raw))

    # ── Global PCA: fit once on all data ─────────────────────────────────────
    pca_global = PCA(n_components=min(N_COMP, X_raw.shape[1], n_words - 1),
                     random_state=seed)
    Xr_global  = pca_global.fit_transform(X_raw).astype(np.float64)

    y_pred_global = np.empty(n_words)
    for tr, te in outer:
        rcv = RidgeCV(alphas=ALPHAS, cv=CV_FOLDS)
        rcv.fit(Xr_global[tr], y[tr])
        y_pred_global[te] = rcv.predict(Xr_global[te])
    global_r2 = r2_score(y, y_pred_global)

    # ── Nested PCA: fit inside each fold on training set only ─────────────────
    y_pred_nested = np.empty(n_words)
    for tr, te in outer:
        pca_fold = PCA(n_components=min(N_COMP, X_raw.shape[1], len(tr) - 1),
                       random_state=seed)
        Xr_tr = pca_fold.fit_transform(X_raw[tr]).astype(np.float64)
        Xr_te = pca_fold.transform(X_raw[te]).astype(np.float64)
        rcv = RidgeCV(alphas=ALPHAS, cv=CV_FOLDS)
        rcv.fit(Xr_tr, y[tr])
        y_pred_nested[te] = rcv.predict(Xr_te)
    nested_r2 = r2_score(y, y_pred_nested)

    return global_r2, nested_r2

# ── run for both targets and both layers ─────────────────────────────────────
print('\nRunning Global vs Nested PCA comparison …')
print(f'{"Layer":>6}  {"Target":>6}  {"Global R²":>10}  {"Nested R²":>10}  {"dR2(abs)":>9}  {"Diff %":>8}')
print('-' * 52)

results = []
for l in TEST_LAYERS:
    X_raw = acts_by_layer[l].astype(np.float64)
    for target_name, y in [('N400', y_n400), ('P600', y_p600)]:
        t0 = time.time()
        g_r2, n_r2 = compare_pca_methods(X_raw, y, l)
        diff_abs = abs(n_r2 - g_r2)                        # 绝对差（R² 单位，稳定）
        diff_pct = diff_abs / (abs(g_r2) + 1e-9) * 100     # 相对差（%），g_r2≈0 时不稳定
        elapsed  = time.time() - t0
        print(f'  L{l:02d}   {target_name:>6}  {g_r2:10.4f}  {n_r2:10.4f}  {diff_abs:9.4f}  {diff_pct:7.1f}%  ({elapsed:.1f}s)')
        results.append(dict(layer=l, target=target_name,
                            global_r2=g_r2, nested_r2=n_r2,
                            diff_abs=diff_abs, diff_pct=diff_pct))

# ── verdict ───────────────────────────────────────────────────────────────────
max_abs  = max(r['diff_abs'] for r in results)
max_diff = max(r['diff_pct'] for r in results)
unstable = [r for r in results if abs(r['global_r2']) < 0.02]
print('\n' + '=' * 52)
print('VERDICT')
print('=' * 52)
print(f'  Maximum R² difference: abs dR2 = {max_abs:.4f}, relative = {max_diff:.1f}%')
if unstable:
    print(f'  NOTE: relative % is unstable where global R²≈0 '
          f'({len(unstable)}/{len(results)} cells); use abs dR2 there.')
if max_diff > 15:
    print('  ⚠  Difference > 15% — recommend FULL RERUN with nested PCA.')
    print('  → Proceed with Task 2 (refit all 33 layers).')
else:
    print(f'  ✓  Difference ≤ 15% — impact is manageable.')
    print(f'\n  Global PCA与Nested PCA差异为{max_diff:.1f}%，影响可控。')
    print('  建议在方法部分注明，并将nested结果作为补充材料Table S1。')
print('=' * 52)
