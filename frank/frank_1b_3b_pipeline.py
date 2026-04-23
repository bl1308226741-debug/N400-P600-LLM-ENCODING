#!/usr/bin/env python3
"""
Frank et al. (2015) encoding pipeline for Llama 3.2 1B and 3B.
Sequentially: extract activations → encoding model → bootstrap centroid,
for each model in turn, freeing GPU between them.
"""
import sys, os, time, pickle
import numpy as np
import pandas as pd
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8', line_buffering=True)

BASE      = Path('/root/autodl-tmp/frank_pipeline')
DATA_CSV  = BASE / 'data' / 'frank_erp_grand.csv'
ACT_SRC   = BASE / 'llm_activations'          # 8B activations (for reference)
CACHE_DIR = Path('/root/autodl-tmp/models/modelscope_cache/LLM-Research')
SEED      = 42
N_COMP    = 50
ALPHA     = 10
N_BOOT    = 2000

# ── Load ERP data ─────────────────────────────────────────────────────────────
df = pd.read_csv(DATA_CSV)
df = df.dropna(subset=['n400'])
# group by sentence_id, collect word lists
sentences = {}
for sid, grp in df.groupby('sentence_id'):
    grp_s = grp.sort_values('word_pos')
    sentences[int(sid)] = list(zip(grp_s['word_pos'].astype(int),
                                   grp_s['word'].astype(str)))
print(f'Frank: {len(sentences)} sentences, {len(df)} word-ERP rows', flush=True)

MODELS = [
    dict(scope_id='LLM-Research/Llama-3___2-1B', name='Llama-3.2-1B',
         act_out=BASE / 'llm_activations_1b',
         enc_out=BASE / 'results_1b_encoding',
         boot_out=BASE / 'results_1b_bootstrap'),
    dict(scope_id='LLM-Research/Llama-3___2-3B', name='Llama-3.2-3B',
         act_out=BASE / 'llm_activations_3b',
         enc_out=BASE / 'results_3b_encoding',
         boot_out=BASE / 'results_3b_bootstrap'),
]

from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
from scipy.stats import t as t_dist

def run_encoding_and_bootstrap(act_dir, enc_out, boot_out, model_name):
    """Load activations, run encoding model + bootstrap, save results."""
    enc_out.mkdir(exist_ok=True)
    boot_out.mkdir(exist_ok=True)

    # Align ERP data with activations
    rows_meta, rows_acts = [], []
    for sid in sorted(sentences.keys()):
        pkl_path = act_dir / f'sentence_{sid}.pkl'
        if not pkl_path.exists():
            continue
        with open(pkl_path, 'rb') as f:
            d = pickle.load(f)
        act_dict = d['activations']
        df_s = df[df['sentence_id'] == sid].sort_values('word_pos')
        for _, row in df_s.iterrows():
            wp = int(row['word_pos'])
            if wp not in act_dict:
                continue
            rows_meta.append({'n400': row['n400'],
                               'p600': row['p600'] if 'p600' in row and pd.notna(row.get('p600')) else np.nan})
            rows_acts.append(act_dict[wp])

    df_meta = pd.DataFrame(rows_meta)
    acts_3d  = np.stack(rows_acts, axis=0).astype(np.float32)
    n_words, n_layers, _ = acts_3d.shape
    y_n400 = df_meta['n400'].values.astype(np.float64)
    # P600: use where available, fall back to N400 shape
    p600_mask = df_meta['p600'].notna()
    y_p600 = df_meta['p600'].fillna(0).values.astype(np.float64)
    layers = np.arange(n_layers, dtype=np.float64)

    print(f'  {n_words} words, {n_layers} layers (P600 valid: {p600_mask.sum()})', flush=True)

    # Global PCA
    Xr = np.zeros((n_layers, n_words, N_COMP), dtype=np.float32)
    for l in range(n_layers):
        X_l = acts_3d[:, l, :].astype(np.float64)
        Xs  = StandardScaler().fit_transform(X_l)
        nc  = min(N_COMP, Xs.shape[1], n_words - 2)
        Xr[l, :, :nc] = PCA(n_components=nc, random_state=SEED).fit_transform(Xs).astype(np.float32)
    print('  PCA done.', flush=True)

    def cv_r2(Xl, y, mask=None):
        if mask is not None:
            Xl, y = Xl[mask], y[mask]
        sy = StandardScaler()
        ys = sy.fit_transform(y.reshape(-1,1)).ravel()
        kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
        yp = np.empty_like(ys)
        for tr, te in kf.split(Xl):
            yp[te] = Ridge(alpha=ALPHA).fit(Xl[tr], ys[tr]).predict(Xl[te])
        return float(r2_score(ys, yp))

    r2_n = np.array([cv_r2(Xr[l], y_n400) for l in range(n_layers)])
    r2_p = np.array([cv_r2(Xr[l], y_p600, mask=p600_mask.values) for l in range(n_layers)])

    peak_n = int(np.argmax(r2_n)); peak_p = int(np.argmax(r2_p))
    diff_r2 = r2_p - r2_n
    t_val = diff_r2.mean() / (diff_r2.std(ddof=1) / np.sqrt(n_layers))
    p_paired = float(2 * t_dist.sf(abs(t_val), df=n_layers-1))

    print(f'  N400 peak L{peak_n:02d} R2={r2_n[peak_n]:.4f}  '
          f'P600 peak L{peak_p:02d} R2={r2_p[peak_p]:.4f}  '
          f'diff={peak_p-peak_n:+d}', flush=True)
    print(f'  Paired t({n_layers-1})={t_val:.3f}, p={p_paired:.2e}', flush=True)

    pd.DataFrame({'layer': np.arange(n_layers), 'r2': r2_n}).to_csv(enc_out / 'n400_results.csv', index=False)
    pd.DataFrame({'layer': np.arange(n_layers), 'r2': r2_p}).to_csv(enc_out / 'p600_results.csv', index=False)

    # Bootstrap centroid
    rng  = np.random.default_rng(SEED)
    sy_n = StandardScaler(); yn_s = sy_n.fit_transform(y_n400.reshape(-1,1)).ravel()
    sy_p = StandardScaler()
    y_p600_valid = y_p600[p600_mask.values]
    Xr_p6 = Xr[:, p600_mask.values, :]
    n_p6 = int(p600_mask.sum())
    yp_s = sy_p.fit_transform(y_p600_valid.reshape(-1,1)).ravel()

    def centroid(r2_vec):
        r2c = np.clip(r2_vec, 0, None); s = r2c.sum()
        return float((layers[:len(r2c)] * r2c).sum() / s) if s > 0 else float(layers[:len(r2c)].mean())

    obs_cn = centroid(r2_n); obs_cp = centroid(r2_p)
    print(f'  Centroids: N400=L{obs_cn:.2f}  P600=L{obs_cp:.2f}  diff={obs_cp-obs_cn:.2f}', flush=True)
    print(f'  Bootstrap {N_BOOT} iters...', flush=True)

    cn_b = np.empty(N_BOOT); cp_b = np.empty(N_BOOT)
    pn_b = np.empty(N_BOOT, int); pp_b = np.empty(N_BOOT, int)
    ridge = Ridge(alpha=ALPHA)

    for b in range(N_BOOT):
        if b % 500 == 0: print(f'    iter {b}/{N_BOOT}', flush=True)
        # N400 bootstrap
        idx_n = rng.choice(n_words, n_words, replace=True)
        oob_n = np.setdiff1d(np.arange(n_words), idx_n)
        if len(oob_n) < 10: oob_n = idx_n
        yn_bi = yn_s[idx_n]; yn_oi = yn_s[oob_n]
        # P600 bootstrap (separate mask)
        idx_p = rng.choice(n_p6, n_p6, replace=True)
        oob_p = np.setdiff1d(np.arange(n_p6), idx_p)
        if len(oob_p) < 10: oob_p = idx_p
        yp_bi = yp_s[idx_p]; yp_oi = yp_s[oob_p]

        r2n_b = np.empty(n_layers); r2p_b = np.empty(n_layers)
        for l in range(n_layers):
            Xl_nb = Xr[l, idx_n, :]; Xl_no = Xr[l, oob_n, :]
            ridge.fit(Xl_nb, yn_bi)
            ss_r = ((yn_oi - ridge.predict(Xl_no))**2).sum()
            ss_t = ((yn_oi - yn_oi.mean())**2).sum()
            r2n_b[l] = 1 - ss_r/ss_t if ss_t > 0 else 0

            Xl_pb = Xr_p6[l, idx_p, :]; Xl_po = Xr_p6[l, oob_p, :]
            ridge.fit(Xl_pb, yp_bi)
            ss_r = ((yp_oi - ridge.predict(Xl_po))**2).sum()
            ss_t = ((yp_oi - yp_oi.mean())**2).sum()
            r2p_b[l] = 1 - ss_r/ss_t if ss_t > 0 else 0

        cn_b[b] = centroid(r2n_b); cp_b[b] = centroid(r2p_b)
        pn_b[b] = int(np.argmax(r2n_b)); pp_b[b] = int(np.argmax(r2p_b))

    diff_c = cp_b - cn_b; diff_p = pp_b - pn_b
    p_cent = float(np.mean(diff_c > 0)); p_peak = float(np.mean(diff_p > 0))

    print(f'\n  === {model_name} Frank Results ===', flush=True)
    print(f'  N400 peak obs=L{peak_n:02d} mode=L{int(pd.Series(pn_b).mode()[0]):02d} '
          f'95%CI[L{int(np.percentile(pn_b,2.5)):02d},L{int(np.percentile(pn_b,97.5)):02d}]', flush=True)
    print(f'  P600 peak obs=L{peak_p:02d} mode=L{int(pd.Series(pp_b).mode()[0]):02d} '
          f'95%CI[L{int(np.percentile(pp_b,2.5)):02d},L{int(np.percentile(pp_b,97.5)):02d}]', flush=True)
    print(f'  Peak diff obs={peak_p-peak_n:+d} P(P600>N400)={p_peak:.4f}', flush=True)
    print(f'  Centroid N400=L{obs_cn:.2f} P600=L{obs_cp:.2f} diff={obs_cp-obs_cn:.2f} '
          f'95%CI[{np.percentile(diff_c,2.5):.2f},{np.percentile(diff_c,97.5):.2f}] P={p_cent:.4f}', flush=True)
    print(f'  Paired t({n_layers-1})={t_val:.3f} p={p_paired:.2e}', flush=True)

    pd.DataFrame([{
        'model': model_name, 'dataset': 'Frank',
        'n_layers': n_layers, 'n_words_n400': n_words, 'n_words_p600': n_p6,
        'obs_peak_n400': peak_n, 'obs_peak_p600': peak_p, 'obs_peak_diff': peak_p-peak_n,
        'peak_mode_n400': int(pd.Series(pn_b).mode()[0]),
        'peak_mode_p600': int(pd.Series(pp_b).mode()[0]),
        'p_peak_p600_deeper': round(p_peak,4),
        'obs_cent_n400': round(obs_cn,3), 'obs_cent_p600': round(obs_cp,3),
        'obs_cent_diff': round(obs_cp-obs_cn,3),
        'cent_ci_lo': round(float(np.percentile(diff_c,2.5)),3),
        'cent_ci_hi': round(float(np.percentile(diff_c,97.5)),3),
        'p_cent_p600_deeper': round(p_cent,4),
        'n400_peak_r2': round(r2_n[peak_n],4), 'p600_peak_r2': round(r2_p[peak_p],4),
        'paired_t': round(t_val,3), 'paired_p': round(p_paired,6),
        'n_boot': N_BOOT,
    }]).to_csv(boot_out / 'summary.csv', index=False)
    pd.DataFrame({'peak_n400': pn_b, 'peak_p600': pp_b,
                  'cent_n400': cn_b, 'cent_p600': cp_b}).to_csv(
        boot_out / 'distribution.csv', index=False)
    print(f'  Saved to {boot_out}', flush=True)
    return r2_n, r2_p, n_layers, peak_n, peak_p

# ═══════════════════════════════════════════════════════════════════════════════
# Main loop: run each model
# ═══════════════════════════════════════════════════════════════════════════════
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

for m in MODELS:
    print('\n' + '='*60, flush=True)
    print(f'MODEL: {m["name"]}', flush=True)
    print('='*60, flush=True)

    m['act_out'].mkdir(parents=True, exist_ok=True)
    m['enc_out'].mkdir(parents=True, exist_ok=True)
    m['boot_out'].mkdir(parents=True, exist_ok=True)

    # Find model path
    model_path = str(CACHE_DIR / m['scope_id'])
    if not (Path(model_path) / 'config.json').exists():
        # try alternate naming
        for cand in CACHE_DIR.iterdir():
            if '1B' in m['name'] and '1B' in cand.name.upper().replace('-','').replace('_','') or \
               '3B' in m['name'] and '3B' in cand.name.upper().replace('-','').replace('_',''):
                if (cand / 'config.json').exists():
                    model_path = str(cand); break
    print(f'Model path: {model_path}', flush=True)

    # ── Extract activations ──────────────────────────────────────────────────
    sent_ids   = sorted(sentences.keys())
    n_done     = sum(1 for sid in sent_ids if (m['act_out'] / f'sentence_{sid}.pkl').exists())
    n_todo     = len(sent_ids) - n_done
    print(f'Sentences: {n_done} done, {n_todo} to extract', flush=True)

    if n_todo > 0:
        print('Loading model...', flush=True)
        device    = 'cuda' if torch.cuda.is_available() else 'cpu'
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        llm       = AutoModelForCausalLM.from_pretrained(
                        model_path, dtype=torch.float16,
                        device_map='auto', output_hidden_states=True)
        llm.eval()
        n_hidden    = llm.config.num_hidden_layers + 1
        hidden_size = llm.config.hidden_size
        print(f'Loaded: {n_hidden} hidden states, hidden_size={hidden_size}', flush=True)

        t0 = time.time()
        n_words_done = 0
        for si, sid in enumerate(sent_ids):
            out_path = m['act_out'] / f'sentence_{sid}.pkl'
            if out_path.exists(): continue

            word_pos_list = sentences[sid]
            words = [w for _, w in word_pos_list]
            activations = {}

            for i, (wp, word) in enumerate(word_pos_list):
                context = ' '.join(words[:i+1])
                enc = tokenizer(context, return_tensors='pt').to(device)
                with torch.no_grad():
                    out = llm(**enc)
                last_tok = enc['input_ids'].shape[1] - 1
                act = np.stack([
                    out.hidden_states[layer][0, last_tok, :].float().cpu().numpy()
                    for layer in range(n_hidden)
                ], axis=0).astype(np.float32)
                activations[wp] = act
                n_words_done += 1

            pkl = {'word_pos_list': word_pos_list, 'activations': activations,
                   'model': m['name'], 'n_layers': n_hidden}
            with open(out_path, 'wb') as f:
                pickle.dump(pkl, f)

            if (si+1) % 50 == 0:
                rate = n_words_done / (time.time()-t0)
                print(f'  {si+1}/{len(sent_ids)} sentences  {rate:.1f} w/s', flush=True)

        elapsed = time.time() - t0
        print(f'Extraction done: {n_words_done} words in {elapsed:.0f}s', flush=True)
        del llm; torch.cuda.empty_cache()
    else:
        print('All sentences already extracted.', flush=True)

    # ── Encoding + Bootstrap ─────────────────────────────────────────────────
    print(f'\nRunning encoding model + bootstrap...', flush=True)
    run_encoding_and_bootstrap(m['act_out'], m['enc_out'], m['boot_out'], m['name'])

print('\n' + '='*60, flush=True)
print('ALL DONE.', flush=True)
print('='*60, flush=True)
