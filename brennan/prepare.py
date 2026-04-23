#!/usr/bin/env python3
"""
brennan_prepare_v6.py — uses proc.zip for correct preprocessing:
  - epoch boundaries from trl (correct timing, no AUDIO_START_S guessing)
  - ICA artifact removal (unmixing matrix + rejcomp)
  - trial/channel rejection (trialpicks + chanpicks)
"""
import sys, io, zipfile, numpy as np, pandas as pd, scipy.io, scipy.signal, scipy.linalg
from pathlib import Path
from scipy.stats import pearsonr

DATA     = Path(r'C:\Users\ZhuanZ（无密码）\Downloads')
PROC_ZIP = DATA / 'proc.zip'
STIM     = DATA / 'AliceChapterOne-EEG.csv'
OUT      = Path(r'C:\Users\ZhuanZ（无密码）\brennan_erp_grand.csv')

FS = 500
HP_FREQ = 0.1
b_hp, a_hp = scipy.signal.butter(2, HP_FREQ/(FS/2), btype='high')

# Epoch params from proc.mat (offset=-150 → 300ms pre, 1000ms post at 500Hz)
EPOCH_PRE_SAMP  = 150   # samples before event (300ms)
EPOCH_POST_SAMP = 500   # samples after event (1000ms)
EPOCH_LEN       = EPOCH_PRE_SAMP + EPOCH_POST_SAMP  # 650
t_axis = np.arange(EPOCH_LEN) / FS - EPOCH_PRE_SAMP / FS  # -0.3 to 0.998
t_n400 = (t_axis >= 0.300) & (t_axis <= 0.500)
t_p600 = (t_axis >= 0.500) & (t_axis <= 0.900)

df_stim = pd.read_csv(STIM)
rnn_map = dict(zip(df_stim['Order'].astype(int), df_stim['RNN']))

ds = scipy.io.loadmat(str(DATA/'datasets.mat'), squeeze_me=True, struct_as_record=False)
use_files = list(ds['use'])
print(f'Subjects: {len(use_files)}')

# Load proc.zip index
with zipfile.ZipFile(PROC_ZIP) as zf:
    proc_names = {Path(n).stem: n for n in zf.namelist() if n.endswith('.mat')}

all_subj = []

for fname in use_files:
    sid = fname.replace('.mat', '')
    mat_path = DATA / fname
    if not mat_path.exists():
        print(f'  SKIP (no raw): {fname}'); continue
    if sid not in proc_names:
        print(f'  SKIP (no proc): {sid}'); continue

    print(f'  {sid}...', flush=True, end=' ')

    # --- load proc ---
    with zipfile.ZipFile(PROC_ZIP) as zf:
        with zf.open(proc_names[sid]) as f:
            pmat = scipy.io.loadmat(io.BytesIO(f.read()),
                                    squeeze_me=True, struct_as_record=False)
    proc = pmat['proc']
    trl       = proc.trl         # (2129, 6): [start, end, offset, seg, tmin, Order]
    ica       = proc.ica
    rej       = proc.rejections

    # Final trial/channel selection (1-indexed in MATLAB)
    trial_keep = rej.final.trialpicks.astype(int) - 1   # 0-indexed rows into trl
    chan_keep   = list(rej.final.chanpicks.astype(str))  # channel label strings

    # ICA
    unmixing  = ica.unmixing.astype(np.float64)   # (n_comp, n_ica_ch)
    topolabel = list(ica.topolabel.astype(str))    # channel labels used in ICA
    rejcomp   = ica.rejcomp.astype(int) - 1       # 0-indexed component indices

    # Compute mixing = pinv(unmixing); projection to remove artifact components
    mixing = scipy.linalg.pinv(unmixing)           # (n_ica_ch, n_comp)
    # Mask: keep all components except rejected ones
    keep_comp = np.ones(unmixing.shape[0], dtype=bool)
    keep_comp[rejcomp] = False
    # Reduced projection matrix: mixing_k @ unmixing_k (clean subspace)
    clean_proj = mixing[:, keep_comp] @ unmixing[keep_comp, :]  # (n_ica_ch, n_ica_ch)

    # --- load raw EEG ---
    mat    = scipy.io.loadmat(str(mat_path), squeeze_me=True, struct_as_record=False)
    raw    = mat['raw']
    eeg    = raw.trial.astype(np.float64)    # (n_ch, n_samp)
    labels = list(raw.label.astype(str))
    n_samp = eeg.shape[1]
    label2idx = {l: i for i, l in enumerate(labels)}

    # High-pass filter
    for i in range(eeg.shape[0]):
        eeg[i] = scipy.signal.filtfilt(b_hp, a_hp, eeg[i])

    # Build 56-channel EEG for ICA in topolabel order
    # Channel '29' is the implicit reference (not in raw) → add as zeros
    eeg_ica = np.zeros((len(topolabel), n_samp))
    for ci, ch_label in enumerate(topolabel):
        if ch_label in label2idx:
            eeg_ica[ci] = eeg[label2idx[ch_label]]
        # else: leave as zeros (implicit reference channel '29')

    # Apply clean projection (56×56): remove artifact ICA components
    eeg_clean_56 = clean_proj @ eeg_ica            # (56, n_samp)

    # Select final channels from cleaned ICA space
    topo2ci = {ch: i for i, ch in enumerate(topolabel)}
    final_ch_in_topo = [topo2ci[ch] for ch in chan_keep if ch in topo2ci]
    eeg_final = eeg_clean_56[final_ch_in_topo, :]  # (n_final_ch, n_samp)

    # --- epoch extraction ---
    rows = []
    for ti in trial_keep:
        if ti >= len(trl): continue
        start_s = int(trl[ti, 0]) - 1       # MATLAB 1-indexed → Python 0-indexed
        offset  = int(trl[ti, 2])           # negative = samples before event
        event_s = start_s - offset          # event sample (0-indexed)
        word_idx = int(trl[ti, 5])          # Order column

        ep_start = event_s - EPOCH_PRE_SAMP
        ep_end   = event_s + EPOCH_POST_SAMP
        if ep_start < 0 or ep_end > n_samp: continue

        epoch = eeg_final[:, ep_start:ep_end]    # (n_final_ch, EPOCH_LEN)
        baseline = epoch[:, :EPOCH_PRE_SAMP].mean(axis=1, keepdims=True)
        avg = (epoch - baseline).mean(axis=0)    # mean across channels

        rows.append({'word_idx': word_idx,
                     'n400': float(avg[t_n400].mean()),
                     'p600': float(avg[t_p600].mean())})

    if rows:
        df_s = pd.DataFrame(rows)
        rnns = [rnn_map.get(w, np.nan) for w in df_s['word_idx']]
        valid = ~np.isnan(rnns)
        if valid.sum() > 50:
            r_n, _ = pearsonr(df_s['n400'][valid], np.array(rnns)[valid])
        else:
            r_n = float('nan')
        all_subj.append(df_s)
        print(f'{len(rows)} trials  N400={df_s.n400.mean():.3f}  r_rnn={r_n:.4f}')

if not all_subj:
    print('ERROR: no data'); sys.exit(1)

df_all   = pd.concat(all_subj, ignore_index=True)
df_grand = df_all.groupby('word_idx', as_index=False).agg(
    n400=('n400','mean'), p600=('p600','mean'), n_subj=('n400','count'))
df_grand = df_grand.sort_values('word_idx').reset_index(drop=True)
df_grand['word'] = df_grand['word_idx'].map(
    dict(zip(df_stim['Order'].astype(int), df_stim['Word'])))

df_grand.to_csv(OUT, index=False)
print(f'\nSaved: {OUT}  shape={df_grand.shape}')
print(f'N400: {df_grand.n400.min():.3f} to {df_grand.n400.max():.3f} uV')
print(f'P600: {df_grand.p600.min():.3f} to {df_grand.p600.max():.3f} uV')
print(f'Subjects per word: mean={df_grand.n_subj.mean():.1f}')

merged = df_grand.merge(df_stim[['Order','RNN']].rename(columns={'Order':'word_idx'}),
                        on='word_idx')
r_n400, p_n400 = pearsonr(merged['n400'], merged['RNN'])
r_p600, p_p600 = pearsonr(merged['p600'], merged['RNN'])
print(f'\nSanity check:')
print(f'  N400 ~ RNN: r={r_n400:.4f}  p={p_n400:.4f}')
print(f'  P600 ~ RNN: r={r_p600:.4f}  p={p_p600:.4f}')
print(df_grand.head(5).to_string())
