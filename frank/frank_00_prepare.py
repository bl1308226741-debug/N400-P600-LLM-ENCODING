#!/usr/bin/env python3
"""
00_prepare_frank.py
Converts Frank et al. (2015) EEG data to grand-averaged word-level CSV.

Expected input (place ONE of these in frank_pipeline/data/):
  - *.rda or *.RData  -- R data file (most common)
  - *.csv             -- already comma-separated
  - *.txt             -- tab-separated

Output: frank_pipeline/data/frank_erp_grand.csv
  Columns: sentence_id, word_pos, word, n400, [p600], cloze, wf, wl, surp_ng, surp_rnn, level

Cloze grouping (to match DERCo): low < 0.1, high > 0.5, medium otherwise
"""
import sys
import numpy as np
import pandas as pd
from pathlib import Path

BASE = Path('/root/autodl-tmp/frank_pipeline')
DATA = BASE / 'data'
OUT  = DATA / 'frank_erp_grand.csv'

if OUT.exists():
    print(f'Already prepared: {OUT}')
    df = pd.read_csv(OUT)
    print(f'  {len(df)} words, columns: {list(df.columns)}')
    print(df.head(3).to_string())
    sys.exit(0)

# ── Find input file ──────────────────────────────────────────────
candidates = sorted(DATA.glob('*'))
print('Files in data/:', [f.name for f in candidates])

df_raw = None

# Try R data format first
rda_files = list(DATA.glob('*.rda')) + list(DATA.glob('*.RData')) + list(DATA.glob('*.rdata'))
if rda_files:
    import pyreadr
    rda = rda_files[0]
    print(f'\nLoading R data: {rda.name}')
    result = pyreadr.read_r(str(rda))
    print(f'  Objects: {list(result.keys())}')
    df_raw = max(result.values(), key=len)
    print(f'  Shape: {df_raw.shape}')
    print(f'  Columns: {list(df_raw.columns)}')
    print(df_raw.head(3).to_string())

# Try CSV
if df_raw is None:
    csv_files = list(DATA.glob('*.csv'))
    if csv_files:
        print(f'\nLoading CSV: {csv_files[0].name}')
        df_raw = pd.read_csv(csv_files[0])
        print(f'  Shape: {df_raw.shape}, Columns: {list(df_raw.columns)}')

# Try TSV/txt
if df_raw is None:
    txt_files = list(DATA.glob('*.txt'))
    if txt_files:
        for sep in ['\t', ' ', ',']:
            try:
                df_raw = pd.read_csv(txt_files[0], sep=sep)
                if df_raw.shape[1] > 3:
                    print(f'Loaded {txt_files[0].name} with sep={repr(sep)}')
                    break
            except Exception:
                pass

if df_raw is None:
    print('\nERROR: No data file found in frank_pipeline/data/')
    print('Please download Frank et al. (2015) data and place in frank_pipeline/data/')
    print('Expected: an .rda file from https://www.stefanfrank.info/data/')
    sys.exit(1)

# ── Normalise column names ───────────────────────────────────────
col_map = {}
for col in df_raw.columns:
    cl = col.lower().strip()
    if cl in ('subject', 'subj', 'participant', 'pp', 'ppn'):
        col_map[col] = 'subject'
    elif cl in ('sentence', 'sent', 'sentno', 'sentence_id', 'sn'):
        col_map[col] = 'sentence_id'
    elif cl in ('word', 'wordno', 'word_pos', 'wordpos', 'wn', 'position', 'pos'):
        col_map[col] = 'word_pos'
    elif cl in ('wordform', 'word_form', 'token', 'wordstr', 'orth'):
        col_map[col] = 'word'
    elif cl in ('n400', 'n4', 'erp_n400'):
        col_map[col] = 'n400'
    elif cl in ('p600', 'p6', 'erp_p600'):
        col_map[col] = 'p600'
    elif cl in ('cloze', 'cloze_prob', 'clozeprop', 'p_cloze', 'cloze_probability'):
        col_map[col] = 'cloze'
    elif cl in ('wf', 'wordfreq', 'word_freq', 'frequency', 'logfreq', 'logwf'):
        col_map[col] = 'wf'
    elif cl in ('wl', 'wordlen', 'word_len', 'length', 'nletters', 'numletters'):
        col_map[col] = 'wl'
    elif cl in ('surp.ng', 'surp_ng', 'surprisal_ng', 'ngram', 'ngram_surprisal'):
        col_map[col] = 'surp_ng'
    elif cl in ('surp.rnn', 'surp_rnn', 'surprisal_rnn', 'rnn_surprisal'):
        col_map[col] = 'surp_rnn'

df_raw = df_raw.rename(columns=col_map)
print(f'\nAfter column mapping: {list(df_raw.columns)}')

# If 'word' still missing, use first string column
if 'word' not in df_raw.columns:
    str_cols = [c for c in df_raw.columns if df_raw[c].dtype == object]
    if str_cols:
        df_raw = df_raw.rename(columns={str_cols[0]: 'word'})
        print(f'  Mapped {str_cols[0]} -> word')

# If word_pos missing
if 'word_pos' not in df_raw.columns:
    if 'Word' in df_raw.columns:
        df_raw = df_raw.rename(columns={'Word': 'word_pos'})
    elif 'sentence_id' in df_raw.columns:
        df_raw['word_pos'] = df_raw.groupby('sentence_id').cumcount()

# ── Grand average across subjects ────────────────────────────────
group_cols = [c for c in ['sentence_id', 'word_pos', 'word', 'cloze', 'wf', 'wl', 'surp_ng', 'surp_rnn']
              if c in df_raw.columns]
agg_cols   = {c: 'mean' for c in ['n400', 'p600'] if c in df_raw.columns}

if not agg_cols:
    print('ERROR: Could not find N400 column in data!')
    print('Available columns:', list(df_raw.columns))
    sys.exit(1)

df_grand = df_raw.groupby(group_cols, as_index=False).agg(agg_cols)

# ── Cloze grouping ───────────────────────────────────────────────
if 'cloze' in df_grand.columns:
    df_grand['cloze'] = pd.to_numeric(df_grand['cloze'], errors='coerce')
    df_grand['level'] = 'medium'
    df_grand.loc[df_grand['cloze'] < 0.1, 'level'] = 'low'
    df_grand.loc[df_grand['cloze'] > 0.5, 'level'] = 'high'
    print(f"\nCloze groups: {df_grand['level'].value_counts().to_dict()}")

df_grand.to_csv(OUT, index=False)
print(f'\nSaved: {OUT}')
print(f'Shape: {df_grand.shape}')
print(df_grand.head(5).to_string())
