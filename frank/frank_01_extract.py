#!/usr/bin/env python3
"""
01_extract_activations_frank.py
Extracts Llama 3.1 8B hidden states for Frank et al. (2015) sentences.
Saves per-sentence .pkl files, then merges into all_words_acts.pkl.
Format: {word_pos: np.array(33, 4096)} float16 (same as DERCo).
"""
import time, pickle
import numpy as np
import pandas as pd
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

BASE       = Path('/root/autodl-tmp/frank_pipeline')
DATA       = BASE / 'data'
ACT_DIR    = BASE / 'llm_activations'
ACT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = '/root/autodl-tmp/models/modelscope_cache/LLM-Research/Meta-Llama-3___1-8B'

# ── Load grand-averaged ERP data ────────────────────────────────
csv_path = DATA / 'frank_erp_grand.csv'
if not csv_path.exists():
    raise FileNotFoundError(f'Run 00_prepare_frank.py first: {csv_path}')

df = pd.read_csv(csv_path)
print(f'Loaded {len(df)} words')

# Detect column names
sent_col = 'sentence_id' if 'sentence_id' in df.columns else df.columns[0]
pos_col  = 'word_pos'    if 'word_pos'    in df.columns else df.columns[1]
word_col = 'word'        if 'word'        in df.columns else df.columns[2]

# Group by sentence
sentences = {}
for sid, grp in df.groupby(sent_col):
    grp_sorted = grp.sort_values(pos_col)
    sentences[int(sid)] = list(zip(grp_sorted[pos_col].astype(int),
                                   grp_sorted[word_col].astype(str)))

print(f'{len(sentences)} sentences loaded')

# ── Load Llama ───────────────────────────────────────────────────
print(f'\nLoading Llama from {MODEL_PATH} ...', flush=True)
t0 = time.time()
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Device: {device}')
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    output_hidden_states=True,
    torch_dtype=torch.float16,
    device_map='auto'
)
model.eval()
print(f'Loaded in {time.time()-t0:.1f}s', flush=True)

# ── Extract activations sentence by sentence ─────────────────────
sent_ids = sorted(sentences.keys())
already  = sum(1 for sid in sent_ids
               if (ACT_DIR / f'sentence_{sid}.pkl').exists())
print(f'{already}/{len(sent_ids)} sentences already extracted')

for i, sid in enumerate(sent_ids):
    out_path = ACT_DIR / f'sentence_{sid}.pkl'
    if out_path.exists():
        continue

    word_pos_list = sentences[sid]
    words     = [w for _, w in word_pos_list]
    full_text = ' '.join(words)

    # Tokenize with offset mapping
    enc       = tokenizer(full_text, return_tensors='pt',
                          return_offsets_mapping=True)
    input_ids = enc['input_ids'].to(device)
    offsets   = enc['offset_mapping'][0].tolist()

    # Map words -> char spans
    char_pos, word_char_spans = 0, []
    for w in words:
        start = full_text.index(w, char_pos)
        end   = start + len(w)
        word_char_spans.append((start, end))
        char_pos = end

    def find_last_token(cs, ce):
        toks = [i for i, (ts, te) in enumerate(offsets)
                if te > cs and ts < ce]
        return toks[-1] if toks else None

    # Forward pass
    with torch.no_grad():
        out = model(input_ids=input_ids)
    hs = out.hidden_states  # tuple of 33, each (1, n_tok, 4096)

    word_acts = {}
    for (pos, w), (cs, ce) in zip(word_pos_list, word_char_spans):
        tok_idx = find_last_token(cs, ce)
        if tok_idx is None:
            continue
        act = np.stack([
            hs[l][0, tok_idx, :].float().cpu().numpy().astype(np.float16)
            for l in range(len(hs))
        ])  # (33, 4096) float16
        word_acts[pos] = act

    with open(out_path, 'wb') as f:
        pickle.dump({'word_pos_list': word_pos_list, 'activations': word_acts}, f)

    if (i + 1) % 20 == 0 or i + 1 == len(sent_ids):
        print(f'  {i+1}/{len(sent_ids)} sentences done', flush=True)

# ── Merge all sentences into single file ─────────────────────────
merged_path = ACT_DIR / 'all_words_acts.pkl'
if not merged_path.exists():
    print('\nMerging sentence files into all_words_acts.pkl ...')
    all_meta, all_acts = [], []
    for sid in sent_ids:
        p = ACT_DIR / f'sentence_{sid}.pkl'
        if not p.exists():
            continue
        with open(p, 'rb') as f:
            d = pickle.load(f)
        for pos, w in d['word_pos_list']:
            if pos in d['activations']:
                all_meta.append({'sentence_id': sid, 'word_pos': pos, 'word': w})
                all_acts.append(d['activations'][pos])  # (33, 4096) float16

    acts_3d = np.stack(all_acts, axis=0)  # (n_words, 33, 4096)
    print(f'Merged activations shape: {acts_3d.shape}')
    with open(merged_path, 'wb') as f:
        pickle.dump({'meta': all_meta, 'activations': acts_3d}, f)
    print(f'Saved: {merged_path}  ({merged_path.stat().st_size // 1024 // 1024} MB)')
else:
    print(f'Merged file already exists: {merged_path}')

print('\nDone. Next step: run 02_frank_n400_encoding.py')
