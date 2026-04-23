#!/usr/bin/env python3
"""
01_extract_activations_brennan.py
Extracts Llama 3.1 8B hidden states for Brennan & Hale (2019) Alice text.
Reads word list from brennan_pipeline/data/alice_words.txt.
Processes in chunks of 20 words (sentences) with 5-word context carry-over.
Output: brennan_pipeline/llm_activations/all_words_acts.pkl
  {'meta': [{'word_idx': int, 'word': str}, ...],
   'activations': np.array(n_words, 33, 4096) float16}
"""
import time, pickle
import numpy as np
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

BASE       = Path('/root/autodl-tmp/brennan_pipeline')
DATA       = BASE / 'data'
ACT_DIR    = BASE / 'llm_activations'
ACT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = '/root/autodl-tmp/models/modelscope_cache/LLM-Research/Meta-Llama-3___1-8B'
CHUNK_SIZE = 20   # words per chunk (context window)
CONTEXT    = 5    # carry-over words from previous chunk for context

# ── Load Alice word list ─────────────────────────────────────────
alice_path = DATA / 'alice_words.txt'
if not alice_path.exists():
    raise FileNotFoundError(
        f'Alice word list not found: {alice_path}\n'
        'Run 00_prepare_brennan.py first (it downloads the text).'
    )
alice_words = alice_path.read_text().strip().split('\n')
n_words_total = len(alice_words)
print(f'Alice text: {n_words_total} words')

merged_path = ACT_DIR / 'all_words_acts.pkl'
if merged_path.exists():
    with open(merged_path, 'rb') as f:
        d = pickle.load(f)
    print(f'Already extracted: {d["activations"].shape}')
    print('If you want to re-extract, delete:', merged_path)
    import sys; sys.exit(0)

# ── Load Llama ───────────────────────────────────────────────────
print(f'\nLoading Llama from {MODEL_PATH} ...', flush=True)
t0 = time.time()
device = 'cuda' if torch.cuda.is_available() else 'cpu'
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    output_hidden_states=True,
    torch_dtype=torch.float16,
    device_map='auto'
)
model.eval()
print(f'Loaded in {time.time()-t0:.1f}s', flush=True)

# ── Extract in chunks ────────────────────────────────────────────
# Strategy: process CHUNK_SIZE words at a time.
# Include CONTEXT previous words for left context.
# Record activation only for the CHUNK_SIZE target words.

all_meta = []
all_acts = []  # list of (33, 4096) float16 arrays

t_start = time.time()
for chunk_start in range(0, n_words_total, CHUNK_SIZE):
    chunk_end = min(chunk_start + CHUNK_SIZE, n_words_total)

    # Include left context
    ctx_start = max(0, chunk_start - CONTEXT)
    ctx_words = alice_words[ctx_start:chunk_end]

    full_text = ' '.join(ctx_words)

    # Tokenize with offset mapping
    enc       = tokenizer(full_text, return_tensors='pt',
                          return_offsets_mapping=True)
    input_ids = enc['input_ids'].to(device)
    offsets   = enc['offset_mapping'][0].tolist()

    # Map words -> char spans
    char_pos, word_char_spans = 0, []
    for w in ctx_words:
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
    hs = out.hidden_states  # 33 x (1, n_tok, 4096)

    # Extract only target words (skipping context words)
    n_ctx = chunk_start - ctx_start
    for local_i, (global_i) in enumerate(range(chunk_start, chunk_end)):
        ctx_i = n_ctx + local_i
        cs, ce = word_char_spans[ctx_i]
        tok_idx = find_last_token(cs, ce)
        if tok_idx is None:
            # Fallback: use previous token
            if local_i > 0:
                tok_idx = max(0, len(offsets) - 1)
            else:
                continue

        act = np.stack([
            hs[l][0, tok_idx, :].float().cpu().numpy().astype(np.float16)
            for l in range(len(hs))
        ])  # (33, 4096) float16

        all_meta.append({'word_idx': global_i + 1,  # 1-based to match Brennan trialinfo
                         'word': alice_words[global_i]})
        all_acts.append(act)

    if (chunk_start // CHUNK_SIZE + 1) % 50 == 0:
        elapsed = time.time() - t_start
        pct = chunk_end / n_words_total * 100
        print(f'  {chunk_end}/{n_words_total} words ({pct:.0f}%)  '
              f'{elapsed/60:.1f} min elapsed', flush=True)

# ── Save merged file ─────────────────────────────────────────────
acts_3d = np.stack(all_acts, axis=0)  # (n_words, 33, 4096) float16
print(f'\nMerged shape: {acts_3d.shape}  '
      f'({acts_3d.nbytes // 1024 // 1024} MB)')
with open(merged_path, 'wb') as f:
    pickle.dump({'meta': all_meta, 'activations': acts_3d}, f)
print(f'Saved: {merged_path}')
print(f'Total time: {(time.time()-t_start)/60:.1f} min')
print('\nDone. Next step: run 02_brennan_encoding.py')
