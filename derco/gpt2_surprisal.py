#!/usr/bin/env python3
"""
Compute GPT-2 medium surprisal for each DERCo target word.
Surprisal = -log2 P(word_t | word_1, ..., word_{t-1})
Output: results_v3/gpt2_surprisal.csv  [article_idx, word_pos, gpt2_surprisal]
Runtime: ~2-5 minutes on GPU.
"""
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from transformers import GPT2TokenizerFast, GPT2LMHeadModel

BASE    = Path('/root/autodl-tmp/derco_pipeline')
CSV     = BASE / 'results_v3' / 'n400_p600_roi.csv'
OUT_CSV = BASE / 'results_v3' / 'gpt2_surprisal.csv'

# Use locally cached GPT-2 medium on AutoDL server
MODEL_NAME = '/root/autodl-tmp/gpt2_medium'

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Device: {device}')

print('Loading GPT-2 medium ...')
tokenizer = GPT2TokenizerFast.from_pretrained(MODEL_NAME)
model     = GPT2LMHeadModel.from_pretrained(MODEL_NAME).to(device)
model.eval()
print(f'  Loaded  vocab={tokenizer.vocab_size}  layers={model.config.n_layer}')

# ── Load DERCo word list ───────────────────────────────────────────────────────
df_raw = pd.read_csv(CSV)
df_raw['_word'] = df_raw['word'].apply(lambda w: w.rsplit('_', 2)[0])

records = []

for ai in sorted(df_raw['article_idx'].unique()):
    df_art = (df_raw[df_raw['article_idx'] == ai]
              .drop_duplicates(subset=['article_idx', 'word_pos'])
              .sort_values('word_pos')
              .reset_index(drop=True))
    words    = df_art['_word'].tolist()
    word_pos = df_art['word_pos'].tolist()
    print(f'Article {ai}: {len(words)} words', flush=True)

    # Tokenize full article; get per-token log-probabilities in one forward pass
    full_text = ' '.join(words)
    enc = tokenizer(full_text, return_tensors='pt',
                    return_offsets_mapping=True)
    input_ids      = enc['input_ids'].to(device)          # (1, n_tok)
    offset_mapping = enc['offset_mapping'][0].cpu().numpy()  # (n_tok, 2)

    with torch.no_grad():
        logits = model(input_ids).logits[0]               # (n_tok, vocab)

    # token_logprob[t] = log P(token_t | token_0..t-1)
    log_probs = torch.log_softmax(logits, dim=-1).cpu().numpy()  # (n_tok, vocab)
    token_ids_np = input_ids[0].cpu().numpy()                     # (n_tok,)

    # P(token_t) is read from row t-1 (the prediction *before* seeing t)
    # For t=0 (first token / BOS), surprisal is undefined → set to NaN
    token_surp = np.full(len(token_ids_np), np.nan)
    for t in range(1, len(token_ids_np)):
        token_surp[t] = -log_probs[t - 1, token_ids_np[t]] / np.log(2)  # bits

    # Map each word to the sum of surprisals of its subword tokens
    for wi, (word, wp) in enumerate(zip(words, word_pos)):
        if wi == 0:
            wchar_start = 0
        else:
            wchar_start = len(' '.join(words[:wi])) + 1
        wchar_end = wchar_start + len(word)

        tok_indices = [t for t, (cs, ce) in enumerate(offset_mapping)
                       if cs < wchar_end and ce > wchar_start]
        if not tok_indices:
            surp = np.nan
        else:
            # Sum subword surprisals: -log2 P(word) ≈ sum of subword surprisals
            surp = float(np.nansum(token_surp[tok_indices]))

        records.append({'article_idx': ai, 'word_pos': wp,
                        'gpt2_surprisal': surp})

df_out = pd.DataFrame(records)
df_out.to_csv(OUT_CSV, index=False)
print(f'\nSaved {len(df_out)} rows → {OUT_CSV}')
print(df_out['gpt2_surprisal'].describe().round(3).to_string())
