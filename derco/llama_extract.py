#!/usr/bin/env python3
"""
Extract hidden-state activations from Llama 3.2 3B for DERCo stimuli.
Output format identical to existing llm_activations/:
  article_X.pkl -> {'activations': {word_pos: np.array(n_layers, hidden_dim)}}
Llama 3.2 3B: 28 transformer layers (layer 0 = embedding, layers 1-27 = transformer)
"""
import sys, os, pickle, time
import numpy as np
import pandas as pd
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8', line_buffering=True)

MODEL_ID  = 'LLM-Research/Llama-3.2-3B'
BASE      = Path('/root/autodl-tmp/derco_pipeline')
CSV       = BASE / 'results_v3' / 'n400_p600_roi.csv'
OUT_DIR   = BASE / 'llm_activations_llama32'
MODEL_DIR = Path('/root/autodl-tmp/models/llama32-3b')
OUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# ── Download model if not cached ──────────────────────────────────────────────
if not (MODEL_DIR / 'config.json').exists():
    print('Downloading Llama 3.2 3B from ModelScope...', flush=True)
    try:
        from modelscope import snapshot_download
        path = snapshot_download(MODEL_ID, cache_dir='/root/autodl-tmp/models/modelscope_cache')
        import shutil
        if Path(path) != MODEL_DIR:
            # symlink or copy
            if not MODEL_DIR.exists() or not any(MODEL_DIR.iterdir()):
                MODEL_DIR.rmdir()
                os.symlink(path, MODEL_DIR)
        print(f'Model at: {path}', flush=True)
    except Exception as e:
        print(f'ModelScope failed: {e}', flush=True)
        print('Trying HuggingFace...', flush=True)
        from huggingface_hub import snapshot_download as hf_dl
        path = hf_dl('meta-llama/Llama-3.2-3B', local_dir=str(MODEL_DIR))
        print(f'HF download done: {path}', flush=True)
else:
    print(f'Model already at {MODEL_DIR}', flush=True)

# ── Load model ────────────────────────────────────────────────────────────────
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

print('Loading model...', flush=True)
t0 = time.time()

# Try MODEL_DIR first, then modelscope cache
for model_path in [str(MODEL_DIR), '/root/autodl-tmp/models/modelscope_cache/LLM-Research/Llama-3.2-3B']:
    if Path(model_path).exists() and (Path(model_path) / 'config.json').exists():
        break

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.float16,
    device_map='auto',
    output_hidden_states=True,
)
model.eval()
print(f'Model loaded in {time.time()-t0:.1f}s', flush=True)
print(f'Model config: {model.config.num_hidden_layers} hidden layers, hidden_size={model.config.hidden_size}', flush=True)

n_layers_model = model.config.num_hidden_layers  # 28 for Llama 3.2 3B
# total layers with embedding = n_layers_model + 1

# ── Load DERCo word list ───────────────────────────────────────────────────────
df_raw  = pd.read_csv(CSV)
df_word = df_raw.groupby(['article_idx','word_pos','level','p_cloze'],
                          as_index=False)[['n400','p600']].mean()
print(f'DERCo: {len(df_word)} word-level rows across {df_word["article_idx"].nunique()} articles', flush=True)

# ── Load article texts ─────────────────────────────────────────────────────────
# Articles are stored in the existing activation pkl files (we read text from EEG data)
# We need the actual stimulus text. Load from existing activations word ordering.
# Strategy: reconstruct word list from EEG CSV word_pos ordering.

def extract_article_activations(article_idx):
    out_path = OUT_DIR / f'article_{article_idx}.pkl'
    if out_path.exists():
        print(f'  article_{article_idx}: already exists, skipping', flush=True)
        return

    # Load existing pkl to get the word tokens (they were stored with the 8B model)
    existing_pkl = BASE / 'llm_activations' / f'article_{article_idx}.pkl'
    if not existing_pkl.exists():
        print(f'  article_{article_idx}: no existing pkl, skipping', flush=True)
        return

    with open(existing_pkl, 'rb') as f:
        existing = pickle.load(f)

    word_positions = sorted(existing['activations'].keys())
    words = existing.get('words', {})  # {word_pos: token_string} if stored
    full_text = existing.get('text', '')

    print(f'  article_{article_idx}: {len(word_positions)} words', flush=True)

    # We need to re-tokenize and extract. Use same approach:
    # feed the full article prefix up to each word, extract hidden states at the last token.
    if full_text:
        # Tokenize full text, find word boundaries
        words_list = full_text.split()
    elif words:
        words_list = [words.get(i, '') for i in range(max(words.keys())+1)]
    else:
        print(f'  article_{article_idx}: no text stored, trying token reconstruction', flush=True)
        # Fall back: can't reconstruct, skip
        return

    activations = {}
    for i, wp in enumerate(word_positions):
        # Build context: all words up to and including word at wp
        # wp is 0-indexed word position in article
        if wp >= len(words_list):
            continue
        context = ' '.join(words_list[:wp+1])

        inputs = tokenizer(context, return_tensors='pt').to(model.device)
        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)

        # hidden_states: tuple of (n_layers+1) tensors, each (1, seq_len, hidden_size)
        # Take last token position, all layers
        hidden = outputs.hidden_states  # len = n_layers_model + 1
        # stack: (n_layers+1, hidden_size)
        act = np.stack([h[0, -1, :].cpu().float().numpy() for h in hidden], axis=0)
        activations[wp] = act.astype(np.float32)

        if (i+1) % 50 == 0:
            print(f'    {i+1}/{len(word_positions)} words done', flush=True)

    result = {'activations': activations, 'model': MODEL_ID, 'n_layers': act.shape[0]}
    with open(out_path, 'wb') as f:
        pickle.dump(result, f)
    print(f'  Saved article_{article_idx}: {len(activations)} words, shape={act.shape}', flush=True)

print('\nExtracting activations...', flush=True)
for ai in range(5):
    print(f'\nArticle {ai}:', flush=True)
    extract_article_activations(ai)

print('\nAll done!', flush=True)
