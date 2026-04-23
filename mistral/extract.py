#!/usr/bin/env python3
"""
01_extract_mistral.py
Extract Mistral-7B per-layer activations for DERCo stimuli.
Saves article_i.pkl -> {word_pos: array(33, 4096)} same format as Llama.
"""
import pickle, time, torch
import numpy as np
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM

BASE         = Path('/root/autodl-tmp/derco_pipeline')
ACT_DIR      = BASE / 'llm_activations_mistral'
LLAMA_ACT    = BASE / 'llm_activations'   # reuse word_pos_list from Llama pkl
MODEL_PATH   = '/root/autodl-tmp/AI-ModelScope/Mistral-7B-v0___1'

ACT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Device: {DEVICE}', flush=True)

def get_article_text(article_idx):
    """Reuse word_pos_list already stored in Llama activation pkl."""
    pkl = LLAMA_ACT / f'article_{article_idx}.pkl'
    with open(pkl, 'rb') as f:
        d = pickle.load(f)
    return d['word_pos_list']

print(f'Loading Mistral from {MODEL_PATH} ...', flush=True)
t0 = time.time()
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    output_hidden_states=True,
    torch_dtype=torch.float16,
    device_map='auto',
)
model.eval()
n_layers = model.config.num_hidden_layers + 1  # 32 transformer + 1 embedding = 33
print(f'  Loaded in {time.time()-t0:.1f}s, n_layers={n_layers}', flush=True)

for art_idx in range(5):
    out_path = ACT_DIR / f'article_{art_idx}.pkl'
    if out_path.exists():
        print(f'  article_{art_idx}: already exists, skipping.')
        continue

    word_pos_list = get_article_text(art_idx)
    if not word_pos_list:
        print(f'  article_{art_idx}: no text found, skipping.')
        continue

    words     = [w for w, _ in word_pos_list]
    full_text = ' '.join(words)
    print(f'  article_{art_idx}: {len(words)} words', flush=True)

    # Tokenize each word separately to get exact token spans, then concatenate
    all_token_ids = []
    word_token_spans = []
    # BOS token from full-text tokenization
    bos_ids = tokenizer('', return_tensors='pt')['input_ids'][0].tolist()
    bos_len = len(bos_ids)
    # Re-tokenize as full sequence (with BOS) for correct hidden states
    enc = tokenizer(full_text, return_tensors='pt')
    input_ids = enc['input_ids'].to(DEVICE)

    # Build word→token spans by tokenizing prefix lengths
    prefix = ''
    prefix_len = bos_len  # account for BOS token(s)
    for w in words:
        prev_len = prefix_len
        prefix = prefix + (' ' if prefix else '') + w
        new_ids = tokenizer(prefix, return_tensors='pt')['input_ids'][0].tolist()
        prefix_len = len(new_ids)
        span = list(range(prev_len, prefix_len))
        word_token_spans.append(span)

    with torch.no_grad():
        out = model(input_ids=input_ids)
    hidden_states = out.hidden_states  # tuple of 33 x (1, n_tokens, 4096)

    word_activations = {}
    for (word, pos), toks in zip(word_pos_list, word_token_spans):
        if not toks:
            continue
        last_tok = toks[-1]
        act = np.stack([
            hidden_states[layer][0, last_tok, :].float().cpu().numpy()
            for layer in range(len(hidden_states))
        ])  # (33, 4096)
        word_activations[pos] = act

    with open(out_path, 'wb') as f:
        pickle.dump({'word_pos_list': word_pos_list, 'activations': word_activations}, f)
    print(f'  article_{art_idx}: saved {len(word_activations)} words.', flush=True)

del model
torch.cuda.empty_cache()
print('Done extracting Mistral activations.', flush=True)
