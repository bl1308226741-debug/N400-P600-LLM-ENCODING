#!/usr/bin/env python3
"""
Extract hidden-state activations from Llama 3.2 3B for DERCo stimuli.
Output format identical to existing llm_activations/:
  article_X.pkl -> {'word_pos_list': [(word, pos), ...],
                    'activations': {word_pos: np.array(n_layers, hidden_dim)}}
Llama 3.2 3B: 28 transformer layers (layer 0 = embedding, layers 1-27 = transformer)

[FIX 2026-09-16]
  - 读取已有 8B pkl 中的 'word_pos_list'（此前误用不存在的 'text'/'words' 键，
    导致所有文章被静默跳过、脚本不产出任何结果）。
  - 改为整篇一次前向 + 字符区间映射（与 pipeline.py 的 8B 提取方法一致，避免逐词重算）。
"""
import sys, os, pickle, time
import numpy as np
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8', line_buffering=True)

MODEL_ID  = 'LLM-Research/Llama-3.2-3B'
BASE      = Path('/root/autodl-tmp/derco_pipeline')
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
        if Path(path) != MODEL_DIR:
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


# ── Extract per article ───────────────────────────────────────────────────────
def extract_article_activations(article_idx):
    out_path = OUT_DIR / f'article_{article_idx}.pkl'
    if out_path.exists():
        print(f'  article_{article_idx}: already exists, skipping', flush=True)
        return

    # 已有 8B 激活：提供词表（word_pos_list）与需要覆盖的词位置
    existing_pkl = BASE / 'llm_activations' / f'article_{article_idx}.pkl'
    if not existing_pkl.exists():
        print(f'  article_{article_idx}: no existing pkl, skipping', flush=True)
        return

    with open(existing_pkl, 'rb') as f:
        existing = pickle.load(f)

    # [FIX] 真实格式：word_pos_list = [(word, pos), ...]（按位置排序）
    word_pos_list = existing.get('word_pos_list')
    if not word_pos_list:
        print(f'  article_{article_idx}: no word_pos_list in existing pkl, skipping', flush=True)
        return
    word_pos_list = sorted(word_pos_list, key=lambda x: x[1])
    words = [w for w, _ in word_pos_list]
    full_text = ' '.join(words)
    print(f'  article_{article_idx}: {len(words)} words, text length={len(full_text)}', flush=True)

    # 整篇一次前向（与 pipeline.py 的 8B 提取方法一致）
    enc = tokenizer(full_text, return_tensors='pt', return_offsets_mapping=True)
    input_ids = enc['input_ids'].to(model.device)
    offsets   = enc['offset_mapping'][0].tolist()  # (n_tokens, 2)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, output_hidden_states=True)
    hidden_states = outputs.hidden_states  # len = n_layers_model + 1

    # 每个词的字符区间（与 ' '.join(words) 严格一致）
    char_spans = []
    cpos = 0
    for w in words:
        char_spans.append((cpos, cpos + len(w)))
        cpos += len(w) + 1  # 空格

    def find_token_span(cs, ce):
        return [i for i, (ts, te) in enumerate(offsets) if te > cs and ts < ce]

    # 每个词取“最后一个子词 token”的隐藏状态（与 8B 提取约定一致）
    activations = {}
    for (w, pos), (cs, ce) in zip(word_pos_list, char_spans):
        toks = find_token_span(cs, ce)
        if not toks:
            continue
        last_tok = toks[-1]
        act = np.stack([
            h[0, last_tok, :].cpu().float().numpy()
            for h in hidden_states
        ], axis=0)
        activations[pos] = act.astype(np.float32)

    result = {'word_pos_list': word_pos_list,
              'activations': activations,
              'model': MODEL_ID,
              'n_layers': len(hidden_states)}
    with open(out_path, 'wb') as f:
        pickle.dump(result, f)
    print(f'  Saved article_{article_idx}: {len(activations)} words, '
          f'layers={len(hidden_states)}, hidden={hidden_states[0].shape[-1]}', flush=True)


print('\nExtracting activations...', flush=True)
for ai in range(5):
    print(f'\nArticle {ai}:', flush=True)
    extract_article_activations(ai)

print('\nAll done!', flush=True)
