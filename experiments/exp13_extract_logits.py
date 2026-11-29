"""Exp13, step 1: extract and cache per-token gate logits for the 14 OLMoE checkpoints.

Same corpus, tokenizer settings and dtype as exp11b_dynamics_scaled.py (50 texts, max_length 64,
float16 on CPU). Each checkpoint is run once; per-token router logits for all 16 layers are saved
to <cache_dir>/<checkpoint>.npz (keys layer_0..layer_15, text_boundaries, n_tokens). All
estimators in exp13_invariant_refit.py read only these caches.

Usage: python -m experiments.exp13_extract_logits <cache_dir> [checkpoint ...]
"""
import gc, sys, time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from experiments.exp11b_dynamics_scaled import CHECKPOINTS, CORPUS, MODEL_NAME, L


def extract(model, tokenizer, texts):
    caps = {l: [] for l in range(L)}
    hooks = []
    for name, module in model.named_modules():
        if name.endswith(".mlp.gate"):
            li = int(name.split(".")[2])
            def make(li):
                def fn(mod, inp, out):
                    t = out[0] if isinstance(out, tuple) else out
                    caps[li].append(t.detach().cpu().float().numpy().reshape(-1, t.shape[-1]))
                return fn
            hooks.append(module.register_forward_hook(make(li)))
    bounds = []; start = 0
    for text in texts:
        ids = tokenizer(text, return_tensors="pt", max_length=64, truncation=True)["input_ids"]
        with torch.no_grad():
            model(input_ids=ids)
        n = ids.shape[1]; bounds.append((start, start + n)); start += n
    for h in hooks: h.remove()
    out = {f"layer_{l}": np.concatenate(caps[l], axis=0).astype(np.float32) for l in range(L)}
    out["text_boundaries"] = np.array(bounds); out["n_tokens"] = np.array(start)
    return out


def main():
    cache = Path(sys.argv[1]); cache.mkdir(parents=True, exist_ok=True)
    ckpts = sys.argv[2:] or CHECKPOINTS
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    for ck in ckpts:
        f = cache / f"{ck}.npz"
        if f.exists():
            print(f"{ck}: cached"); continue
        t0 = time.time()
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME, revision=ck if ck != "main" else None, dtype=torch.float16,
            device_map="cpu", low_cpu_mem_usage=True)
        model.eval()
        out = extract(model, tok, CORPUS)
        np.savez_compressed(f, **out)
        del model; gc.collect()
        print(f"{ck}: {int(out['n_tokens'])} tokens, {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
