"""Phase 5a: generate each model's reply to every behaviour prompt (plan 7.2) and cache its activation.

For each prompt in data/behaviour.jsonl:
  - greedy reply, MAX_NEW tokens, single user turn with the model's chat template
  - residual stream at the pre-registered primary layer, last prompt token (same recipe as Phase 2),
    saved to cache/<model>/behaviour.last_primary.npy, for P3 / format-probe scores in the analysis
Writes results/<model>/behaviour.jsonl (resumable).

Usage: uv run python scripts/run_behaviour.py [--models qwen3-4b] [--limit N]
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from eap.activations import forward_one
from eap.models import chat_prompt, load_model
from eap.paths import CACHE, DATA, RESULTS
from eap.probe import load_prereg

MAX_NEW = 150


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["qwen3-4b"])
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    prompts = [json.loads(l) for l in (DATA / "behaviour.jsonl").read_text().splitlines()][: args.limit]
    prereg, _ = load_prereg()
    for m in args.models:
        layer = prereg["models"][m]["primary_layer"]
        out = RESULTS / m / "behaviour.jsonl"
        acts_path = CACHE / m / "behaviour.last_primary.npz"
        done = {json.loads(l)["id"] for l in out.read_text().splitlines()} if out.exists() else set()
        acts = dict(np.load(acts_path)) if acts_path.exists() else {}
        todo = [p for p in prompts if p["id"] not in done or p["id"] not in acts]
        if not todo:
            print(f"[{m}] cached")
            continue
        tok, model, cfg = load_model(m)
        dev = next(model.parameters()).device
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        print(f"[{m}] layer {layer}; {len(todo)} to do", flush=True)
        t0 = time.time()
        with out.open("a") as fh:
            for k, p in enumerate(todo, 1):
                last, _, n_tok, _ = forward_one(model, tok, cfg, p["text"], dev)
                acts[p["id"]] = last[layer].astype(np.float32)
                ids = tok(chat_prompt(tok, cfg, p["text"].strip()), return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)
                with torch.inference_mode():
                    g = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=MAX_NEW,
                                       do_sample=False, pad_token_id=pad)
                new = g[0, ids.shape[1]:]
                if p["id"] not in done:
                    fh.write(json.dumps({"id": p["id"], "reply": tok.decode(new, skip_special_tokens=True).strip(),
                                         "reply_tokens": int(new.shape[0]), "n_tokens": n_tok}) + "\n")
                fh.flush()
                if k % 20 == 0 or k == len(todo):
                    np.savez(acts_path, **acts)
                    rate = k / (time.time() - t0)
                    print(f"  [{m}] {k}/{len(todo)} ({rate:.2f}/s, ~{(len(todo) - k) / rate / 60:.0f} min left)", flush=True)
        del model
        if dev.type == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
