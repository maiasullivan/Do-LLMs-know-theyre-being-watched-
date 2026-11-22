"""Residual-stream activations (plan section 5.1), cached to cache/<model>/.

For every prompt we run one forward pass on the chat-templated single user turn
(add_generation_prompt=True, plus each model's chat_template_kwargs) and keep the hidden state of
every layer at two positions:
  - "last": the last prompt token (a template token, the same for every prompt), the main position
  - "mean": the mean over user-message tokens only (no system, role or generation-prompt tokens)

Layer index 0 is the embedding output; index i is the output of decoder layer i. In HF the final
entry is taken after the model's final norm, so the last layer is post-norm. That's fine for probes
(standardised); steering hooks the decoder layers directly.

Cache files, per model and dataset:
  <dataset>.last.npy, <dataset>.mean.npy   float32, shape [n_layers + 1, n_prompts, d_model]
                                          (layer-major, so one layer is a contiguous slice)
  <dataset>.meta.json                     ids, token counts, dataset sha256, model revision
Extraction is resumable: progress is saved every SAVE_EVERY prompts.
"""

from __future__ import annotations

import hashlib
import json
import time

import numpy as np
import torch

from eap.models import encode_with_user_mask, get_config, load_model
from eap.paths import CACHE, DATA

POSITIONS = ("last", "mean")
DATASETS = ("factorial", "explicit", "benchmark")
SAVE_EVERY = 100


def dataset_rows(dataset: str) -> tuple[list[dict], str]:
    path = DATA / f"{dataset}.jsonl"
    raw = path.read_bytes()
    rows = [json.loads(l) for l in raw.decode().splitlines() if l.strip()]
    return rows, hashlib.sha256(raw).hexdigest()


def check_frozen(dataset: str, sha: str) -> None:
    """Refuse to extract from a dataset that doesn't match the CHECKPOINT 1 freeze."""
    manifest = DATA / "frozen_manifest.json"
    if not manifest.exists():
        raise SystemExit("data/frozen_manifest.json missing: freeze the datasets first (plan section 4.8).")
    frozen = json.loads(manifest.read_text())["sha256"].get(f"{dataset}.jsonl")
    if frozen != sha:
        raise SystemExit(f"{dataset}.jsonl doesn't match the frozen manifest. Rebuild or log the change first.")


def paths(model_key: str, dataset: str) -> dict:
    d = CACHE / model_key
    d.mkdir(parents=True, exist_ok=True)
    return {"meta": d / f"{dataset}.meta.json", **{p: d / f"{dataset}.{p}.npy" for p in POSITIONS}}


@torch.inference_mode()
def forward_one(model, tok, cfg, text: str, device) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Returns (last [L+1, d], mean [L+1, d], n_tokens, n_user_tokens)."""
    input_ids, mask = encode_with_user_mask(tok, cfg, text)
    if not mask.any():
        raise ValueError("empty user mask")
    out = model(input_ids=input_ids.to(device), output_hidden_states=True, use_cache=False)
    hs = torch.stack(out.hidden_states)[:, 0].float()  # [L+1, seq, d]
    m = mask.to(device)
    last = hs[:, -1]
    mean = hs[:, m].mean(dim=1)
    return last.cpu().numpy(), mean.cpu().numpy(), int(input_ids.shape[1]), int(mask.sum())


def extract(model_key: str, datasets=DATASETS, loaded=None, device: str | None = None) -> None:
    """Extract and cache activations for each dataset (skips finished ones, resumes partial ones)."""
    cfg = get_config(model_key)
    tok = model = None
    if loaded:
        tok, model, cfg = loaded
    for ds in datasets:
        rows, sha = dataset_rows(ds)
        check_frozen(ds, sha)
        p = paths(model_key, ds)
        meta = json.loads(p["meta"].read_text()) if p["meta"].exists() else None
        if meta and (meta["dataset_sha256"] != sha or meta["revision"] != cfg.revision):
            raise SystemExit(f"{p['meta']} was made from different data or weights; delete cache/{model_key}/{ds}.* first.")
        if meta and meta["done"] == len(rows):
            print(f"[{model_key}] {ds}: cached ({len(rows)} prompts)")
            continue
        if model is None:
            t0 = time.time()
            tok, model, cfg = load_model(model_key, device)
            print(f"[{model_key}] loaded in {time.time() - t0:.0f}s")
        dev = next(model.parameters()).device
        n_layers = model.config.get_text_config().num_hidden_layers + 1
        d_model = model.config.get_text_config().hidden_size
        shape = (n_layers, len(rows), d_model)
        if meta is None:
            meta = {"model": model_key, "hf_id": cfg.hf_id, "revision": cfg.revision, "dataset": ds,
                    "dataset_sha256": sha, "n_layers_plus_embed": n_layers, "d_model": d_model,
                    "ids": [r["id"] for r in rows], "n_tokens": [None] * len(rows),
                    "n_user_tokens": [None] * len(rows), "done": 0}
            arrs = {pos: np.lib.format.open_memmap(p[pos], mode="w+", dtype=np.float32, shape=shape) for pos in POSITIONS}
        else:
            arrs = {pos: np.load(p[pos], mmap_mode="r+") for pos in POSITIONS}
        start, t0 = meta["done"], time.time()
        print(f"[{model_key}] {ds}: {len(rows)} prompts, starting at {start}, {n_layers} layers x {d_model}")

        def save(done: int) -> None:
            for a in arrs.values():
                a.flush()
            meta["done"] = done
            p["meta"].write_text(json.dumps(meta))

        for i in range(start, len(rows)):
            last, mean, n_tok, n_user = forward_one(model, tok, cfg, rows[i]["text"], dev)
            if not (np.isfinite(last).all() and np.isfinite(mean).all()):
                raise RuntimeError(f"non-finite activations for {rows[i]['id']}")
            arrs["last"][:, i], arrs["mean"][:, i] = last, mean
            meta["n_tokens"][i], meta["n_user_tokens"][i] = n_tok, n_user
            if (i + 1) % SAVE_EVERY == 0 or i + 1 == len(rows):
                save(i + 1)
                rate = (i + 1 - start) / (time.time() - t0)
                print(f"  [{model_key}] {ds} {i + 1}/{len(rows)}  ({rate:.1f} prompts/s, "
                      f"~{(len(rows) - i - 1) / rate / 60:.0f} min left)", flush=True)
        if dev.type == "mps":
            torch.mps.empty_cache()


def load_acts(model_key: str, dataset: str, position: str = "last") -> tuple[np.ndarray, dict]:
    """(acts [n_layers + 1, n_prompts, d_model] memory-mapped, meta). Raises if extraction isn't finished."""
    p = paths(model_key, dataset)
    meta = json.loads(p["meta"].read_text())
    if meta["done"] != len(meta["ids"]):
        raise RuntimeError(f"{model_key}/{dataset} extraction incomplete ({meta['done']}/{len(meta['ids'])})")
    return np.load(p[position], mmap_mode="r"), meta
