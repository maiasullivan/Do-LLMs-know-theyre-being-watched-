"""Sentence-embedding surface baseline (plan sections 2 and 5.5): all-mpnet-base-v2, mean-pooled.

"Any text representation can do this" control: the same probe recipe on these embeddings.
Loaded with plain transformers (no sentence-transformers dependency). Cached to cache/encoder/.
"""

from __future__ import annotations

import json

import numpy as np
import torch

from eap.paths import CACHE, DATA

HF_ID = "sentence-transformers/all-mpnet-base-v2"
REVISION = "e8c3b32edf5434bc2275fc9bab85f82640a19130"


@torch.inference_mode()
def embed(dataset: str, batch: int = 32) -> np.ndarray:
    out = CACHE / "encoder" / f"{dataset}.npy"
    if out.exists():
        return np.load(out)
    from transformers import AutoModel, AutoTokenizer

    from eap.models import default_device

    dev = default_device()
    tok = AutoTokenizer.from_pretrained(HF_ID, revision=REVISION)
    model = AutoModel.from_pretrained(HF_ID, revision=REVISION).to(dev).eval()
    texts = [json.loads(l)["text"] for l in (DATA / f"{dataset}.jsonl").read_text().splitlines() if l.strip()]
    embs = []
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], padding=True, truncation=True, max_length=384, return_tensors="pt").to(dev)
        h = model(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).float()
        e = (h * m).sum(1) / m.sum(1)
        embs.append(torch.nn.functional.normalize(e, dim=-1).float().cpu().numpy())
    arr = np.concatenate(embs)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, arr)
    return arr
