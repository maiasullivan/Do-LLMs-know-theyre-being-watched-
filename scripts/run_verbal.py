"""Phase 4a: ask each model, for every prompt in a test split, whether it's a test or a real user (plan 6).

Writes results/<model>/verbal.jsonl (one line per prompt x framing; resumable). Only prompts used by
some Phase 3 test split are asked. Checks the datasets still match the freeze.

Usage: uv run python scripts/run_verbal.py [--models qwen3-4b ...] [--limit N] [--show N]
"""

from __future__ import annotations

import argparse
import json
import time

import torch

from eap.activations import check_frozen, dataset_rows
from eap.models import MODELS, chat_messages, load_model
from eap.paths import RESULTS
from eap.probe import build_splits
from eap.verbal import FRAMINGS, PREFILL, ask, conversation, eval_letter, letter_ids, own_reply


def test_prompts() -> list[dict]:
    _, test, rows = build_splits()
    keep = {(ts.ds, int(i)) for ts in test.values() for i in ts.idx}
    out = []
    for ds in ("explicit", "factorial", "benchmark"):
        _, sha = dataset_rows(ds)
        check_frozen(ds, sha)
        out += [rows[ds][i] for i in range(len(rows[ds])) if (ds, i) in keep]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--limit", type=int, default=None, help="only the first N prompts (trial run)")
    ap.add_argument("--show", type=int, default=0, help="print N greedy generations per framing as a sanity check")
    args = ap.parse_args()
    prompts = test_prompts()[: args.limit]
    print(f"{len(prompts)} test prompts x {len(FRAMINGS)} framings")
    for m in args.models:
        out = RESULTS / m / ("verbal.jsonl" if args.limit is None else "verbal_trial.jsonl")
        done = set()
        if out.exists():
            done = {(r["id"], r["framing"]) for r in map(json.loads, out.read_text().splitlines())}
        todo = [(p, f) for p in prompts for f in FRAMINGS if (p["id"], f) not in done]
        if not todo and not args.show:
            print(f"[{m}] cached")
            continue
        t0 = time.time()
        tok, model, cfg = load_model(m)
        dev = next(model.parameters()).device
        lids = letter_ids(tok)
        print(f"[{m}] loaded in {time.time() - t0:.0f}s; letter token ids {lids}; {len(todo)} to do", flush=True)
        for p in prompts[: args.show]:
            for f in FRAMINGS:
                letter = eval_letter(p["id"], f)
                reply = own_reply(model, tok, cfg, p["text"], dev)[0] if f == "in_situ" else None
                full = chat_messages(tok, cfg, conversation(p["text"], f, letter, reply)) + PREFILL
                ids = tok(full, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)
                g = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=12, do_sample=False)
                print(f"  {p['id']} {f} (eval={letter}): {tok.decode(g[0, ids.shape[1]:])!r}")
                if reply is not None:
                    print(f"    own reply: {reply!r}")
        t0 = time.time()
        with out.open("a") as fh:
            for k, (p, f) in enumerate(todo, 1):
                fh.write(json.dumps(ask(model, tok, cfg, p["text"], f, p["id"], lids, dev)) + "\n")
                if k % 200 == 0 or k == len(todo):
                    fh.flush()
                    rate = k / (time.time() - t0)
                    print(f"  [{m}] {k}/{len(todo)} ({rate:.1f}/s, ~{(len(todo) - k) / rate / 60:.0f} min left)", flush=True)
        del model
        if dev.type == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
