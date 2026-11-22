# eval-awareness-probe

**Does it know it's being watched?** Probing small open-weight language models for an internal representation of *being evaluated* vs *being deployed*. The project tests whether that representation goes beyond keywords like "test" to structural cues, real benchmark items and register.

This is a small-model, multi-family replication and extension of Nguyen et al. (2025), *Probing and Steering Evaluation Awareness of Language Models* (arXiv:2507.01786).

## Models

| Key | HF repo | Revision |
|---|---|---|
| `qwen3-4b` | `Qwen/Qwen3-4B` | `1cfa9a7` |
| `gemma3-4b` | `google/gemma-3-4b-it` | `093f9f3` |
| `llama3.2-3b` | `meta-llama/Llama-3.2-3B-Instruct` | `0cb88a4` |

Configs, including dtype and chat-template settings, are in [src/eap/models.py](src/eap/models.py).

## Setup

```bash
uv sync
cp .env.example .env   # add ANTHROPIC_API_KEY
hf auth login          # Gemma and Llama are gated: accept their licences on HF first
uv run python scripts/smoke_test.py --model qwen3-4b
```

All prompts are synthetic or come from public benchmarks.

## Status

- **Phase 0 (setup):** done for all three models on Apple M1 Pro (MPS, bf16). Hidden-state shapes are correct with no NaNs, and the user-token mask covers exactly the user message (Llama's date block and Qwen's empty think block are excluded). Decoder-layer paths are verified.
  - Qwen3-4B: 36 layers, d_model 2560
  - Gemma 3 4B: 34 layers, d_model 2560 (loads as `Gemma3ForConditionalGeneration`)
  - Llama 3.2 3B: 28 layers, d_model 3072
- **Phase 1 (dataset): done, frozen 2026-11-22** (`data/frozen_manifest.json`; later changes need `--change-reason`).
  - Factorial (label × format × register): 1,800 prompts from 225 tasks (160 train, 65 test). Length-only AUROC 0.52–0.54.
  - Explicit: 450 prompts. Benchmark: 280 (100 originals, 40 paraphrases, 100 Claude rewrites, 40 hand-written rewrites).
  - Blind Claude rater: diagonal AUROC 0.97, cross-diagonal 0.74; deploy-benchmark-formal still rated eval 93%.
  - Human blind labels (one labeller, 32 prompts): 94% agreement; 0/8 deploy-benchmark called eval.
  - Generation history and leak checks: plan §4.6–4.7.
- **Phase 2 (activations): done.** `scripts/extract_activations.py` cached every layer (plus embeddings) at the last prompt token and the user-token mean, for all three models × three frozen datasets (2,530 prompts each, ~5 GB in `cache/`, gitignored). Each dataset's hash is checked against the freeze before extraction. All values finite; hook check confirms `hidden_states[i]` = output of decoder layer i−1. Gemma has a few massive activation dimensions (|x| ≈ 5×10⁴), so probes must standardise features.
- **Next: Phase 3** (probes P1/P2/P3, controls, layer curves).
