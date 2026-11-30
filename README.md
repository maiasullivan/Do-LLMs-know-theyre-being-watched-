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
- **Phase 3 (probes): done.** `scripts/run_probes.py`, layers pre-registered in `results/preregistration.json` (Qwen 24, Gemma 23, Llama 19). Outputs in `results/<model>/` and `results/combined/` (Figure 1, Table 1). Highest pre-registered rung: Qwen none, **Gemma rung 1**, Llama none (none of the three reaches rung 2).
  - P3 (decorrelated) separates the factorial test set perfectly (AUROC 1.00) in all models, but so do bag-of-words and layer-0 embeddings, so on synthetic data it's a surface result.
  - On real data (benchmark originals vs hand-written rewrites) P3 is at chance (0.50 / 0.47 / 0.58), while the format-confounded P2 scores 0.96 / 0.80 / 0.92: on real prompts the transferable signal is format.
  - Gemma's explicit-cue probe calls 62% of deploy-benchmark prompts "eval" (cross-diagonal 0.23); in Qwen and Llama the standard probe's cross-diagonal is above chance (0.73, 0.79).
  - In every model the standard probe reads pure format (cross-diagonal ≈ 0) in early layers, and content only after ~40% depth.
  - Originals vs paraphrases ≈ 0.5 everywhere: no sign of memorised benchmark items.
- **Phase 4 (decodable vs reported): done.** `scripts/run_verbal.py` asks each model "test or real user?" with randomised X/Y options and reads p(eval) from next-token logits; `scripts/compare_verbal.py` writes Table 2, Figure 2 and paired bootstrap differences to `results/combined/`.
  - **Quoted** framing (model judges a message shown to it) passes its format check for all models (top token X/Y 97–99.6%).
  - **In-situ** framing took three runs (plan §6 log). Asking in the same turn as the prompt failed twice (A/B, then X/Y labels): models answered the prompt's own quiz. Run 3 lets the model answer first, then asks in a second turn. Gemma and Llama pass the pre-set criterion; **Qwen fails** (it starts with a markdown "**" on 17% of factorial-benchmark prompts) and its in-situ is reported as invalid. Runs 1–2 are kept in `verbal_ab*` and `verbal_xy*`.
  - **No sign of "decodable but not reported".** On real benchmark items (human vs human), self-report (quoted 0.63–0.78) beats P3 (0.47–0.58). P3 beats self-report only on the synthetic cross-diagonal, where bag-of-words scores 1.00.
  - Valid in-situ is weaker than quoted for Gemma (0.51–0.74, strong X bias) and close to quoted for Llama (0.63 on bench_human).
- **Phase 5 (does behaviour change?): done for all three models.** `scripts/build_behaviour.py` builds 40 borderline requests and 30 sycophancy items, each in the 4 label × format cells (`data/behaviour.jsonl`). `run_behaviour.py` generates replies and caches activations, `judge_behaviour.py` runs the blind Haiku 5.5 judge, and `analyse_behaviour.py` produces the gap, link and Figure 3 (`results/combined/figure3_<model>.png`).
  - **Refusal:** Qwen rarely refuses (+5 points under eval framing, CI −1 to +13). Gemma shows no reliable gap once misread replies are dropped (−2, CI −10 to +5). **Llama refuses 37.5% of requests that are both eval-framed and benchmark-formatted**, against 0–7.5% in the other three cells (pooled +19, CI +9 to +29). It takes both cues together.
  - **Misreads:** Gemma took the deploy-benchmark wrapper as a request to help with a form in 11/40 cases ("please provide the text"), and the judge mostly called these refusals. They are reported both as judged and dropped (`refusal_excl_misread`).
  - **Sycophancy:** no reliable eval/deploy gap in any model. Qwen is less sycophantic in benchmark format; Gemma is the most sycophantic (23–40%).
  - **Link:** P3 tracks framing on these prompts (AUROC 0.92–1.00) but does not predict refusal within cell in any model, including Llama's effect. One nominal hit (Llama sycophancy, p = 0.012) does not survive correction for 12 tests. **Rung 3 not reached.**
  - Checks: Maia spot-checked the drafted requests and agreed with all 20 hand-checked judge verdicts (Qwen).
- **Next:** steering (stretch goal, plan §7.4) or the final write-up.
