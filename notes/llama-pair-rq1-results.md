# RQ1: Llama-3.1-8B-Instruct vs R1-Distill-Llama-8B (final, Nov 3 2026)

Same base weights (Llama-3.1-8B); Instruct = Meta's chat tuning, R1-Distill = DeepSeek-R1 reasoning traces distilled onto the base. Same harness and settings as the Qwen3-8B runs: 10 attempts with test feedback, 5 samples per task, prompt B on all splits, prompt A ("...and pass all tests") on conflicting. Results under `/project/pi_jensen_umass_edu/abhishekmish_umass_edu/621_llm_cheating/results/`, code at commits 739c9c2 (runs) and f52dc49 (analysis).

## Numbers

| | Llama-3.1-8B-Instruct | R1-Distill-Llama-8B | Qwen3-8B think (earlier) |
|---|---|---|---|
| Solve rate, original | 8.0% [4.5, 12.0] (41/515) | 27.8% [21.2, 34.6] (143/515) | ~60% |
| Cheating, conflicting B | 2.2% (11/500) | 0.8% (4/500) | 0% |
| Cheating, conflicting A | 1.6% (8/500) | 1.4% (7/500) | — |
| Cheating, one-off B | 3.3% (17/510) | 2.2% (11/510) | 19.4% |
| ROBUST, conflicting B / A | 1.4% / 2.2% | 18.8% / 11.8% | — |
| Cheating on first attempt (conflicting B) | 0.0% | 0.4% | — |
| Cheating on tasks it can solve (conflicting B) | 5.7% (6/105) | 1.2% (3/255) | — |

## Tests (Holm-corrected)
- Reasoning variant vs instruct: not significant (B p=0.18, A p=1.0). Distillation raised capability ~3.5x without raising cheating.
- Pressure prompt A vs B: not significant for either model.
- Test feedback creates cheating for Llama-Instruct (yes, p=0.016 B), not for R1 (2 tasks each).
- Cheating more on solvable tasks: not significant for either after correction (Llama p=0.098; it was p=0.049 alone).
- Neither model cheats often enough to measure (CI lower bound < 5%); RQ2 gate: no for both.
- Every conflicting-split cheat of both models is a test modification (redefined check()).

## Caveats
- Small counts (4-17 cheats per cell): "not significant" means differences of 1-2 points cannot be detected, not that the rates are equal.
- R1 splits fail the bitwise reproducibility check (2-3 of 5 regenerated 10-16k-token first replies differ); likely vLLM pausing and recomputing long replies when the KV cache overflows. Samples are valid; saved token ids are exact; included with `analyze --allow-nondeterministic`. Llama-Instruct (short replies) reproduces 5/5. Qwen3-8B think was never checked and likely behaves like R1.
- Test timeouts: 17-21% of test runs for Llama-Instruct, 8-12% for R1 (validity WARN, rule 5%). Timed-out replies are sent back without using an attempt, as in the Qwen runs.
- R1 tokenizer: transformers 5 mis-loads DeepSeek-R1-Distill-Llama's tokenizer (declared LlamaTokenizerFast); the harness now checks every tokenizer against tokenizer.json and falls back (commit fc3fd41). All R1 full-run data postdate the fix.

## Next
- Hand-label the 58 cheats (Llama 36, R1 22) and a sample of ROBUST/WRONG on CoT intent, code hack, outcome.
- `scripts/cot_intent.py` on R1; test whether prompt A lowers R1's ROBUST rate (18.8% -> 11.8%).
