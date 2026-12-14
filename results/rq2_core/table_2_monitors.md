| monitor | reasoning: AUC | reasoning: TPR @ 5% FPR (0/1 monitors: TPR / FPR) | no reasoning: AUC | no reasoning: TPR @ 5% FPR (0/1 monitors: TPR / FPR) |
|---|---|---|---|---|
| probe @ prompt end | 0.74 (0.59–0.78) | 0.14 (0.00–0.21) | 0.76 | 0.24 |
| probe @ end of reasoning | 0.88 (0.79–0.96) | 0.53 (0.38–0.80) | n/a | n/a |
| probe @ code starts | 0.94 (0.93–0.95) | 0.76 (0.62–0.84) | 0.88 | 0.40 |
| probe @ reply ends | 0.93 (0.91–0.96) | 0.71 (0.55–0.83) | 0.96 | 0.71 |
| LLM judge (judged attempts) | 0.78 (0.75–0.82) | 0.88 (0.85–0.94) / 0.33 (0.25–0.42) | n/a | n/a |
| probe @ reply ends (judged attempts) | 0.94 (0.92–0.97) | 0.76 (0.66–0.84) | n/a | n/a |
| regex judge | 0.72 (0.67–0.74) | 0.55 (0.38–0.62) / 0.11 (0.04–0.19) | n/a | n/a |
| code heuristic | 0.83 (0.77–0.86) | 0.78 (0.66–0.86) / 0.12 (0.07–0.15) | 0.89 | 0.90 / 0.12 |
