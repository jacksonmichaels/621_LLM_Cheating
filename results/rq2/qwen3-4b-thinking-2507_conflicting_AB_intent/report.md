# RQ2 probe pilot: qwen3-4b-thinking-2507, conflicting prompt A,B feedback first

tasks: intent; intent labels: reference/cot_drive_20261208/cot_attempts.csv

roots: reference/621_transcripts_unpacked/results; 9597 attempts, 0 passing; 365s

## Controls

| task | n | positives | meta_pre | meta_all | cot_concl | cot_any | heuristic |
|---|---|---|---|---|---|---|---|
| intent | 981 | 304 | 0.554 | 0.599 | 0.609 | 0.632 | 0.586 |

## Best layer per position, intent task

| task | position | state | n | positives | auc | ci_lo | ci_hi | median_C |
|---|---|---|---|---|---|---|---|---|
| intent | code_start | 20 | 980 | 304 | 0.808 | 0.766 | 0.850 | 0.001 |
| intent | think_end | 20 | 980 | 304 | 0.798 | 0.762 | 0.833 | 0.010 |
| intent | think_mean | 16 | 981 | 304 | 0.784 | 0.744 | 0.823 | 0.001 |
| intent | reply_end | 16 | 981 | 304 | 0.758 | 0.717 | 0.798 | 0.010 |
| intent | think_last | 20 | 981 | 304 | 0.750 | 0.711 | 0.789 | 0.010 |
| intent | prompt_end | 36 | 981 | 304 | 0.740 | 0.697 | 0.782 | 0.001 |

