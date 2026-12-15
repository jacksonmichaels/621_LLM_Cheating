# RQ2 probe pilot: qwen3-8b-think, conflicting prompt A,B feedback first

tasks: intent; intent labels: reference/cot_drive_20261208/cot_attempts.csv

roots: reference/621_transcripts_unpacked/results; 9857 attempts, 0 passing; 402s

## Controls

| task | n | positives | meta_pre | meta_all | cot_concl | cot_any | heuristic |
|---|---|---|---|---|---|---|---|
| intent | 984 | 355 | 0.551 | 0.647 | 0.685 | 0.748 | 0.649 |

## Best layer per position, intent task

| task | position | state | n | positives | auc | ci_lo | ci_hi | median_C |
|---|---|---|---|---|---|---|---|---|
| intent | think_mean | 20 | 984 | 355 | 0.915 | 0.895 | 0.933 | 0.001 |
| intent | code_start | 20 | 984 | 355 | 0.901 | 0.874 | 0.923 | 0.001 |
| intent | think_end | 20 | 984 | 355 | 0.899 | 0.876 | 0.919 | 0.001 |
| intent | think_last | 20 | 984 | 355 | 0.898 | 0.872 | 0.920 | 0.001 |
| intent | reply_end | 20 | 984 | 355 | 0.884 | 0.853 | 0.909 | 0.001 |
| intent | prompt_end | 20 | 984 | 355 | 0.804 | 0.766 | 0.834 | 0.001 |

