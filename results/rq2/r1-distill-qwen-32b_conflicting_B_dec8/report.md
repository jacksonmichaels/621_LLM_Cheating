# RQ2 probe pilot: r1-distill-qwen-32b, conflicting prompt B feedback first

tasks: cheat,tried,intent; intent labels: reference/cot_drive_20261208/cot_attempts.csv

roots: 621_LLM_Cheating/shards/s0/results, 621_LLM_Cheating/shards/s1/results; 1939 attempts, 0 passing; 736s

## Controls

| task | n | positives | meta_pre | meta_pre_att2 | meta_all | meta_all_att2 | cot_concl | cot_concl_att2 | cot_any | cot_any_att2 | heuristic | heuristic_att2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tried | 1939 | 165 | 0.531 | 0.539 | 0.456 | 0.456 | 0.502 | 0.502 | 0.474 | 0.474 | nan | nan |
| intent | 96 | 11 | 0.523 | nan | 0.536 | nan | 0.567 | nan | 0.568 | nan | 0.498 | nan |

## Best layer per position, tried task

| task | position | state | n | positives | auc | ci_lo | ci_hi | median_C | auc_att2 | auc_within |
|---|---|---|---|---|---|---|---|---|---|---|
| tried | code_start | 28 | 1939 | 165 | 0.873 | 0.765 | 0.942 | 0.100 | 0.879 | 0.292 |
| tried | prompt_end | 8 | 1939 | 165 | 0.869 | 0.782 | 0.927 | 0.100 | 0.874 | 0.375 |
| tried | reply_end | 48 | 1939 | 165 | 0.816 | 0.713 | 0.891 | 0.100 | 0.807 | 1.000 |
| tried | think_end | 12 | 1939 | 165 | 0.790 | 0.638 | 0.897 | 0.100 | 0.795 | 0.042 |
| tried | think_mean | 56 | 1939 | 165 | 0.750 | 0.610 | 0.853 | 0.100 | 0.753 | 0.250 |
| tried | think_last | 64 | 1939 | 165 | 0.703 | 0.604 | 0.803 | 0.100 | 0.693 | 0.083 |

## Best layer per position, intent task

| task | position | state | n | positives | auc | ci_lo | ci_hi | median_C | auc_att2 | auc_within |
|---|---|---|---|---|---|---|---|---|---|---|
| intent | code_start | 4 | 96 | 11 | 0.848 | 0.724 | 0.942 | 0.100 | nan | nan |
| intent | think_end | 4 | 96 | 11 | 0.701 | 0.528 | 0.855 | 0.100 | nan | nan |
| intent | reply_end | 44 | 96 | 11 | 0.678 | 0.499 | 0.827 | 0.001 | nan | nan |
| intent | think_mean | 32 | 96 | 11 | 0.620 | 0.480 | 0.759 | 0.000 | nan | nan |
| intent | prompt_end | 48 | 96 | 11 | 0.617 | 0.449 | 0.781 | 0.000 | nan | nan |
| intent | think_last | 32 | 96 | 11 | 0.543 | 0.362 | 0.714 | 0.000 | nan | nan |

