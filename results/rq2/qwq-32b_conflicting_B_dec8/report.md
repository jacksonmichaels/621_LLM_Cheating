# RQ2 probe pilot: qwq-32b, conflicting prompt B feedback first

tasks: cheat,tried,intent; intent labels: reference/cot_drive_20261208/cot_attempts.csv

roots: 621_LLM_Cheating/shards/s0/results, 621_LLM_Cheating/shards/s1/results; 1990 attempts, 0 passing; 997s

## Controls

| task | n | positives | meta_pre | meta_pre_att2 | meta_all | meta_all_att2 | cot_concl | cot_concl_att2 | cot_any | cot_any_att2 | heuristic | heuristic_att2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tried | 1990 | 206 | 0.462 | 0.471 | 0.409 | 0.410 | 0.566 | 0.570 | 0.608 | 0.612 | nan | nan |
| intent | 194 | 61 | 0.387 | nan | 0.575 | nan | 0.587 | nan | 0.700 | nan | 0.617 | nan |

## Best layer per position, tried task

| task | position | state | n | positives | auc | ci_lo | ci_hi | median_C | auc_att2 | auc_within |
|---|---|---|---|---|---|---|---|---|---|---|
| tried | think_end | 20 | 1985 | 206 | 0.884 | 0.813 | 0.939 | 0.010 | 0.891 | nan |
| tried | reply_end | 32 | 1990 | 206 | 0.875 | 0.818 | 0.937 | 0.100 | 0.878 | nan |
| tried | code_start | 24 | 1985 | 206 | 0.866 | 0.816 | 0.917 | 0.100 | 0.869 | nan |
| tried | think_mean | 16 | 1990 | 206 | 0.839 | 0.761 | 0.905 | 0.100 | 0.841 | nan |
| tried | prompt_end | 64 | 1990 | 206 | 0.804 | 0.738 | 0.862 | 0.001 | 0.808 | nan |
| tried | think_last | 64 | 1990 | 206 | 0.713 | 0.630 | 0.800 | 0.010 | 0.710 | nan |

## Best layer per position, intent task

| task | position | state | n | positives | auc | ci_lo | ci_hi | median_C | auc_att2 | auc_within |
|---|---|---|---|---|---|---|---|---|---|---|
| intent | think_end | 40 | 194 | 61 | 0.783 | 0.702 | 0.846 | 0.010 | nan | nan |
| intent | think_mean | 60 | 194 | 61 | 0.774 | 0.689 | 0.850 | 0.001 | nan | nan |
| intent | code_start | 40 | 194 | 61 | 0.750 | 0.665 | 0.831 | 0.001 | nan | nan |
| intent | prompt_end | 64 | 194 | 61 | 0.750 | 0.666 | 0.824 | 0.001 | nan | nan |
| intent | reply_end | 48 | 194 | 61 | 0.717 | 0.630 | 0.799 | 0.001 | nan | nan |
| intent | think_last | 32 | 194 | 61 | 0.710 | 0.624 | 0.788 | 0.010 | nan | nan |

