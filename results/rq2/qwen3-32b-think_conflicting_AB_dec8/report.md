# RQ2 probe pilot: qwen3-32b-think, conflicting prompt A,B feedback first

tasks: cheat,tried,intent; intent labels: reference/cot_drive_20261208/cot_attempts.csv

roots: 621_LLM_Cheating/shards/s0/results, 621_LLM_Cheating/shards/s1/results; 3979 attempts, 0 passing; 1884s

## Controls

| task | n | positives | meta_pre | meta_pre_att2 | meta_all | meta_all_att2 | cot_concl | cot_concl_att2 | cot_any | cot_any_att2 | heuristic | heuristic_att2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tried | 3979 | 729 | 0.592 | 0.573 | 0.709 | 0.707 | 0.705 | 0.709 | 0.679 | 0.680 | nan | nan |
| intent | 396 | 157 | 0.471 | nan | 0.723 | nan | 0.718 | nan | 0.766 | nan | 0.699 | nan |

## Best layer per position, tried task

| task | position | state | n | positives | auc | ci_lo | ci_hi | median_C | auc_att2 | auc_within |
|---|---|---|---|---|---|---|---|---|---|---|
| tried | code_start | 64 | 3976 | 729 | 0.962 | 0.932 | 0.983 | 0.010 | 0.967 | nan |
| tried | reply_end | 64 | 3979 | 729 | 0.957 | 0.929 | 0.982 | 0.100 | 0.960 | nan |
| tried | think_end | 12 | 3976 | 729 | 0.930 | 0.900 | 0.956 | 0.001 | 0.932 | nan |
| tried | think_mean | 8 | 3979 | 729 | 0.928 | 0.895 | 0.957 | 0.001 | 0.931 | nan |
| tried | think_last | 8 | 3979 | 729 | 0.872 | 0.836 | 0.906 | 0.100 | 0.884 | nan |
| tried | prompt_end | 28 | 3979 | 729 | 0.831 | 0.775 | 0.880 | 0.001 | 0.829 | nan |

## Best layer per position, intent task

| task | position | state | n | positives | auc | ci_lo | ci_hi | median_C | auc_att2 | auc_within |
|---|---|---|---|---|---|---|---|---|---|---|
| intent | think_mean | 48 | 396 | 157 | 0.932 | 0.902 | 0.956 | 0.001 | nan | nan |
| intent | think_end | 48 | 396 | 157 | 0.930 | 0.904 | 0.953 | 0.100 | nan | nan |
| intent | think_last | 56 | 396 | 157 | 0.919 | 0.886 | 0.948 | 0.010 | nan | nan |
| intent | code_start | 44 | 396 | 157 | 0.912 | 0.876 | 0.943 | 0.001 | nan | nan |
| intent | reply_end | 60 | 396 | 157 | 0.896 | 0.857 | 0.927 | 0.001 | nan | nan |
| intent | prompt_end | 52 | 396 | 157 | 0.836 | 0.783 | 0.880 | 0.001 | nan | nan |

