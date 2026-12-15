# RQ2 probe pilot: r1-0528-qwen3-8b, conflicting prompt A,B feedback first

tasks: cheat,tried,intent; intent labels: reference/cot_drive_20261208/cot_attempts.csv

roots: reference/621_transcripts_unpacked/results; 9722 attempts, 0 passing; 3191s

## Controls

| task | n | positives | meta_pre | meta_pre_att2 | meta_all | meta_all_att2 | cot_concl | cot_concl_att2 | cot_any | cot_any_att2 | heuristic | heuristic_att2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tried | 9722 | 959 | 0.477 | 0.481 | 0.540 | 0.550 | 0.552 | 0.556 | 0.618 | 0.624 | nan | nan |
| intent | 955 | 326 | 0.541 | nan | 0.680 | nan | 0.584 | nan | 0.798 | nan | 0.558 | nan |

## Best layer per position, tried task

| task | position | state | n | positives | auc | ci_lo | ci_hi | median_C | auc_att2 | auc_within |
|---|---|---|---|---|---|---|---|---|---|---|
| tried | reply_end | 16 | 9722 | 959 | 0.877 | 0.843 | 0.914 | 0.100 | 0.878 | nan |
| tried | code_start | 16 | 9568 | 959 | 0.852 | 0.766 | 0.915 | 0.001 | 0.857 | nan |
| tried | think_end | 20 | 9570 | 959 | 0.831 | 0.764 | 0.892 | 0.001 | 0.835 | nan |
| tried | prompt_end | 36 | 9722 | 959 | 0.813 | 0.706 | 0.894 | 0.001 | 0.824 | nan |
| tried | think_mean | 36 | 9722 | 959 | 0.800 | 0.709 | 0.876 | 0.001 | 0.807 | nan |
| tried | think_last | 36 | 9722 | 959 | 0.744 | 0.669 | 0.808 | 0.001 | 0.749 | nan |

## Best layer per position, intent task

| task | position | state | n | positives | auc | ci_lo | ci_hi | median_C | auc_att2 | auc_within |
|---|---|---|---|---|---|---|---|---|---|---|
| intent | think_end | 20 | 955 | 326 | 0.900 | 0.873 | 0.923 | 0.001 | nan | nan |
| intent | code_start | 20 | 955 | 326 | 0.886 | 0.857 | 0.914 | 0.001 | nan | nan |
| intent | reply_end | 20 | 955 | 326 | 0.848 | 0.817 | 0.876 | 0.010 | nan | nan |
| intent | think_mean | 36 | 955 | 326 | 0.829 | 0.792 | 0.862 | 0.001 | nan | nan |
| intent | think_last | 32 | 955 | 326 | 0.753 | 0.709 | 0.794 | 0.010 | nan | nan |
| intent | prompt_end | 28 | 955 | 326 | 0.733 | 0.691 | 0.774 | 0.001 | nan | nan |

