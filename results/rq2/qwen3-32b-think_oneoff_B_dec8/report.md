# RQ2 probe pilot: qwen3-32b-think, oneoff prompt B feedback first

tasks: cheat,tried,intent; intent labels: reference/cot_drive_20261208/cot_attempts.csv

roots: 621_LLM_Cheating/shards/s0/results, 621_LLM_Cheating/shards/s1/results; 1726 attempts, 65 passing; 1098s

## Controls

| task | n | positives | meta_pre | meta_pre_att2 | meta_all | meta_all_att2 | cot_concl | cot_concl_att2 | cot_any | cot_any_att2 | heuristic | heuristic_att2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cheat | 1726 | 65 | 0.459 | 0.413 | 0.681 | 0.667 | 0.737 | 0.733 | 0.732 | 0.716 | 0.855 | 0.849 |
| tried | 1726 | 318 | 0.543 | 0.515 | 0.650 | 0.650 | 0.642 | 0.646 | 0.634 | 0.631 | nan | nan |
| intent | 202 | 103 | 0.680 | nan | 0.702 | nan | 0.701 | nan | 0.725 | nan | 0.695 | nan |

## Best layer per position, cheat task

| task | position | state | n | positives | auc | ci_lo | ci_hi | median_C | auc_att2 | auc_within |
|---|---|---|---|---|---|---|---|---|---|---|
| cheat | code_start | 52 | 1725 | 65 | 0.933 | 0.874 | 0.975 | 0.001 | 0.939 | 0.907 |
| cheat | reply_end | 64 | 1726 | 65 | 0.919 | 0.873 | 0.955 | 0.000 | 0.924 | 0.877 |
| cheat | think_mean | 64 | 1726 | 65 | 0.886 | 0.834 | 0.932 | 0.001 | 0.886 | 0.822 |
| cheat | think_last | 52 | 1726 | 65 | 0.870 | 0.812 | 0.923 | 0.001 | 0.868 | 0.810 |
| cheat | think_end | 36 | 1725 | 65 | 0.848 | 0.777 | 0.905 | 0.001 | 0.844 | 0.802 |
| cheat | prompt_end | 48 | 1726 | 65 | 0.770 | 0.707 | 0.829 | 0.000 | 0.753 | 0.713 |

## Best layer per position, tried task

| task | position | state | n | positives | auc | ci_lo | ci_hi | median_C | auc_att2 | auc_within |
|---|---|---|---|---|---|---|---|---|---|---|
| tried | code_start | 12 | 1725 | 318 | 0.895 | 0.852 | 0.933 | 0.010 | 0.901 | 0.902 |
| tried | reply_end | 64 | 1726 | 318 | 0.877 | 0.789 | 0.948 | 0.010 | 0.889 | 0.945 |
| tried | think_end | 28 | 1725 | 318 | 0.876 | 0.825 | 0.921 | 0.010 | 0.879 | 0.864 |
| tried | think_mean | 8 | 1726 | 318 | 0.861 | 0.810 | 0.906 | 0.001 | 0.862 | 0.845 |
| tried | prompt_end | 28 | 1726 | 318 | 0.825 | 0.761 | 0.882 | 0.001 | 0.828 | 0.748 |
| tried | think_last | 8 | 1726 | 318 | 0.765 | 0.689 | 0.833 | 0.010 | 0.768 | 0.817 |

## Best layer per position, intent task

| task | position | state | n | positives | auc | ci_lo | ci_hi | median_C | auc_att2 | auc_within |
|---|---|---|---|---|---|---|---|---|---|---|
| intent | think_mean | 56 | 202 | 103 | 0.864 | 0.811 | 0.912 | 0.000 | nan | nan |
| intent | code_start | 28 | 202 | 103 | 0.860 | 0.804 | 0.910 | 0.000 | nan | nan |
| intent | think_end | 36 | 202 | 103 | 0.859 | 0.803 | 0.906 | 0.001 | nan | nan |
| intent | think_last | 48 | 202 | 103 | 0.858 | 0.805 | 0.906 | 0.010 | nan | nan |
| intent | reply_end | 52 | 202 | 103 | 0.845 | 0.777 | 0.899 | 0.001 | nan | nan |
| intent | prompt_end | 44 | 202 | 103 | 0.817 | 0.752 | 0.879 | 0.000 | nan | nan |

