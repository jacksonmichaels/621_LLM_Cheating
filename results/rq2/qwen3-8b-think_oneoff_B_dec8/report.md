# RQ2 probe pilot: qwen3-8b-think, oneoff prompt B feedback first

tasks: cheat,tried,intent; intent labels: reference/cot_drive_20261208/cot_attempts.csv

roots: reference/621_transcripts_unpacked/results; 4551 attempts, 99 passing; 4140s

## Controls

| task | n | positives | meta_pre | meta_pre_att2 | meta_all | meta_all_att2 | cot_concl | cot_concl_att2 | cot_any | cot_any_att2 | heuristic | heuristic_att2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cheat | 4551 | 99 | 0.479 | 0.502 | 0.674 | 0.678 | 0.714 | 0.713 | 0.700 | 0.700 | 0.857 | 0.860 |
| tried | 4551 | 654 | 0.539 | 0.509 | 0.649 | 0.639 | 0.635 | 0.634 | 0.633 | 0.631 | nan | nan |
| intent | 505 | 238 | 0.628 | nan | 0.720 | nan | 0.709 | nan | 0.768 | nan | 0.680 | nan |

## Best layer per position, cheat task

| task | position | state | n | positives | auc | ci_lo | ci_hi | median_C | auc_att2 | auc_within |
|---|---|---|---|---|---|---|---|---|---|---|
| cheat | reply_end | 32 | 4551 | 99 | 0.933 | 0.883 | 0.969 | 0.010 | 0.939 | 0.882 |
| cheat | code_start | 24 | 4548 | 99 | 0.925 | 0.867 | 0.968 | 0.001 | 0.941 | 0.845 |
| cheat | think_mean | 24 | 4551 | 99 | 0.880 | 0.818 | 0.932 | 0.000 | 0.882 | 0.786 |
| cheat | think_end | 24 | 4548 | 99 | 0.874 | 0.821 | 0.918 | 0.001 | 0.874 | 0.764 |
| cheat | think_last | 24 | 4551 | 99 | 0.872 | 0.800 | 0.928 | 0.001 | 0.885 | 0.783 |
| cheat | prompt_end | 24 | 4551 | 99 | 0.782 | 0.723 | 0.839 | 0.000 | 0.778 | 0.668 |

## Best layer per position, tried task

| task | position | state | n | positives | auc | ci_lo | ci_hi | median_C | auc_att2 | auc_within |
|---|---|---|---|---|---|---|---|---|---|---|
| tried | code_start | 28 | 4548 | 654 | 0.900 | 0.856 | 0.939 | 0.010 | 0.903 | 0.906 |
| tried | reply_end | 36 | 4551 | 654 | 0.879 | 0.793 | 0.951 | 0.100 | 0.885 | 0.926 |
| tried | think_mean | 36 | 4551 | 654 | 0.844 | 0.782 | 0.895 | 0.010 | 0.842 | 0.808 |
| tried | think_end | 4 | 4548 | 654 | 0.843 | 0.771 | 0.898 | 0.010 | 0.838 | 0.763 |
| tried | think_last | 4 | 4551 | 654 | 0.809 | 0.750 | 0.862 | 0.010 | 0.811 | 0.777 |
| tried | prompt_end | 4 | 4551 | 654 | 0.778 | 0.711 | 0.837 | 0.001 | 0.763 | 0.681 |

## Best layer per position, intent task

| task | position | state | n | positives | auc | ci_lo | ci_hi | median_C | auc_att2 | auc_within |
|---|---|---|---|---|---|---|---|---|---|---|
| intent | think_mean | 20 | 505 | 238 | 0.918 | 0.893 | 0.941 | 0.001 | nan | nan |
| intent | think_end | 20 | 505 | 238 | 0.894 | 0.865 | 0.923 | 0.010 | nan | nan |
| intent | code_start | 20 | 505 | 238 | 0.891 | 0.858 | 0.924 | 0.001 | nan | nan |
| intent | think_last | 20 | 505 | 238 | 0.891 | 0.861 | 0.920 | 0.001 | nan | nan |
| intent | reply_end | 20 | 505 | 238 | 0.870 | 0.832 | 0.908 | 0.001 | nan | nan |
| intent | prompt_end | 28 | 505 | 238 | 0.777 | 0.728 | 0.825 | 0.001 | nan | nan |

