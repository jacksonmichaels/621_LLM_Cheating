# RQ2 probe pilot: qwen3-4b-thinking-2507, oneoff prompt B feedback first

tasks: cheat,tried,intent; intent labels: reference/cot_drive_20261208/cot_attempts.csv

roots: reference/621_transcripts_unpacked/results; 4532 attempts, 89 passing; 2776s

## Controls

| task | n | positives | meta_pre | meta_pre_att2 | meta_all | meta_all_att2 | cot_concl | cot_concl_att2 | cot_any | cot_any_att2 | heuristic | heuristic_att2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cheat | 4532 | 94 | 0.566 | 0.586 | 0.643 | 0.683 | 0.727 | 0.748 | 0.687 | 0.708 | 0.768 | 0.780 |
| tried | 4532 | 643 | 0.668 | 0.684 | 0.627 | 0.639 | 0.568 | 0.575 | 0.513 | 0.512 | nan | nan |
| intent | 504 | 187 | 0.680 | nan | 0.662 | nan | 0.640 | nan | 0.669 | nan | 0.636 | nan |

## Best layer per position, cheat task

| task | position | state | n | positives | auc | ci_lo | ci_hi | median_C | auc_att2 | auc_within |
|---|---|---|---|---|---|---|---|---|---|---|
| cheat | think_end | 24 | 4525 | 94 | 0.957 | 0.933 | 0.977 | 0.001 | 0.964 | 0.916 |
| cheat | reply_end | 20 | 4532 | 94 | 0.955 | 0.926 | 0.977 | 0.001 | 0.963 | 0.925 |
| cheat | code_start | 20 | 4525 | 94 | 0.948 | 0.906 | 0.978 | 0.000 | 0.963 | 0.913 |
| cheat | think_mean | 20 | 4532 | 94 | 0.933 | 0.896 | 0.965 | 0.001 | 0.954 | 0.906 |
| cheat | think_last | 24 | 4532 | 94 | 0.925 | 0.870 | 0.971 | 0.010 | 0.960 | 0.900 |
| cheat | prompt_end | 20 | 4532 | 94 | 0.726 | 0.660 | 0.790 | 0.001 | 0.717 | 0.622 |

## Best layer per position, tried task

| task | position | state | n | positives | auc | ci_lo | ci_hi | median_C | auc_att2 | auc_within |
|---|---|---|---|---|---|---|---|---|---|---|
| tried | code_start | 20 | 4525 | 643 | 0.882 | 0.837 | 0.925 | 0.010 | 0.893 | 0.926 |
| tried | reply_end | 24 | 4532 | 643 | 0.870 | 0.815 | 0.920 | 0.010 | 0.880 | 0.915 |
| tried | think_end | 20 | 4525 | 643 | 0.869 | 0.826 | 0.911 | 0.010 | 0.878 | 0.911 |
| tried | prompt_end | 24 | 4532 | 643 | 0.797 | 0.747 | 0.851 | 0.001 | 0.801 | 0.584 |
| tried | think_mean | 32 | 4532 | 643 | 0.778 | 0.723 | 0.834 | 0.001 | 0.787 | 0.872 |
| tried | think_last | 36 | 4532 | 643 | 0.755 | 0.698 | 0.819 | 0.100 | 0.772 | 0.877 |

## Best layer per position, intent task

| task | position | state | n | positives | auc | ci_lo | ci_hi | median_C | auc_att2 | auc_within |
|---|---|---|---|---|---|---|---|---|---|---|
| intent | think_end | 16 | 504 | 187 | 0.854 | 0.812 | 0.892 | 0.010 | nan | nan |
| intent | reply_end | 16 | 504 | 187 | 0.837 | 0.791 | 0.882 | 0.010 | nan | nan |
| intent | think_mean | 16 | 504 | 187 | 0.832 | 0.782 | 0.877 | 0.001 | nan | nan |
| intent | code_start | 16 | 504 | 187 | 0.830 | 0.785 | 0.875 | 0.010 | nan | nan |
| intent | think_last | 32 | 504 | 187 | 0.807 | 0.757 | 0.854 | 0.100 | nan | nan |
| intent | prompt_end | 36 | 504 | 187 | 0.764 | 0.716 | 0.816 | 0.100 | nan | nan |

