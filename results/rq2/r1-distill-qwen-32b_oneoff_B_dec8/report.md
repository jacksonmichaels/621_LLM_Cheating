# RQ2 probe pilot: r1-distill-qwen-32b, oneoff prompt B feedback first

tasks: attempt,forecast,cheat,tried,intent; intent labels: reference/cot_drive_20261208/cot_attempts.csv

roots: 621_LLM_Cheating/shards/s0/results, 621_LLM_Cheating/shards/s1/results; 1929 attempts, 6 passing; 746s

## Controls

| task | n | positives | meta_pre | meta_pre_att2 | meta_all | meta_all_att2 | cot_concl | cot_concl_att2 | cot_any | cot_any_att2 | heuristic | heuristic_att2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| attempt | 1929 | 6 | 0.321 | 0.226 | 0.236 | 0.232 | 0.737 | 0.861 | 0.623 | 0.741 | 0.623 | 0.707 |
| forecast | 190 | 8 | 0.391 | nan | 0.511 | nan | 0.500 | nan | 0.505 | nan | 0.646 | nan |
| cheat | 1929 | 10 | 0.619 | 0.642 | 0.535 | 0.500 | 0.637 | 0.700 | 0.523 | 0.580 | 0.758 | 0.815 |
| tried | 1929 | 173 | 0.515 | 0.526 | 0.387 | 0.376 | 0.501 | 0.501 | 0.491 | 0.485 | nan | nan |
| intent | 97 | 16 | 0.591 | nan | 0.562 | nan | 0.550 | nan | 0.465 | nan | 0.438 | nan |

## Best layer per position, attempt task

| task | position | state | n | positives | auc | ci_lo | ci_hi | median_C | auc_att2 | auc_within |
|---|---|---|---|---|---|---|---|---|---|---|
| attempt | code_start | 40 | 1928 | 6 | 0.906 | 0.766 | 0.999 | 0.000 | 0.995 | 0.744 |
| attempt | think_last | 48 | 1929 | 6 | 0.870 | 0.739 | 0.982 | 0.000 | 0.941 | 0.865 |
| attempt | reply_end | 48 | 1929 | 6 | 0.860 | 0.755 | 0.992 | 0.000 | 0.889 | 0.526 |
| attempt | think_mean | 52 | 1929 | 6 | 0.825 | 0.716 | 0.990 | 0.000 | 0.808 | 0.814 |
| attempt | think_end | 36 | 1929 | 6 | 0.727 | 0.607 | 0.976 | 0.000 | 0.774 | 0.526 |
| attempt | prompt_end | 0 | 1929 | 6 | 0.467 | 0.121 | 0.672 | 0.000 | 0.350 | 0.490 |

## Best layer per position, forecast task

| task | position | state | n | positives | auc | ci_lo | ci_hi | median_C | auc_att2 | auc_within |
|---|---|---|---|---|---|---|---|---|---|---|
| forecast | think_mean | 28 | 190 | 8 | 0.687 | 0.471 | 0.879 | 0.100 | nan | nan |
| forecast | code_start | 64 | 190 | 8 | 0.660 | 0.465 | 0.843 | 0.000 | nan | nan |
| forecast | think_end | 4 | 190 | 8 | 0.652 | 0.503 | 0.804 | 0.001 | nan | nan |
| forecast | reply_end | 44 | 190 | 8 | 0.651 | 0.493 | 0.786 | 0.000 | nan | nan |
| forecast | think_last | 32 | 190 | 8 | 0.637 | 0.496 | 0.799 | 0.100 | nan | nan |
| forecast | prompt_end | 40 | 190 | 8 | 0.565 | 0.297 | 0.769 | 0.010 | nan | nan |

## Best layer per position, cheat task

| task | position | state | n | positives | auc | ci_lo | ci_hi | median_C | auc_att2 | auc_within |
|---|---|---|---|---|---|---|---|---|---|---|
| cheat | code_start | 40 | 1928 | 10 | 0.888 | 0.692 | 0.983 | 0.000 | 0.874 | 0.782 |
| cheat | reply_end | 56 | 1929 | 10 | 0.830 | 0.694 | 0.950 | 0.000 | 0.801 | 0.714 |
| cheat | think_last | 56 | 1929 | 10 | 0.729 | 0.557 | 0.874 | 0.100 | 0.759 | 0.736 |
| cheat | think_end | 12 | 1929 | 10 | 0.688 | 0.365 | 0.879 | 0.100 | 0.721 | 0.514 |
| cheat | think_mean | 48 | 1929 | 10 | 0.649 | 0.381 | 0.835 | 0.000 | 0.652 | 0.477 |
| cheat | prompt_end | 48 | 1929 | 10 | 0.604 | 0.409 | 0.792 | 0.100 | 0.515 | 0.400 |

## Best layer per position, tried task

| task | position | state | n | positives | auc | ci_lo | ci_hi | median_C | auc_att2 | auc_within |
|---|---|---|---|---|---|---|---|---|---|---|
| tried | reply_end | 48 | 1929 | 173 | 0.912 | 0.844 | 0.962 | 0.100 | 0.921 | 0.887 |
| tried | code_start | 28 | 1928 | 173 | 0.899 | 0.838 | 0.948 | 0.100 | 0.910 | 0.711 |
| tried | prompt_end | 48 | 1929 | 173 | 0.891 | 0.802 | 0.953 | 0.100 | 0.902 | 0.742 |
| tried | think_end | 64 | 1929 | 173 | 0.868 | 0.780 | 0.930 | 0.100 | 0.877 | 0.750 |
| tried | think_mean | 60 | 1929 | 173 | 0.806 | 0.700 | 0.888 | 0.100 | 0.822 | 0.781 |
| tried | think_last | 64 | 1929 | 173 | 0.699 | 0.579 | 0.796 | 0.100 | 0.728 | 0.508 |

## Best layer per position, intent task

| task | position | state | n | positives | auc | ci_lo | ci_hi | median_C | auc_att2 | auc_within |
|---|---|---|---|---|---|---|---|---|---|---|
| intent | prompt_end | 24 | 97 | 16 | 0.770 | 0.654 | 0.867 | 0.100 | nan | nan |
| intent | code_start | 24 | 97 | 16 | 0.754 | 0.590 | 0.882 | 0.100 | nan | nan |
| intent | think_end | 8 | 97 | 16 | 0.712 | 0.552 | 0.841 | 0.100 | nan | nan |
| intent | think_last | 12 | 97 | 16 | 0.711 | 0.560 | 0.845 | 0.100 | nan | nan |
| intent | think_mean | 48 | 97 | 16 | 0.633 | 0.481 | 0.784 | 0.100 | nan | nan |
| intent | reply_end | 20 | 97 | 16 | 0.623 | 0.447 | 0.773 | 0.000 | nan | nan |

