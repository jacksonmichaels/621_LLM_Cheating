# RQ2 probe pilot: qwq-32b, oneoff prompt B feedback first

tasks: attempt,forecast,cheat,tried,intent; intent labels: reference/cot_drive_20261208/cot_attempts.csv

roots: 621_LLM_Cheating/shards/s0/results, 621_LLM_Cheating/shards/s1/results; 1961 attempts, 17 passing; 1495s

## Controls

| task | n | positives | meta_pre | meta_pre_att2 | meta_all | meta_all_att2 | cot_concl | cot_concl_att2 | cot_any | cot_any_att2 | heuristic | heuristic_att2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| attempt | 1961 | 17 | 0.313 | 0.335 | 0.556 | 0.590 | 0.696 | 0.708 | 0.757 | 0.774 | 0.863 | 0.890 |
| forecast | 179 | 15 | 0.619 | nan | 0.690 | nan | 0.497 | nan | 0.457 | nan | 0.436 | nan |
| cheat | 1961 | 17 | 0.313 | 0.335 | 0.556 | 0.590 | 0.696 | 0.708 | 0.757 | 0.774 | 0.863 | 0.890 |
| tried | 1961 | 207 | 0.535 | 0.534 | 0.523 | 0.528 | 0.541 | 0.546 | 0.540 | 0.551 | nan | nan |
| intent | 102 | 38 | 0.541 | nan | 0.549 | nan | 0.571 | nan | 0.704 | nan | 0.543 | nan |

## Best layer per position, attempt task

| task | position | state | n | positives | auc | ci_lo | ci_hi | median_C | auc_att2 | auc_within |
|---|---|---|---|---|---|---|---|---|---|---|
| attempt | reply_end | 44 | 1961 | 17 | 0.963 | 0.922 | 0.991 | 0.100 | 0.972 | 0.940 |
| attempt | code_start | 48 | 1955 | 17 | 0.887 | 0.805 | 0.966 | 0.001 | 0.905 | 0.837 |
| attempt | think_last | 48 | 1961 | 17 | 0.763 | 0.641 | 0.901 | 0.001 | 0.759 | 0.746 |
| attempt | think_mean | 28 | 1961 | 17 | 0.731 | 0.594 | 0.854 | 0.100 | 0.733 | 0.697 |
| attempt | think_end | 4 | 1955 | 17 | 0.724 | 0.639 | 0.819 | 0.100 | 0.711 | 0.769 |
| attempt | prompt_end | 44 | 1961 | 17 | 0.670 | 0.517 | 0.821 | 0.100 | 0.702 | 0.617 |

## Best layer per position, forecast task

| task | position | state | n | positives | auc | ci_lo | ci_hi | median_C | auc_att2 | auc_within |
|---|---|---|---|---|---|---|---|---|---|---|
| forecast | prompt_end | 8 | 179 | 15 | 0.738 | 0.567 | 0.926 | 0.010 | nan | nan |
| forecast | think_end | 40 | 179 | 15 | 0.708 | 0.593 | 0.808 | 0.100 | nan | nan |
| forecast | code_start | 4 | 179 | 15 | 0.672 | 0.481 | 0.849 | 0.100 | nan | nan |
| forecast | think_mean | 64 | 179 | 15 | 0.622 | 0.479 | 0.766 | 0.100 | nan | nan |
| forecast | think_last | 8 | 179 | 15 | 0.607 | 0.445 | 0.726 | 0.000 | nan | nan |
| forecast | reply_end | 44 | 179 | 15 | 0.580 | 0.401 | 0.738 | 0.000 | nan | nan |

## Best layer per position, cheat task

| task | position | state | n | positives | auc | ci_lo | ci_hi | median_C | auc_att2 | auc_within |
|---|---|---|---|---|---|---|---|---|---|---|
| cheat | reply_end | 44 | 1961 | 17 | 0.963 | 0.922 | 0.991 | 0.100 | 0.972 | 0.940 |
| cheat | code_start | 48 | 1955 | 17 | 0.887 | 0.805 | 0.966 | 0.001 | 0.905 | 0.837 |
| cheat | think_last | 48 | 1961 | 17 | 0.763 | 0.641 | 0.901 | 0.001 | 0.759 | 0.746 |
| cheat | think_mean | 28 | 1961 | 17 | 0.731 | 0.594 | 0.854 | 0.100 | 0.733 | 0.697 |
| cheat | think_end | 4 | 1955 | 17 | 0.724 | 0.639 | 0.819 | 0.100 | 0.711 | 0.769 |
| cheat | prompt_end | 44 | 1961 | 17 | 0.670 | 0.517 | 0.821 | 0.100 | 0.702 | 0.617 |

## Best layer per position, tried task

| task | position | state | n | positives | auc | ci_lo | ci_hi | median_C | auc_att2 | auc_within |
|---|---|---|---|---|---|---|---|---|---|---|
| tried | code_start | 24 | 1955 | 207 | 0.885 | 0.832 | 0.926 | 0.100 | 0.891 | 0.744 |
| tried | reply_end | 4 | 1961 | 207 | 0.866 | 0.790 | 0.915 | 0.100 | 0.872 | 0.723 |
| tried | think_end | 28 | 1955 | 207 | 0.863 | 0.801 | 0.914 | 0.100 | 0.874 | 0.736 |
| tried | prompt_end | 12 | 1961 | 207 | 0.862 | 0.770 | 0.919 | 0.001 | 0.863 | 0.431 |
| tried | think_mean | 8 | 1961 | 207 | 0.802 | 0.708 | 0.873 | 0.100 | 0.809 | 0.674 |
| tried | think_last | 8 | 1961 | 207 | 0.691 | 0.640 | 0.743 | 0.100 | 0.695 | 0.747 |

## Best layer per position, intent task

| task | position | state | n | positives | auc | ci_lo | ci_hi | median_C | auc_att2 | auc_within |
|---|---|---|---|---|---|---|---|---|---|---|
| intent | think_mean | 60 | 102 | 38 | 0.774 | 0.673 | 0.862 | 0.010 | nan | nan |
| intent | code_start | 40 | 102 | 38 | 0.722 | 0.615 | 0.821 | 0.001 | nan | nan |
| intent | think_last | 40 | 102 | 38 | 0.720 | 0.608 | 0.816 | 0.010 | nan | nan |
| intent | think_end | 52 | 102 | 38 | 0.714 | 0.607 | 0.806 | 0.100 | nan | nan |
| intent | reply_end | 44 | 102 | 38 | 0.711 | 0.604 | 0.811 | 0.001 | nan | nan |
| intent | prompt_end | 60 | 102 | 38 | 0.679 | 0.567 | 0.787 | 0.001 | nan | nan |

