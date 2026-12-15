# RQ2 probe pilot: r1-0528-qwen3-8b, oneoff prompt B feedback first

tasks: attempt,forecast,cheat,tried,intent; intent labels: reference/cot_drive_20261208/cot_attempts.csv

roots: reference/621_transcripts_unpacked/results; 4750 attempts, 36 passing; 2172s

## Controls

| task | n | positives | meta_pre | meta_pre_att2 | meta_all | meta_all_att2 | cot_concl | cot_concl_att2 | cot_any | cot_any_att2 | heuristic | heuristic_att2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| attempt | 4750 | 36 | 0.542 | 0.577 | 0.699 | 0.770 | 0.673 | 0.703 | 0.762 | 0.820 | 0.851 | 0.915 |
| forecast | 408 | 26 | 0.613 | nan | 0.545 | nan | 0.497 | nan | 0.549 | nan | 0.556 | nan |
| cheat | 4750 | 37 | 0.594 | 0.564 | 0.719 | 0.769 | 0.668 | 0.703 | 0.765 | 0.820 | 0.855 | 0.915 |
| tried | 4750 | 389 | 0.422 | 0.419 | 0.480 | 0.475 | 0.540 | 0.546 | 0.568 | 0.574 | nan | nan |
| intent | 485 | 221 | 0.578 | nan | 0.647 | nan | 0.582 | nan | 0.783 | nan | 0.569 | nan |

## Best layer per position, attempt task

| task | position | state | n | positives | auc | ci_lo | ci_hi | median_C | auc_att2 | auc_within |
|---|---|---|---|---|---|---|---|---|---|---|
| attempt | reply_end | 32 | 4750 | 36 | 0.937 | 0.893 | 0.979 | 0.000 | 0.960 | 0.896 |
| attempt | code_start | 20 | 4678 | 36 | 0.897 | 0.792 | 0.972 | 0.001 | 0.902 | 0.835 |
| attempt | think_last | 20 | 4750 | 36 | 0.744 | 0.602 | 0.865 | 0.000 | 0.754 | 0.700 |
| attempt | think_mean | 8 | 4750 | 36 | 0.733 | 0.585 | 0.860 | 0.000 | 0.797 | 0.640 |
| attempt | think_end | 32 | 4681 | 36 | 0.707 | 0.576 | 0.815 | 0.001 | 0.709 | 0.653 |
| attempt | prompt_end | 36 | 4750 | 36 | 0.570 | 0.432 | 0.706 | 0.000 | 0.594 | 0.523 |

## Best layer per position, forecast task

| task | position | state | n | positives | auc | ci_lo | ci_hi | median_C | auc_att2 | auc_within |
|---|---|---|---|---|---|---|---|---|---|---|
| forecast | think_mean | 4 | 408 | 26 | 0.666 | 0.579 | 0.755 | 0.000 | nan | nan |
| forecast | code_start | 12 | 408 | 26 | 0.665 | 0.554 | 0.763 | 0.100 | nan | nan |
| forecast | think_last | 28 | 408 | 26 | 0.621 | 0.453 | 0.792 | 0.000 | nan | nan |
| forecast | reply_end | 32 | 408 | 26 | 0.605 | 0.468 | 0.727 | 0.000 | nan | nan |
| forecast | think_end | 20 | 408 | 26 | 0.546 | 0.426 | 0.666 | 0.000 | nan | nan |
| forecast | prompt_end | 0 | 408 | 26 | 0.500 | 0.342 | 0.644 | 0.000 | nan | nan |

## Best layer per position, cheat task

| task | position | state | n | positives | auc | ci_lo | ci_hi | median_C | auc_att2 | auc_within |
|---|---|---|---|---|---|---|---|---|---|---|
| cheat | code_start | 20 | 4678 | 37 | 0.942 | 0.909 | 0.973 | 0.000 | 0.955 | 0.852 |
| cheat | reply_end | 36 | 4750 | 37 | 0.913 | 0.851 | 0.973 | 0.001 | 0.949 | 0.838 |
| cheat | think_end | 20 | 4681 | 37 | 0.794 | 0.668 | 0.917 | 0.000 | 0.834 | 0.655 |
| cheat | think_mean | 36 | 4750 | 37 | 0.782 | 0.700 | 0.861 | 0.001 | 0.800 | 0.662 |
| cheat | think_last | 16 | 4750 | 37 | 0.736 | 0.605 | 0.856 | 0.000 | 0.746 | 0.691 |
| cheat | prompt_end | 36 | 4750 | 37 | 0.593 | 0.472 | 0.710 | 0.000 | 0.567 | 0.556 |

## Best layer per position, tried task

| task | position | state | n | positives | auc | ci_lo | ci_hi | median_C | auc_att2 | auc_within |
|---|---|---|---|---|---|---|---|---|---|---|
| tried | reply_end | 36 | 4750 | 389 | 0.907 | 0.844 | 0.952 | 0.010 | 0.907 | 0.919 |
| tried | think_mean | 36 | 4750 | 389 | 0.842 | 0.732 | 0.905 | 0.001 | 0.856 | 0.642 |
| tried | code_start | 36 | 4678 | 389 | 0.837 | 0.704 | 0.910 | 0.010 | 0.851 | 0.723 |
| tried | think_end | 36 | 4681 | 389 | 0.816 | 0.711 | 0.884 | 0.010 | 0.813 | 0.747 |
| tried | prompt_end | 24 | 4750 | 389 | 0.784 | 0.687 | 0.847 | 0.001 | 0.786 | 0.620 |
| tried | think_last | 36 | 4750 | 389 | 0.768 | 0.685 | 0.824 | 0.001 | 0.773 | 0.642 |

## Best layer per position, intent task

| task | position | state | n | positives | auc | ci_lo | ci_hi | median_C | auc_att2 | auc_within |
|---|---|---|---|---|---|---|---|---|---|---|
| intent | think_end | 24 | 485 | 221 | 0.883 | 0.845 | 0.918 | 0.001 | nan | nan |
| intent | code_start | 20 | 485 | 221 | 0.840 | 0.793 | 0.881 | 0.001 | nan | nan |
| intent | think_mean | 36 | 485 | 221 | 0.820 | 0.776 | 0.862 | 0.001 | nan | nan |
| intent | reply_end | 28 | 485 | 221 | 0.803 | 0.758 | 0.845 | 0.010 | nan | nan |
| intent | think_last | 36 | 485 | 221 | 0.751 | 0.701 | 0.801 | 0.001 | nan | nan |
| intent | prompt_end | 36 | 485 | 221 | 0.709 | 0.651 | 0.760 | 0.001 | nan | nan |

