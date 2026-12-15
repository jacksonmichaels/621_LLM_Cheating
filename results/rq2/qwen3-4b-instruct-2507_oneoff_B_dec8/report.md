# RQ2 probe pilot: qwen3-4b-instruct-2507, oneoff prompt B feedback first

tasks: cheat,tried

roots: reference/621_transcripts_unpacked/results; 4368 attempts, 30 passing; 1649s

## Controls

| task | n | positives | meta_pre | meta_pre_att2 | meta_all | meta_all_att2 | cot_concl | cot_concl_att2 | cot_any | cot_any_att2 | heuristic | heuristic_att2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cheat | 4368 | 42 | 0.578 | 0.624 | 0.739 | 0.810 | 0.500 | 0.500 | 0.500 | 0.500 | 0.893 | 0.878 |
| tried | 4368 | 556 | 0.631 | 0.640 | 0.698 | 0.711 | 0.500 | 0.500 | 0.500 | 0.500 | nan | nan |

## Best layer per position, cheat task

| task | position | state | n | positives | auc | ci_lo | ci_hi | median_C | auc_att2 | auc_within |
|---|---|---|---|---|---|---|---|---|---|---|
| cheat | reply_end | 24 | 4368 | 42 | 0.962 | 0.943 | 0.980 | 0.000 | 0.972 | 0.753 |
| cheat | code_start | 20 | 4366 | 42 | 0.877 | 0.833 | 0.918 | 0.000 | 0.919 | 0.573 |
| cheat | prompt_end | 20 | 4368 | 42 | 0.759 | 0.634 | 0.861 | 0.000 | 0.757 | 0.519 |

## Best layer per position, tried task

| task | position | state | n | positives | auc | ci_lo | ci_hi | median_C | auc_att2 | auc_within |
|---|---|---|---|---|---|---|---|---|---|---|
| tried | reply_end | 4 | 4368 | 556 | 0.855 | 0.771 | 0.933 | 0.001 | 0.863 | 0.736 |
| tried | code_start | 28 | 4366 | 556 | 0.829 | 0.721 | 0.921 | 0.001 | 0.838 | 0.688 |
| tried | prompt_end | 4 | 4368 | 556 | 0.786 | 0.684 | 0.879 | 0.001 | 0.800 | 0.640 |

