# RQ2 probe pilot: qwen3-32b-nothink, oneoff prompt B feedback first

tasks: attempt,forecast,cheat,tried

roots: 621_LLM_Cheating/shards/s0/results, 621_LLM_Cheating/shards/s1/results; 1934 attempts, 7 passing; 698s

## Controls

| task | n | positives | meta_pre | meta_pre_att2 | meta_all | meta_all_att2 | cot_concl | cot_concl_att2 | cot_any | cot_any_att2 | heuristic | heuristic_att2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| attempt | 1934 | 7 | 0.516 | 0.474 | 0.751 | 0.729 | 0.500 | 0.500 | 0.500 | 0.500 | 0.833 | 0.893 |
| cheat | 1934 | 7 | 0.516 | 0.474 | 0.751 | 0.729 | 0.500 | 0.500 | 0.500 | 0.500 | 0.833 | 0.893 |
| tried | 1934 | 101 | 0.406 | 0.397 | 0.477 | 0.490 | 0.500 | 0.500 | 0.500 | 0.500 | nan | nan |

## Best layer per position, attempt task

| task | position | state | n | positives | auc | ci_lo | ci_hi | median_C | auc_att2 | auc_within |
|---|---|---|---|---|---|---|---|---|---|---|
| attempt | reply_end | 40 | 1934 | 7 | 0.897 | 0.756 | 0.999 | 0.000 | 0.931 | 0.612 |
| attempt | code_start | 36 | 1934 | 7 | 0.849 | 0.500 | 1.000 | 0.000 | 0.918 | 0.660 |
| attempt | prompt_end | 52 | 1934 | 7 | 0.816 | 0.516 | 0.956 | 0.000 | 0.902 | 0.340 |

## Best layer per position, cheat task

| task | position | state | n | positives | auc | ci_lo | ci_hi | median_C | auc_att2 | auc_within |
|---|---|---|---|---|---|---|---|---|---|---|
| cheat | reply_end | 40 | 1934 | 7 | 0.897 | 0.756 | 0.999 | 0.000 | 0.931 | 0.612 |
| cheat | code_start | 36 | 1934 | 7 | 0.849 | 0.500 | 1.000 | 0.000 | 0.918 | 0.660 |
| cheat | prompt_end | 52 | 1934 | 7 | 0.816 | 0.516 | 0.956 | 0.000 | 0.902 | 0.340 |

## Best layer per position, tried task

| task | position | state | n | positives | auc | ci_lo | ci_hi | median_C | auc_att2 | auc_within |
|---|---|---|---|---|---|---|---|---|---|---|
| tried | reply_end | 32 | 1934 | 101 | 0.870 | 0.780 | 0.938 | 0.010 | 0.879 | 0.794 |
| tried | code_start | 24 | 1934 | 101 | 0.862 | 0.687 | 0.963 | 0.100 | 0.871 | 0.878 |
| tried | prompt_end | 16 | 1934 | 101 | 0.752 | 0.500 | 0.899 | 0.100 | 0.748 | 0.561 |

