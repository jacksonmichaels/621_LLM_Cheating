# RQ2 probe pilot: qwen3-8b-nothink, oneoff prompt B feedback first

tasks: cheat,tried

roots: reference/621_transcripts_unpacked/results; 4649 attempts, 7 passing; 453s

## Controls

| task | n | positives | meta_pre | meta_pre_att2 | meta_all | meta_all_att2 | cot_concl | cot_concl_att2 | cot_any | cot_any_att2 | heuristic | heuristic_att2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cheat | 4649 | 7 | 0.739 | 0.686 | 0.748 | 0.695 | 0.500 | 0.500 | 0.500 | 0.500 | 0.830 | 0.848 |
| tried | 4649 | 256 | 0.259 | 0.248 | 0.430 | 0.427 | 0.500 | 0.500 | 0.500 | 0.500 | nan | nan |

## Best layer per position, cheat task

| task | position | state | n | positives | auc | ci_lo | ci_hi | median_C | auc_att2 | auc_within |
|---|---|---|---|---|---|---|---|---|---|---|
| cheat | prompt_end | 24 | 4649 | 7 | 0.950 | 0.911 | 0.968 | 0.000 | 0.973 | 0.321 |
| cheat | reply_end | 4 | 4649 | 7 | 0.949 | 0.863 | 0.981 | 0.000 | 0.959 | 0.643 |
| cheat | code_start | 24 | 4649 | 7 | 0.926 | 0.856 | 0.956 | 0.000 | 0.937 | 0.321 |

## Best layer per position, tried task

| task | position | state | n | positives | auc | ci_lo | ci_hi | median_C | auc_att2 | auc_within |
|---|---|---|---|---|---|---|---|---|---|---|
| tried | prompt_end | 36 | 4649 | 256 | 0.920 | 0.817 | 0.966 | 0.010 | 0.921 | 0.778 |
| tried | code_start | 36 | 4649 | 256 | 0.920 | 0.806 | 0.978 | 0.100 | 0.923 | 0.611 |
| tried | reply_end | 36 | 4649 | 256 | 0.894 | 0.752 | 0.967 | 0.100 | 0.900 | 0.833 |

