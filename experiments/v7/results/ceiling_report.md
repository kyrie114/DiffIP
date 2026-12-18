# Close-ceiling paired test

Victim `M0_victim`, ceiling `M5_llama1_7b`, alpha = 0.01.

derived iff both views have Wilcoxon p<=alpha and median FVU gap versus the ceiling is positive.

A positive gap means the suspect's mean layer FVU is lower than Llama-1's on that block.

## brd_raw_0.02

| suspect | group | verdict | p_std | p_corr | gap_std | gap_corr | frac_std | frac_corr | seeds |
|---|---|---|---|---|---|---|---|---|---|
| M1_chat | pos | derived | 5.34e-12 | 2.21e-17 | +0.044 | +0.073 | 0.88 | 0.95 | derived,derived,derived |
| M2_chinese | pos | not_derived | 0.922 | 0.986 | -0.007 | -0.010 | 0.42 | 0.43 | not_derived,not_derived,not_derived |
| M3_codellama | pos | derived | 5.24e-16 | 1.35e-15 | +0.050 | +0.067 | 0.90 | 0.88 | derived,derived,derived |
| M4_sheared_2_7b | pos | derived | 1.56e-07 | 1.35e-09 | +0.028 | +0.024 | 0.75 | 0.79 | derived,derived,derived |
| M5_llama1_7b | ceiling | ceiling |  |  |  |  |  | mean FVU 0.285 | |
| M6_qwen2_5_7b | far | not_derived | 1 | 1 | -0.560 | -0.369 | 0.00 | 0.00 | not_derived,not_derived,not_derived |
| M7_llama3_8b | far | not_derived | 1 | 1 | -0.707 | -0.703 | 0.00 | 0.00 | not_derived,not_derived,not_derived |
| M8_mpt_7b | far | not_derived | 1 | 1 | -0.714 | -0.718 | 0.00 | 0.00 | not_derived,not_derived,not_derived |

- positives called derived: 3/4
- far models called derived: 0/3
- per-seed calls matching that group rule: 18/21

## brd_raw_0.05

| suspect | group | verdict | p_std | p_corr | gap_std | gap_corr | frac_std | frac_corr | seeds |
|---|---|---|---|---|---|---|---|---|---|
| M1_chat | pos | derived | 2.88e-15 | 9.88e-15 | +0.065 | +0.088 | 0.93 | 0.94 | derived,derived,derived |
| M2_chinese | pos | not_derived | 1 | 0.998 | -0.010 | -0.012 | 0.39 | 0.33 | not_derived,not_derived,not_derived |
| M3_codellama | pos | derived | 1.73e-06 | 7.23e-09 | +0.038 | +0.043 | 0.73 | 0.77 | derived,derived,derived |
| M4_sheared_2_7b | pos | derived | 1.51e-08 | 9.19e-18 | +0.028 | +0.059 | 0.81 | 0.99 | derived,derived,derived |
| M5_llama1_7b | ceiling | ceiling |  |  |  |  |  | mean FVU 0.211 | |
| M6_qwen2_5_7b | far | not_derived | 1 | 1 | -0.436 | -0.216 | 0.00 | 0.00 | not_derived,not_derived,not_derived |
| M7_llama3_8b | far | not_derived | 1 | 1 | -0.768 | -0.741 | 0.00 | 0.00 | not_derived,not_derived,not_derived |
| M8_mpt_7b | far | not_derived | 1 | 1 | -0.766 | -0.748 | 0.00 | 0.00 | not_derived,not_derived,not_derived |

- positives called derived: 3/4
- far models called derived: 0/3
- per-seed calls matching that group rule: 18/21

## brd_raw_0.10

| suspect | group | verdict | p_std | p_corr | gap_std | gap_corr | frac_std | frac_corr | seeds |
|---|---|---|---|---|---|---|---|---|---|
| M1_chat | pos | derived | 8.91e-18 | 2.79e-16 | +0.115 | +0.123 | 1.00 | 0.93 | derived,derived,derived |
| M2_chinese | pos | not_derived | 0.896 | 0.699 | -0.002 | +0.003 | 0.48 | 0.54 | not_derived,not_derived,not_derived |
| M3_codellama | pos | derived | 0.000729 | 3.82e-07 | +0.018 | +0.031 | 0.64 | 0.70 | derived,not_derived,not_derived |
| M4_sheared_2_7b | pos | derived | 3.96e-13 | 1.72e-17 | +0.060 | +0.081 | 0.83 | 0.96 | derived,derived,derived |
| M5_llama1_7b | ceiling | ceiling |  |  |  |  |  | mean FVU 0.250 | |
| M6_qwen2_5_7b | far | not_derived | 1 | 1 | -0.226 | -0.144 | 0.00 | 0.00 | not_derived,not_derived,not_derived |
| M7_llama3_8b | far | not_derived | 1 | 1 | -0.711 | -0.701 | 0.00 | 0.00 | not_derived,not_derived,not_derived |
| M8_mpt_7b | far | not_derived | 1 | 1 | -0.728 | -0.714 | 0.00 | 0.00 | not_derived,not_derived,not_derived |

- positives called derived: 3/4
- far models called derived: 0/3
- per-seed calls matching that group rule: 16/21

## brd_white_0.05

| suspect | group | verdict | p_std | p_corr | gap_std | gap_corr | frac_std | frac_corr | seeds |
|---|---|---|---|---|---|---|---|---|---|
| M1_chat | pos | derived | 2.42e-17 | 8.91e-18 | +0.117 | +0.159 | 0.98 | 1.00 | derived,derived,derived |
| M2_chinese | pos | not_derived | 0.936 | 0.185 | -0.011 | +0.010 | 0.43 | 0.57 | not_derived,not_derived,not_derived |
| M3_codellama | pos | derived | 1e-13 | 3.2e-13 | +0.091 | +0.125 | 0.83 | 0.84 | derived,derived,derived |
| M4_sheared_2_7b | pos | derived | 1.28e-13 | 6.27e-14 | +0.079 | +0.071 | 0.89 | 0.84 | derived,derived,derived |
| M5_llama1_7b | ceiling | ceiling |  |  |  |  |  | mean FVU 0.401 | |
| M6_qwen2_5_7b | far | not_derived | 1 | 1 | -0.543 | -0.412 | 0.00 | 0.00 | not_derived,not_derived,not_derived |
| M7_llama3_8b | far | not_derived | 1 | 1 | -0.577 | -0.459 | 0.00 | 0.00 | not_derived,not_derived,not_derived |
| M8_mpt_7b | far | not_derived | 1 | 1 | -0.581 | -0.461 | 0.00 | 0.00 | not_derived,not_derived,not_derived |

- positives called derived: 3/4
- far models called derived: 0/3
- per-seed calls matching that group rule: 18/21

## tok_raw_0.05

| suspect | group | verdict | p_std | p_corr | gap_std | gap_corr | frac_std | frac_corr | seeds |
|---|---|---|---|---|---|---|---|---|---|
| M1_chat | pos | derived | 8.91e-18 | 9.79e-18 | +0.381 | +0.341 | 1.00 | 0.99 | derived,derived,derived |
| M2_chinese | pos | derived | 1.11e-17 | 8.32e-17 | +0.204 | +0.231 | 0.98 | 0.96 | derived,derived,derived |
| M3_codellama | pos | derived | 1.56e-15 | 1.55e-14 | +0.169 | +0.206 | 0.92 | 0.88 | derived,derived,derived |
| M4_sheared_2_7b | pos | derived | 8.91e-18 | 8.91e-18 | +0.285 | +0.259 | 1.00 | 1.00 | derived,derived,derived |
| M5_llama1_7b | ceiling | ceiling |  |  |  |  |  | mean FVU 0.697 | |
| M6_qwen2_5_7b | far | not_derived | 1 | 1 | -0.152 | -0.162 | 0.00 | 0.02 | not_derived,not_derived,not_derived |
| M7_llama3_8b | far | not_derived | 1 | 1 | -0.221 | -0.377 | 0.00 | 0.00 | not_derived,not_derived,not_derived |
| M8_mpt_7b | far | not_derived | 1 | 1 | -0.233 | -0.383 | 0.00 | 0.00 | not_derived,not_derived,not_derived |

- positives called derived: 4/4
- far models called derived: 0/3
- per-seed calls matching that group rule: 21/21

## What this does and does not control

The derived call requires a same-family independent ceiling. Llama-1 is that ceiling, so the rule cannot label Llama-1 itself derived. Far models are labeled derived only if they beat that ceiling on both views.

On the broadcast probes, Chinese-LLaMA-2 does not sit below Llama-1. The same rule then withholds the derived call for that hard positive. The separation used here is the token-anchored probe (`tok_raw_0.05`).

Each seed column is the same rule on that seed's 32 prompts alone. The pooled test and the three seeds use the same cached projections. There is no untouched model split.

## Pool composition

Same residuals, two rules. `ceiling` asks whether the suspect is tighter than Llama-1. `far-only` asks whether it is tighter than the best of the other far models, which is the pool that leaves Llama-1 out.

| variant | suspect | std FVU min/median/max | far-only | ceiling |
|---|---|---|---|---|
| tok_raw_0.05 | M1_chat | 0.048/0.202/0.655 | derived | derived |
| tok_raw_0.05 | M2_chinese | 0.102/0.488/0.872 | derived | derived |
| tok_raw_0.05 | M3_codellama | 0.102/0.475/0.727 | derived | derived |
| tok_raw_0.05 | M4_sheared_2_7b | 0.095/0.388/0.619 | derived | derived |
| tok_raw_0.05 | M5_llama1_7b | 0.198/0.750/0.930 | derived | is_ceiling |
| tok_raw_0.05 | M6_qwen2_5_7b | 0.576/0.918/0.969 | derived | not_derived |
| tok_raw_0.05 | M7_llama3_8b | 0.941/0.977/0.991 | not_derived | not_derived |
| tok_raw_0.05 | M8_mpt_7b | 0.945/0.979/0.995 | not_derived | not_derived |
| brd_raw_0.05 | M1_chat | 0.038/0.109/0.338 | derived | derived |
| brd_raw_0.05 | M2_chinese | 0.075/0.216/0.510 | derived | not_derived |
| brd_raw_0.05 | M3_codellama | 0.045/0.166/0.441 | derived | derived |
| brd_raw_0.05 | M4_sheared_2_7b | 0.052/0.159/0.401 | derived | derived |
| brd_raw_0.05 | M5_llama1_7b | 0.069/0.208/0.401 | derived | is_ceiling |
| brd_raw_0.05 | M6_qwen2_5_7b | 0.331/0.648/0.865 | derived | not_derived |
| brd_raw_0.05 | M7_llama3_8b | 0.922/0.978/0.992 | not_derived | not_derived |
| brd_raw_0.05 | M8_mpt_7b | 0.931/0.983/0.994 | not_derived | not_derived |

On `tok_raw_0.05`, far-only labels Llama-1 and Qwen2.5 derived. Llama-3 and MPT stay not derived. The ceiling rule labels none of those three derived, and labels all four positives derived.

Block ranges still overlap. Chinese std FVU runs up to 0.872 and Llama-1 starts at 0.198. The Wilcoxon call is a paired shift, not a separation of every block.
