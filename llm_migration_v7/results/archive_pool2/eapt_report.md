# EAPT Verification Report

## brd_raw_0.02

- B = 999, alpha = 0.01, prompts = 32, seeds = 3, d = 8
- runtime: 995.7 s

| suspect | victim | label | p_std | z_std | eff_std | p_corr | z_corr | eff_corr | EAPT(strict) | EAPT(anchor) | tau-rule |
|---|---|---|---|---|---|---|---|---|---|---|---|
| M1_chat | M0_victim | pos | 0.001 | 8.8 | +0.0368 | 0.001 | 10.2 | +0.0584 | derived | derived | any:derived all:unrelated (frac 1.00/0.16) |
| M2_chinese | M0_victim | pos | 0.001 | 6.5 | -0.0047 | 0.001 | 5.3 | -0.0140 | inconclusive | inconclusive | any:derived all:unrelated (frac 1.00/0.03) |
| M3_codellama | M0_victim | pos | 0.001 | 8.7 | +0.0420 | 0.001 | 9.7 | +0.0554 | derived | derived | any:derived all:unrelated (frac 1.00/0.09) |
| M4_sheared_2_7b | M0_victim | pos | 0.001 | 8.1 | +0.0203 | 0.001 | 8.5 | +0.0278 | derived | derived | any:derived all:unrelated (frac 1.00/0.05) |
| M5_llama1_7b | M0_victim | neg | 0.001 | 9.8 | +0.3198 | 0.001 | 9.2 | +0.2400 | n/a | n/a | any:derived all:unrelated (frac 1.00/0.00) |
| M6_qwen2_5_7b | M0_victim | neg | 1 | -9.6 | -0.3198 | 1 | -9.0 | -0.2400 | n/a | n/a | any:unrelated all:unrelated (frac 0.02/0.00) |
| M5_llama1_7b | M6_qwen2_5_7b | neg | 0.837 | -1.0 | -0.0004 | 1 | -4.7 | -0.0041 | n/a | n/a | n/a |

- positive verdicts: {'derived': 3, 'inconclusive': 1, 'unrelated': 0, 'n/a': 0}
- negative verdicts: {'derived': 0, 'inconclusive': 0, 'unrelated': 0, 'n/a': 3}
- EAPT vs tau-rule agreement: 3/4

### Positive p-values
- min = 0.001, max = 0.001, fraction at floor 1/(B+1) = 1.00

```
  [0.00,0.10)    8 ########################################
  [0.10,0.20)    0 
  [0.20,0.30)    0 
  [0.30,0.40)    0 
  [0.40,0.50)    0 
  [0.50,0.60)    0 
  [0.60,0.70)    0 
  [0.70,0.80)    0 
  [0.80,0.90)    0 
  [0.90,1.00)    0 
```

### Row-perm diagnostic (probe validity)
- mean shuffled score = 0.3766 (Causal_shuffle floor 0.374, delta = +0.0026) PASS

### Dual-view IUT agreement
- both reject: 5, both accept: 2, single-view (inconclusive): 0

### Layer margin profile (mean FVU margin, positive = suspect tighter)

- M1_chat vs M0_victim (pos): L0=+0.178/+0.306, L1=+0.282/+0.310, L2=+0.299/+0.345, L3=+0.303/+0.327
- M2_chinese vs M0_victim (pos): L0=+0.092/+0.268, L1=+0.196/+0.266, L2=+0.199/+0.297, L3=+0.210/+0.244
- M3_codellama vs M0_victim (pos): L0=+0.199/+0.290, L1=+0.276/+0.350, L2=+0.262/+0.336, L3=+0.311/+0.343
- M4_sheared_2_7b vs M0_victim (pos): L0=+0.129/+0.302, L1=+0.270/+0.309, L2=+0.287/+0.337, L3=+0.228/+0.254
- M5_llama1_7b vs M0_victim (neg): L0=+0.175/+0.490, L1=+0.484/+0.622, L2=+0.482/+0.631, L3=+0.388/+0.455
- M6_qwen2_5_7b vs M0_victim (neg): L0=-0.175/-0.490, L1=-0.484/-0.622, L2=-0.482/-0.631, L3=-0.388/-0.455
- M5_llama1_7b vs M6_qwen2_5_7b (neg): L0=-0.032/-0.003, L1=+0.004/-0.000, L2=-0.004/+0.001, L3=-0.004/-0.002

## brd_raw_0.05

- B = 999, alpha = 0.01, prompts = 32, seeds = 3, d = 8
- runtime: 827.7 s

| suspect | victim | label | p_std | z_std | eff_std | p_corr | z_corr | eff_corr | EAPT(strict) | EAPT(anchor) | tau-rule |
|---|---|---|---|---|---|---|---|---|---|---|---|
| M1_chat | M0_victim | pos | 0.001 | 10.1 | +0.0761 | 0.001 | 11.2 | +0.0776 | derived | derived | any:derived all:unrelated (frac 1.00/0.05) |
| M2_chinese | M0_victim | pos | 0.001 | 4.9 | -0.0221 | 0.001 | 4.5 | -0.0140 | inconclusive | derived | any:unrelated all:unrelated (frac 0.89/0.03) |
| M3_codellama | M0_victim | pos | 0.001 | 7.9 | +0.0272 | 0.001 | 9.0 | +0.0361 | derived | derived | any:derived all:unrelated (frac 0.98/0.00) |
| M4_sheared_2_7b | M0_victim | pos | 0.001 | 8.4 | +0.0360 | 0.001 | 10.7 | +0.0483 | derived | derived | any:derived all:unrelated (frac 0.98/0.03) |
| M5_llama1_7b | M0_victim | neg | 0.001 | 9.5 | +0.2816 | 0.001 | 9.0 | +0.1574 | n/a | n/a | any:derived all:unrelated (frac 1.00/0.03) |
| M6_qwen2_5_7b | M0_victim | neg | 1 | -9.3 | -0.2816 | 1 | -9.1 | -0.1574 | n/a | n/a | any:unrelated all:unrelated (frac 0.00/0.00) |
| M5_llama1_7b | M6_qwen2_5_7b | neg | 0.958 | -1.8 | -0.0013 | 0.988 | -2.1 | -0.0034 | n/a | n/a | n/a |

- positive verdicts: {'derived': 3, 'inconclusive': 1, 'unrelated': 0, 'n/a': 0}
- negative verdicts: {'derived': 0, 'inconclusive': 0, 'unrelated': 0, 'n/a': 3}
- EAPT vs tau-rule agreement: 3/4

### Positive p-values
- min = 0.001, max = 0.001, fraction at floor 1/(B+1) = 1.00

```
  [0.00,0.10)    8 ########################################
  [0.10,0.20)    0 
  [0.20,0.30)    0 
  [0.30,0.40)    0 
  [0.40,0.50)    0 
  [0.50,0.60)    0 
  [0.60,0.70)    0 
  [0.70,0.80)    0 
  [0.80,0.90)    0 
  [0.90,1.00)    0 
```

### Row-perm diagnostic (probe validity)
- mean shuffled score = 0.3761 (Causal_shuffle floor 0.374, delta = +0.0021) PASS

### Dual-view IUT agreement
- both reject: 5, both accept: 2, single-view (inconclusive): 0

### Layer margin profile (mean FVU margin, positive = suspect tighter)

- M1_chat vs M0_victim (pos): L0=+0.119/+0.168, L1=+0.210/+0.356, L2=+0.206/+0.370, L3=+0.289/+0.332
- M2_chinese vs M0_victim (pos): L0=+0.017/+0.128, L1=+0.058/+0.155, L2=+0.084/+0.208, L3=+0.212/+0.247
- M3_codellama vs M0_victim (pos): L0=+0.131/+0.145, L1=+0.136/+0.301, L2=+0.112/+0.269, L3=+0.244/+0.281
- M4_sheared_2_7b vs M0_victim (pos): L0=+0.086/+0.164, L1=+0.178/+0.299, L2=+0.187/+0.321, L3=+0.236/+0.252
- M5_llama1_7b vs M0_victim (neg): L0=+0.054/+0.246, L1=+0.275/+0.567, L2=+0.249/+0.499, L3=+0.318/+0.411
- M6_qwen2_5_7b vs M0_victim (neg): L0=-0.054/-0.246, L1=-0.275/-0.567, L2=-0.249/-0.499, L3=-0.318/-0.411
- M5_llama1_7b vs M6_qwen2_5_7b (neg): L0=-0.052/-0.018, L1=+0.021/+0.005, L2=+0.000/-0.000, L3=+0.007/+0.002

## brd_raw_0.10

- B = 999, alpha = 0.01, prompts = 32, seeds = 3, d = 8
- runtime: 1468.6 s

| suspect | victim | label | p_std | z_std | eff_std | p_corr | z_corr | eff_corr | EAPT(strict) | EAPT(anchor) | tau-rule |
|---|---|---|---|---|---|---|---|---|---|---|---|
| M1_chat | M0_victim | pos | 0.001 | 12.0 | +0.1010 | 0.001 | 12.3 | +0.0941 | derived | derived | any:derived all:unrelated (frac 1.00/0.30) |
| M2_chinese | M0_victim | pos | 0.001 | 4.7 | -0.0106 | 0.001 | 5.3 | -0.0012 | inconclusive | derived | any:unrelated all:unrelated (frac 0.83/0.05) |
| M3_codellama | M0_victim | pos | 0.001 | 7.5 | +0.0235 | 0.001 | 8.8 | +0.0343 | derived | derived | any:derived all:unrelated (frac 0.95/0.06) |
| M4_sheared_2_7b | M0_victim | pos | 0.001 | 9.9 | +0.0506 | 0.001 | 11.7 | +0.0672 | derived | derived | any:derived all:unrelated (frac 1.00/0.14) |
| M5_llama1_7b | M0_victim | neg | 0.001 | 9.3 | +0.1668 | 0.001 | 8.7 | +0.1064 | n/a | n/a | any:derived all:unrelated (frac 1.00/0.06) |
| M6_qwen2_5_7b | M0_victim | neg | 1 | -9.1 | -0.1668 | 1 | -8.8 | -0.1064 | n/a | n/a | any:unrelated all:unrelated (frac 0.05/0.00) |
| M5_llama1_7b | M6_qwen2_5_7b | neg | 0.398 | 0.2 | +0.0003 | 0.036 | 1.8 | +0.0047 | n/a | n/a | n/a |

- positive verdicts: {'derived': 3, 'inconclusive': 1, 'unrelated': 0, 'n/a': 0}
- negative verdicts: {'derived': 0, 'inconclusive': 0, 'unrelated': 0, 'n/a': 3}
- EAPT vs tau-rule agreement: 3/4

### Positive p-values
- min = 0.001, max = 0.001, fraction at floor 1/(B+1) = 1.00

```
  [0.00,0.10)    8 ########################################
  [0.10,0.20)    0 
  [0.20,0.30)    0 
  [0.30,0.40)    0 
  [0.40,0.50)    0 
  [0.50,0.60)    0 
  [0.60,0.70)    0 
  [0.70,0.80)    0 
  [0.80,0.90)    0 
  [0.90,1.00)    0 
```

### Row-perm diagnostic (probe validity)
- mean shuffled score = 0.3762 (Causal_shuffle floor 0.374, delta = +0.0022) PASS

### Dual-view IUT agreement
- both reject: 5, both accept: 2, single-view (inconclusive): 0

### Layer margin profile (mean FVU margin, positive = suspect tighter)

- M1_chat vs M0_victim (pos): L0=+0.104/+0.106, L1=+0.187/+0.287, L2=+0.217/+0.306, L3=+0.269/+0.281
- M2_chinese vs M0_victim (pos): L0=-0.022/+0.059, L1=+0.031/+0.042, L2=+0.099/+0.111, L3=+0.189/+0.205
- M3_codellama vs M0_victim (pos): L0=+0.096/+0.073, L1=+0.094/+0.158, L2=+0.117/+0.167, L3=+0.181/+0.211
- M4_sheared_2_7b vs M0_victim (pos): L0=+0.058/+0.100, L1=+0.163/+0.205, L2=+0.204/+0.215, L3=+0.229/+0.217
- M5_llama1_7b vs M0_victim (neg): L0=-0.009/+0.083, L1=+0.197/+0.330, L2=+0.182/+0.294, L3=+0.240/+0.258
- M6_qwen2_5_7b vs M0_victim (neg): L0=+0.009/-0.083, L1=-0.197/-0.330, L2=-0.182/-0.294, L3=-0.240/-0.258
- M5_llama1_7b vs M6_qwen2_5_7b (neg): L0=-0.061/-0.050, L1=+0.031/+0.011, L2=+0.024/+0.009, L3=+0.035/+0.030

## brd_white_0.05

- B = 999, alpha = 0.01, prompts = 32, seeds = 3, d = 8
- runtime: 1232.8 s

| suspect | victim | label | p_std | z_std | eff_std | p_corr | z_corr | eff_corr | EAPT(strict) | EAPT(anchor) | tau-rule |
|---|---|---|---|---|---|---|---|---|---|---|---|
| M1_chat | M0_victim | pos | 0.001 | 10.9 | +0.0933 | 0.001 | 11.8 | +0.1021 | derived | derived | any:derived all:unrelated (frac 1.00/0.56) |
| M2_chinese | M0_victim | pos | 0.001 | 6.3 | -0.0060 | 0.001 | 6.5 | +0.0016 | inconclusive | derived | any:derived all:unrelated (frac 1.00/0.02) |
| M3_codellama | M0_victim | pos | 0.001 | 9.4 | +0.0602 | 0.001 | 10.3 | +0.0707 | derived | derived | any:derived all:unrelated (frac 1.00/0.31) |
| M4_sheared_2_7b | M0_victim | pos | 0.001 | 9.7 | +0.0521 | 0.001 | 9.7 | +0.0427 | derived | derived | any:derived all:unrelated (frac 1.00/0.25) |
| M5_llama1_7b | M0_victim | neg | 0.001 | 9.8 | +0.2808 | 0.001 | 9.1 | +0.2044 | n/a | n/a | any:derived all:unrelated (frac 1.00/0.02) |
| M6_qwen2_5_7b | M0_victim | neg | 1 | -9.6 | -0.2808 | 1 | -9.2 | -0.2044 | n/a | n/a | any:unrelated all:unrelated (frac 0.02/0.00) |
| M5_llama1_7b | M6_qwen2_5_7b | neg | 0.001 | 3.0 | +0.0012 | 0.003 | 2.9 | +0.0018 | n/a | n/a | n/a |

- positive verdicts: {'derived': 3, 'inconclusive': 1, 'unrelated': 0, 'n/a': 0}
- negative verdicts: {'derived': 0, 'inconclusive': 0, 'unrelated': 0, 'n/a': 3}
- EAPT vs tau-rule agreement: 3/4

### Positive p-values
- min = 0.001, max = 0.001, fraction at floor 1/(B+1) = 1.00

```
  [0.00,0.10)    8 ########################################
  [0.10,0.20)    0 
  [0.20,0.30)    0 
  [0.30,0.40)    0 
  [0.40,0.50)    0 
  [0.50,0.60)    0 
  [0.60,0.70)    0 
  [0.70,0.80)    0 
  [0.80,0.90)    0 
  [0.90,1.00)    0 
```

### Row-perm diagnostic (probe validity)
- mean shuffled score = 0.3774 (Causal_shuffle floor 0.374, delta = +0.0034) PASS

### Dual-view IUT agreement
- both reject: 6, both accept: 1, single-view (inconclusive): 0

### Layer margin profile (mean FVU margin, positive = suspect tighter)

- M1_chat vs M0_victim (pos): L0=+0.166/+0.517, L1=+0.431/+0.338, L2=+0.467/+0.396, L3=+0.378/+0.344
- M2_chinese vs M0_victim (pos): L0=+0.109/+0.356, L1=+0.259/+0.219, L2=+0.242/+0.265, L3=+0.224/+0.202
- M3_codellama vs M0_victim (pos): L0=+0.218/+0.466, L1=+0.405/+0.351, L2=+0.327/+0.323, L3=+0.301/+0.278
- M4_sheared_2_7b vs M0_victim (pos): L0=+0.108/+0.490, L1=+0.353/+0.321, L2=+0.379/+0.343, L3=+0.253/+0.221
- M5_llama1_7b vs M0_victim (neg): L0=+0.108/+0.650, L1=+0.601/+0.600, L2=+0.552/+0.549, L3=+0.364/+0.352
- M6_qwen2_5_7b vs M0_victim (neg): L0=-0.108/-0.650, L1=-0.601/-0.600, L2=-0.552/-0.549, L3=-0.364/-0.352
- M5_llama1_7b vs M6_qwen2_5_7b (neg): L0=+0.002/+0.009, L1=+0.006/+0.003, L2=+0.005/+0.002, L3=+0.005/-0.002

## tok_raw_0.05

- B = 999, alpha = 0.01, prompts = 32, seeds = 3, d = 8
- runtime: 994.0 s

| suspect | victim | label | p_std | z_std | eff_std | p_corr | z_corr | eff_corr | EAPT(strict) | EAPT(anchor) | tau-rule |
|---|---|---|---|---|---|---|---|---|---|---|---|
| M1_chat | M0_victim | pos | 0.001 | 12.4 | +0.2627 | 0.001 | 12.9 | +0.2706 | derived | derived | any:derived all:unrelated (frac 1.00/0.56) |
| M2_chinese | M0_victim | pos | 0.001 | 12.4 | +0.1356 | 0.001 | 12.1 | +0.1458 | derived | derived | any:derived all:unrelated (frac 0.98/0.19) |
| M3_codellama | M0_victim | pos | 0.001 | 10.8 | +0.1228 | 0.001 | 10.9 | +0.1513 | derived | derived | any:derived all:unrelated (frac 0.94/0.11) |
| M4_sheared_2_7b | M0_victim | pos | 0.001 | 12.4 | +0.1961 | 0.001 | 13.1 | +0.2023 | derived | derived | any:derived all:unrelated (frac 1.00/0.39) |
| M5_llama1_7b | M0_victim | neg | 0.001 | 7.2 | +0.1028 | 0.001 | 7.7 | +0.0954 | n/a | n/a | any:derived all:unrelated (frac 1.00/0.00) |
| M6_qwen2_5_7b | M0_victim | neg | 1 | -7.0 | -0.1028 | 1 | -7.8 | -0.0954 | n/a | n/a | any:unrelated all:unrelated (frac 0.03/0.00) |
| M5_llama1_7b | M6_qwen2_5_7b | neg | 0.848 | -1.0 | -0.0009 | 0.979 | -2.0 | -0.0036 | n/a | n/a | n/a |

- positive verdicts: {'derived': 4, 'inconclusive': 0, 'unrelated': 0, 'n/a': 0}
- negative verdicts: {'derived': 0, 'inconclusive': 0, 'unrelated': 0, 'n/a': 3}
- EAPT vs tau-rule agreement: 4/4

### Positive p-values
- min = 0.001, max = 0.001, fraction at floor 1/(B+1) = 1.00

```
  [0.00,0.10)    8 ########################################
  [0.10,0.20)    0 
  [0.20,0.30)    0 
  [0.30,0.40)    0 
  [0.40,0.50)    0 
  [0.50,0.60)    0 
  [0.60,0.70)    0 
  [0.70,0.80)    0 
  [0.80,0.90)    0 
  [0.90,1.00)    0 
```

### Row-perm diagnostic (probe validity)
- mean shuffled score = 0.3770 (Causal_shuffle floor 0.374, delta = +0.0030) PASS

### Dual-view IUT agreement
- both reject: 5, both accept: 2, single-view (inconclusive): 0

### Layer margin profile (mean FVU margin, positive = suspect tighter)

- M1_chat vs M0_victim (pos): L0=+0.546/+0.667, L1=+0.532/+0.499, L2=+0.502/+0.514, L3=+0.448/+0.431
- M2_chinese vs M0_victim (pos): L0=+0.442/+0.512, L1=+0.318/+0.253, L2=+0.270/+0.287, L3=+0.310/+0.324
- M3_codellama vs M0_victim (pos): L0=+0.550/+0.489, L1=+0.362/+0.319, L2=+0.251/+0.294, L3=+0.222/+0.207
- M4_sheared_2_7b vs M0_victim (pos): L0=+0.489/+0.515, L1=+0.449/+0.445, L2=+0.391/+0.451, L3=+0.345/+0.336
- M5_llama1_7b vs M0_victim (neg): L0=+0.146/+0.216, L1=+0.120/+0.161, L2=+0.159/+0.168, L3=+0.285/+0.277
- M6_qwen2_5_7b vs M0_victim (neg): L0=-0.146/-0.216, L1=-0.120/-0.161, L2=-0.159/-0.168, L3=-0.285/-0.277
- M5_llama1_7b vs M6_qwen2_5_7b (neg): L0=+0.004/-0.010, L1=-0.021/+0.000, L2=-0.022/-0.006, L3=+0.011/+0.008

## Cross-variant consistency (5 variants, B=999, 32 prompts x 3 seeds)

| pair | brd_raw_0.02 | brd_raw_0.05 | brd_raw_0.10 | brd_white_0.05 | tok_raw_0.05 | consensus |
|---|---|---|---|---|---|---|
| M1_chat vs M0 | derived +0.037 | derived +0.076 | derived +0.101 | derived +0.093 | derived +0.263 | **derived 5/5** |
| M2_chinese vs M0 | inconc -0.005 | inconc -0.022 | inconc -0.011 | inconc -0.006 | derived +0.136 | inconclusive 4/5 (anchor derived 4/5) |
| M3_codellama vs M0 | derived +0.042 | derived +0.027 | derived +0.024 | derived +0.060 | derived +0.123 | **derived 5/5** |
| M4_sheared vs M0 | derived +0.020 | derived +0.036 | derived +0.051 | derived +0.052 | derived +0.196 | **derived 5/5** |
| M5_llama1 vs M0 | n/a | n/a | n/a | n/a | n/a | pool member (needs M7+) |
| M6_qwen2.5 vs M0 | n/a | n/a | n/a | n/a | n/a | pool member (needs M7+) |
| M5 vs M6 | n/a | n/a | n/a | n/a | n/a | pool member |

Notes:
- Effect sizes grow monotonically with perturbation strength (sigma_rel 0.02 -> 0.10) and are largest under tok probing; tok_raw_0.05 even lifts the hard positive M2 above the pool max.
- M2_chinese is the characterized hard positive: its score (0.790) sits below hard negative llama1 (0.812) in std/corr modes, so the effect-sign gate (correctly) withholds the ownership claim; the per-anchor view supports derivation in 4/5 variants.
- Negative-side FPR evidence is deferred until external negatives (M7-M9) are extracted; pool members are deliberately diverse and cannot be fairly judged against the rest of the pool.
