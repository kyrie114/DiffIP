# EAPT Verification Report

## brd_raw_0.02

- B = 999, alpha = 0.01, prompts = 32, seeds = 3, d = 8
- runtime: 607.9 s

| suspect | victim | label | p_std | z_std | eff_std | p_corr | z_corr | eff_corr | EAPT(strict) | EAPT(anchor) | tau-rule |
|---|---|---|---|---|---|---|---|---|---|---|---|
| M1_chat | M0_victim | pos | 0.001 | 13.6 | +0.0368 | 0.001 | 14.2 | +0.0584 | derived | derived | derived (12 dirs, flagged 0.75) |
| M2_chinese | M0_victim | pos | 0.001 | 11.9 | -0.0047 | 0.001 | 10.1 | -0.0140 | inconclusive | derived | derived (12 dirs, flagged 0.75) |
| M3_codellama | M0_victim | pos | 0.001 | 13.3 | +0.0420 | 0.001 | 13.4 | +0.0554 | derived | derived | derived (12 dirs, flagged 0.75) |
| M4_sheared_2_7b | M0_victim | pos | 0.001 | 12.8 | +0.0203 | 0.001 | 13.1 | +0.0278 | derived | derived | derived (12 dirs, flagged 0.75) |
| M5_llama1_7b | M0_victim | neg | 0.001 | 17.1 | +0.3198 | 0.001 | 16.0 | +0.2400 | derived | derived | derived (6 dirs, flagged 1.00) |
| M6_qwen2_5_7b | M0_victim | neg | 1 | -4.2 | -0.3198 | 0.965 | -1.8 | -0.2400 | unrelated | unrelated | unrelated (6 dirs, flagged 0.33) |
| M7_llama3_8b | M0_victim | neg | 1 | -6.0 | -0.3767 | 1 | -6.8 | -0.3830 | unrelated | unrelated | unrelated (6 dirs, flagged 0.00) |
| M8_mpt_7b | M0_victim | neg | 1 | -6.3 | -0.3785 | 1 | -7.2 | -0.3867 | unrelated | unrelated | unrelated (6 dirs, flagged 0.00) |
| M5_llama1_7b | M6_qwen2_5_7b | neg | 0.001 | 8.7 | -0.0004 | 0.001 | 7.3 | -0.0041 | inconclusive | derived | n/a |

- positive verdicts: {'derived': 3, 'inconclusive': 1, 'unrelated': 0, 'n/a': 0}
- negative verdicts: {'derived': 1, 'inconclusive': 1, 'unrelated': 3, 'n/a': 0}
- TPR (derived / testable positives) = 0.750
- FPR (derived / testable negatives) = 0.200
- EAPT vs tau-rule agreement: 7/8

### Negative p-values vs U(0,1)
- KS statistic = 0.5650, p_KS = 0.0015 (FAIL at 0.05)

```
  [0.00,0.10)    4 ###########################
  [0.10,0.20)    0 
  [0.20,0.30)    0 
  [0.30,0.40)    0 
  [0.40,0.50)    0 
  [0.50,0.60)    0 
  [0.60,0.70)    0 
  [0.70,0.80)    0 
  [0.80,0.90)    0 
  [0.90,1.00)    6 ########################################
```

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
- both reject: 6, both accept: 3, single-view (inconclusive): 0

### Layer margin profile (mean FVU margin, positive = suspect tighter)

- M1_chat vs M0_victim (pos): L0=+0.402/+0.636, L1=+0.598/+0.490, L2=+0.597/+0.529, L3=+0.483/+0.465
- M2_chinese vs M0_victim (pos): L0=+0.316/+0.598, L1=+0.511/+0.447, L2=+0.496/+0.482, L3=+0.389/+0.382
- M3_codellama vs M0_victim (pos): L0=+0.422/+0.621, L1=+0.592/+0.531, L2=+0.560/+0.520, L3=+0.490/+0.481
- M4_sheared_2_7b vs M0_victim (pos): L0=+0.353/+0.633, L1=+0.586/+0.490, L2=+0.584/+0.522, L3=+0.407/+0.392
- M5_llama1_7b vs M0_victim (neg): L0=+0.415/+0.768, L1=+0.744/+0.656, L2=+0.718/+0.667, L3=+0.498/+0.487
- M6_qwen2_5_7b vs M0_victim (neg): L0=+0.182/+0.115, L1=+0.099/-0.174, L2=+0.075/-0.175, L3=-0.020/-0.120
- M7_llama3_8b vs M0_victim (neg): L0=-0.289/-0.436, L1=-0.417/-0.242, L2=-0.390/-0.243, L3=-0.233/-0.177
- M8_mpt_7b vs M0_victim (neg): L0=-0.308/-0.446, L1=-0.426/-0.240, L2=-0.402/-0.248, L3=-0.245/-0.190
- M5_llama1_7b vs M6_qwen2_5_7b (neg): L0=+0.141/+0.168, L1=+0.074/+0.017, L2=+0.067/+0.019, L3=+0.035/+0.017

## brd_raw_0.05

- B = 999, alpha = 0.01, prompts = 32, seeds = 3, d = 8
- runtime: 703.9 s

| suspect | victim | label | p_std | z_std | eff_std | p_corr | z_corr | eff_corr | EAPT(strict) | EAPT(anchor) | tau-rule |
|---|---|---|---|---|---|---|---|---|---|---|---|
| M1_chat | M0_victim | pos | 0.001 | 14.3 | +0.0761 | 0.001 | 14.1 | +0.0776 | derived | derived | derived (12 dirs, flagged 0.75) |
| M2_chinese | M0_victim | pos | 0.001 | 10.4 | -0.0221 | 0.001 | 9.3 | -0.0140 | inconclusive | derived | derived (12 dirs, flagged 0.50) |
| M3_codellama | M0_victim | pos | 0.001 | 12.0 | +0.0272 | 0.001 | 12.1 | +0.0361 | derived | derived | derived (12 dirs, flagged 0.75) |
| M4_sheared_2_7b | M0_victim | pos | 0.001 | 13.0 | +0.0360 | 0.001 | 13.0 | +0.0483 | derived | derived | derived (12 dirs, flagged 0.75) |
| M5_llama1_7b | M0_victim | neg | 0.001 | 16.6 | +0.2816 | 0.001 | 14.9 | +0.1574 | derived | derived | derived (6 dirs, flagged 1.00) |
| M6_qwen2_5_7b | M0_victim | neg | 0.984 | -2.0 | -0.2816 | 0.023 | 2.1 | -0.1574 | unrelated | unrelated | unrelated (6 dirs, flagged 0.33) |
| M7_llama3_8b | M0_victim | neg | 1 | -7.0 | -0.4351 | 1 | -8.1 | -0.4141 | unrelated | unrelated | unrelated (6 dirs, flagged 0.00) |
| M8_mpt_7b | M0_victim | neg | 1 | -7.1 | -0.4370 | 1 | -8.7 | -0.4176 | unrelated | unrelated | unrelated (6 dirs, flagged 0.00) |
| M5_llama1_7b | M6_qwen2_5_7b | neg | 0.001 | 9.0 | -0.0013 | 0.001 | 9.1 | -0.0034 | inconclusive | derived | n/a |

- positive verdicts: {'derived': 3, 'inconclusive': 1, 'unrelated': 0, 'n/a': 0}
- negative verdicts: {'derived': 1, 'inconclusive': 1, 'unrelated': 3, 'n/a': 0}
- TPR (derived / testable positives) = 0.750
- FPR (derived / testable negatives) = 0.200
- EAPT vs tau-rule agreement: 7/8

### Negative p-values vs U(0,1)
- KS statistic = 0.4840, p_KS = 0.0112 (FAIL at 0.05)

```
  [0.00,0.10)    5 ########################################
  [0.10,0.20)    0 
  [0.20,0.30)    0 
  [0.30,0.40)    0 
  [0.40,0.50)    0 
  [0.50,0.60)    0 
  [0.60,0.70)    0 
  [0.70,0.80)    0 
  [0.80,0.90)    0 
  [0.90,1.00)    5 ########################################
```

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
- both reject: 6, both accept: 3, single-view (inconclusive): 0

### Layer margin profile (mean FVU margin, positive = suspect tighter)

- M1_chat vs M0_victim (pos): L0=+0.408/+0.571, L1=+0.578/+0.603, L2=+0.559/+0.618, L3=+0.538/+0.536
- M2_chinese vs M0_victim (pos): L0=+0.307/+0.531, L1=+0.426/+0.402, L2=+0.437/+0.455, L3=+0.461/+0.451
- M3_codellama vs M0_victim (pos): L0=+0.421/+0.548, L1=+0.504/+0.547, L2=+0.465/+0.516, L3=+0.493/+0.485
- M4_sheared_2_7b vs M0_victim (pos): L0=+0.375/+0.567, L1=+0.547/+0.546, L2=+0.540/+0.568, L3=+0.484/+0.456
- M5_llama1_7b vs M0_victim (neg): L0=+0.422/+0.702, L1=+0.674/+0.706, L2=+0.637/+0.662, L3=+0.544/+0.546
- M6_qwen2_5_7b vs M0_victim (neg): L0=+0.350/+0.374, L1=+0.308/-0.049, L2=+0.304/-0.003, L3=+0.120/-0.002
- M7_llama3_8b vs M0_victim (neg): L0=-0.377/-0.532, L1=-0.486/-0.329, L2=-0.466/-0.328, L3=-0.326/-0.266
- M8_mpt_7b vs M0_victim (neg): L0=-0.395/-0.544, L1=-0.496/-0.328, L2=-0.475/-0.331, L3=-0.337/-0.279
- M5_llama1_7b vs M6_qwen2_5_7b (neg): L0=+0.269/+0.285, L1=+0.270/+0.060, L2=+0.244/+0.054, L3=+0.155/+0.083

## brd_raw_0.10

- B = 999, alpha = 0.01, prompts = 32, seeds = 3, d = 8
- runtime: 755.2 s

| suspect | victim | label | p_std | z_std | eff_std | p_corr | z_corr | eff_corr | EAPT(strict) | EAPT(anchor) | tau-rule |
|---|---|---|---|---|---|---|---|---|---|---|---|
| M1_chat | M0_victim | pos | 0.001 | 15.0 | +0.1010 | 0.001 | 14.7 | +0.0941 | derived | derived | derived (12 dirs, flagged 0.75) |
| M2_chinese | M0_victim | pos | 0.001 | 10.0 | -0.0106 | 0.001 | 9.5 | -0.0012 | inconclusive | derived | derived (12 dirs, flagged 0.50) |
| M3_codellama | M0_victim | pos | 0.001 | 11.1 | +0.0235 | 0.001 | 11.6 | +0.0343 | derived | derived | derived (12 dirs, flagged 0.58) |
| M4_sheared_2_7b | M0_victim | pos | 0.001 | 12.9 | +0.0506 | 0.001 | 13.3 | +0.0672 | derived | derived | derived (12 dirs, flagged 0.58) |
| M5_llama1_7b | M0_victim | neg | 0.001 | 15.5 | +0.1668 | 0.001 | 13.8 | +0.1064 | derived | derived | derived (6 dirs, flagged 0.67) |
| M6_qwen2_5_7b | M0_victim | neg | 0.074 | 1.5 | -0.1668 | 0.001 | 3.8 | -0.1064 | inconclusive | inconclusive | unrelated (6 dirs, flagged 0.33) |
| M7_llama3_8b | M0_victim | neg | 1 | -8.1 | -0.4058 | 1 | -8.5 | -0.3757 | unrelated | unrelated | unrelated (6 dirs, flagged 0.00) |
| M8_mpt_7b | M0_victim | neg | 1 | -8.2 | -0.4081 | 1 | -9.0 | -0.3793 | unrelated | unrelated | unrelated (6 dirs, flagged 0.00) |
| M5_llama1_7b | M6_qwen2_5_7b | neg | 0.001 | 9.4 | +0.0003 | 0.001 | 9.9 | +0.0047 | derived | derived | n/a |

- positive verdicts: {'derived': 3, 'inconclusive': 1, 'unrelated': 0, 'n/a': 0}
- negative verdicts: {'derived': 2, 'inconclusive': 1, 'unrelated': 2, 'n/a': 0}
- TPR (derived / testable positives) = 0.750
- FPR (derived / testable negatives) = 0.400
- EAPT vs tau-rule agreement: 6/8

### Negative p-values vs U(0,1)
- KS statistic = 0.5260, p_KS = 0.0042 (FAIL at 0.05)

```
  [0.00,0.10)    6 ########################################
  [0.10,0.20)    0 
  [0.20,0.30)    0 
  [0.30,0.40)    0 
  [0.40,0.50)    0 
  [0.50,0.60)    0 
  [0.60,0.70)    0 
  [0.70,0.80)    0 
  [0.80,0.90)    0 
  [0.90,1.00)    4 ###########################
```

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
- both reject: 6, both accept: 2, single-view (inconclusive): 1

### Layer margin profile (mean FVU margin, positive = suspect tighter)

- M1_chat vs M0_victim (pos): L0=+0.413/+0.540, L1=+0.547/+0.581, L2=+0.528/+0.591, L3=+0.515/+0.485
- M2_chinese vs M0_victim (pos): L0=+0.287/+0.493, L1=+0.391/+0.337, L2=+0.410/+0.396, L3=+0.435/+0.408
- M3_codellama vs M0_victim (pos): L0=+0.405/+0.508, L1=+0.455/+0.452, L2=+0.428/+0.452, L3=+0.427/+0.414
- M4_sheared_2_7b vs M0_victim (pos): L0=+0.366/+0.534, L1=+0.523/+0.499, L2=+0.515/+0.499, L3=+0.475/+0.420
- M5_llama1_7b vs M0_victim (neg): L0=+0.406/+0.635, L1=+0.612/+0.612, L2=+0.536/+0.576, L3=+0.488/+0.443
- M6_qwen2_5_7b vs M0_victim (neg): L0=+0.418/+0.524, L1=+0.350/+0.173, L2=+0.293/+0.184, L3=+0.168/+0.099
- M7_llama3_8b vs M0_victim (neg): L0=-0.403/-0.575, L1=-0.475/-0.392, L2=-0.409/-0.375, L3=-0.322/-0.264
- M8_mpt_7b vs M0_victim (neg): L0=-0.421/-0.584, L1=-0.486/-0.394, L2=-0.419/-0.385, L3=-0.334/-0.278
- M5_llama1_7b vs M6_qwen2_5_7b (neg): L0=+0.337/+0.392, L1=+0.385/+0.112, L2=+0.361/+0.102, L3=+0.269/+0.200

## brd_white_0.05

- B = 999, alpha = 0.01, prompts = 32, seeds = 3, d = 8
- runtime: 516.0 s

| suspect | victim | label | p_std | z_std | eff_std | p_corr | z_corr | eff_corr | EAPT(strict) | EAPT(anchor) | tau-rule |
|---|---|---|---|---|---|---|---|---|---|---|---|
| M1_chat | M0_victim | pos | 0.001 | 15.8 | +0.0933 | 0.001 | 16.8 | +0.1021 | derived | derived | derived (12 dirs, flagged 0.75) |
| M2_chinese | M0_victim | pos | 0.001 | 11.8 | -0.0060 | 0.001 | 11.1 | +0.0016 | inconclusive | derived | derived (12 dirs, flagged 0.75) |
| M3_codellama | M0_victim | pos | 0.001 | 14.3 | +0.0602 | 0.001 | 14.9 | +0.0707 | derived | derived | derived (12 dirs, flagged 0.75) |
| M4_sheared_2_7b | M0_victim | pos | 0.001 | 14.4 | +0.0521 | 0.001 | 15.0 | +0.0427 | derived | derived | derived (12 dirs, flagged 0.75) |
| M5_llama1_7b | M0_victim | neg | 0.001 | 17.0 | +0.2806 | 0.001 | 16.1 | +0.2044 | derived | derived | derived (6 dirs, flagged 1.00) |
| M6_qwen2_5_7b | M0_victim | neg | 1 | -5.1 | -0.2808 | 1 | -4.6 | -0.2044 | unrelated | unrelated | unrelated (6 dirs, flagged 0.00) |
| M7_llama3_8b | M0_victim | neg | 1 | -5.6 | -0.2937 | 1 | -5.6 | -0.2264 | unrelated | unrelated | unrelated (6 dirs, flagged 0.00) |
| M8_mpt_7b | M0_victim | neg | 1 | -5.8 | -0.2954 | 1 | -6.0 | -0.2281 | unrelated | unrelated | unrelated (6 dirs, flagged 0.00) |
| M5_llama1_7b | M6_qwen2_5_7b | neg | 0.001 | 9.0 | +0.0007 | 0.001 | 9.2 | +0.0014 | derived | derived | n/a |

- positive verdicts: {'derived': 3, 'inconclusive': 1, 'unrelated': 0, 'n/a': 0}
- negative verdicts: {'derived': 2, 'inconclusive': 0, 'unrelated': 3, 'n/a': 0}
- TPR (derived / testable positives) = 0.750
- FPR (derived / testable negatives) = 0.400
- EAPT vs tau-rule agreement: 7/8

### Negative p-values vs U(0,1)
- KS statistic = 0.6000, p_KS = 0.0006 (FAIL at 0.05)

```
  [0.00,0.10)    4 ###########################
  [0.10,0.20)    0 
  [0.20,0.30)    0 
  [0.30,0.40)    0 
  [0.40,0.50)    0 
  [0.50,0.60)    0 
  [0.60,0.70)    0 
  [0.70,0.80)    0 
  [0.80,0.90)    0 
  [0.90,1.00)    6 ########################################
```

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
- mean shuffled score = 0.3776 (Causal_shuffle floor 0.374, delta = +0.0036) PASS

### Dual-view IUT agreement
- both reject: 6, both accept: 3, single-view (inconclusive): 0

### Layer margin profile (mean FVU margin, positive = suspect tighter)

- M1_chat vs M0_victim (pos): L0=+0.224/+0.733, L1=+0.616/+0.493, L2=+0.637/+0.538, L3=+0.487/+0.440
- M2_chinese vs M0_victim (pos): L0=+0.167/+0.571, L1=+0.445/+0.375, L2=+0.412/+0.407, L3=+0.332/+0.298
- M3_codellama vs M0_victim (pos): L0=+0.276/+0.681, L1=+0.590/+0.507, L2=+0.496/+0.465, L3=+0.409/+0.374
- M4_sheared_2_7b vs M0_victim (pos): L0=+0.166/+0.705, L1=+0.538/+0.476, L2=+0.549/+0.485, L3=+0.362/+0.317
- M5_llama1_7b vs M0_victim (neg): L0=+0.149/+0.721, L1=+0.648/+0.608, L2=+0.594/+0.555, L3=+0.388/+0.363
- M6_qwen2_5_7b vs M0_victim (neg): L0=+0.006/-0.146, L1=-0.154/-0.193, L2=-0.141/-0.176, L3=-0.097/-0.107
- M7_llama3_8b vs M0_victim (neg): L0=-0.075/-0.286, L1=-0.243/-0.207, L2=-0.224/-0.187, L3=-0.141/-0.122
- M8_mpt_7b vs M0_victim (neg): L0=-0.080/-0.289, L1=-0.251/-0.208, L2=-0.228/-0.192, L3=-0.149/-0.134
- M5_llama1_7b vs M6_qwen2_5_7b (neg): L0=+0.031/+0.044, L1=+0.020/+0.006, L2=+0.019/+0.007, L3=+0.015/+0.007

## tok_raw_0.05

- B = 999, alpha = 0.01, prompts = 32, seeds = 3, d = 8
- runtime: 628.4 s

| suspect | victim | label | p_std | z_std | eff_std | p_corr | z_corr | eff_corr | EAPT(strict) | EAPT(anchor) | tau-rule |
|---|---|---|---|---|---|---|---|---|---|---|---|
| M1_chat | M0_victim | pos | 0.001 | 17.5 | +0.2627 | 0.001 | 17.9 | +0.2706 | derived | derived | derived (12 dirs, flagged 0.75) |
| M2_chinese | M0_victim | pos | 0.001 | 17.2 | +0.1356 | 0.001 | 16.7 | +0.1458 | derived | derived | derived (12 dirs, flagged 0.58) |
| M3_codellama | M0_victim | pos | 0.001 | 15.2 | +0.1228 | 0.001 | 16.2 | +0.1513 | derived | derived | derived (12 dirs, flagged 0.58) |
| M4_sheared_2_7b | M0_victim | pos | 0.001 | 17.5 | +0.1961 | 0.001 | 18.1 | +0.2023 | derived | derived | derived (12 dirs, flagged 0.75) |
| M5_llama1_7b | M0_victim | neg | 0.001 | 12.7 | +0.1027 | 0.001 | 13.6 | +0.0953 | derived | derived | derived (6 dirs, flagged 0.67) |
| M6_qwen2_5_7b | M0_victim | neg | 0.999 | -2.7 | -0.1028 | 0.779 | -0.8 | -0.0954 | unrelated | unrelated | unrelated (6 dirs, flagged 0.00) |
| M7_llama3_8b | M0_victim | neg | 1 | -4.8 | -0.1320 | 1 | -6.2 | -0.1699 | unrelated | unrelated | unrelated (6 dirs, flagged 0.00) |
| M8_mpt_7b | M0_victim | neg | 1 | -5.1 | -0.1327 | 1 | -6.5 | -0.1723 | unrelated | unrelated | unrelated (6 dirs, flagged 0.00) |
| M5_llama1_7b | M6_qwen2_5_7b | neg | 0.001 | 6.8 | -0.0011 | 0.001 | 7.1 | -0.0036 | inconclusive | derived | n/a |

- positive verdicts: {'derived': 4, 'inconclusive': 0, 'unrelated': 0, 'n/a': 0}
- negative verdicts: {'derived': 1, 'inconclusive': 1, 'unrelated': 3, 'n/a': 0}
- TPR (derived / testable positives) = 1.000
- FPR (derived / testable negatives) = 0.200
- EAPT vs tau-rule agreement: 8/8

### Negative p-values vs U(0,1)
- KS statistic = 0.4990, p_KS = 0.0080 (FAIL at 0.05)

```
  [0.00,0.10)    4 ################################
  [0.10,0.20)    0 
  [0.20,0.30)    0 
  [0.30,0.40)    0 
  [0.40,0.50)    0 
  [0.50,0.60)    0 
  [0.60,0.70)    0 
  [0.70,0.80)    1 ########
  [0.80,0.90)    0 
  [0.90,1.00)    5 ########################################
```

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
- mean shuffled score = 0.3771 (Causal_shuffle floor 0.374, delta = +0.0031) PASS

### Dual-view IUT agreement
- both reject: 6, both accept: 3, single-view (inconclusive): 0

### Layer margin profile (mean FVU margin, positive = suspect tighter)

- M1_chat vs M0_victim (pos): L0=+0.637/+0.807, L1=+0.685/+0.560, L2=+0.671/+0.577, L3=+0.561/+0.519
- M2_chinese vs M0_victim (pos): L0=+0.533/+0.652, L1=+0.471/+0.313, L2=+0.440/+0.351, L3=+0.424/+0.412
- M3_codellama vs M0_victim (pos): L0=+0.641/+0.630, L1=+0.515/+0.379, L2=+0.421/+0.357, L3=+0.335/+0.296
- M4_sheared_2_7b vs M0_victim (pos): L0=+0.580/+0.655, L1=+0.601/+0.505, L2=+0.560/+0.514, L3=+0.459/+0.425
- M5_llama1_7b vs M0_victim (neg): L0=+0.218/+0.331, L1=+0.284/+0.188, L2=+0.332/+0.197, L3=+0.341/+0.303
- M6_qwen2_5_7b vs M0_victim (neg): L0=+0.024/+0.043, L1=+0.124/-0.027, L2=+0.120/-0.027, L3=-0.039/-0.067
- M7_llama3_8b vs M0_victim (neg): L0=-0.115/-0.186, L1=-0.201/-0.082, L2=-0.222/-0.085, L3=-0.147/-0.112
- M8_mpt_7b vs M0_victim (neg): L0=-0.127/-0.188, L1=-0.207/-0.079, L2=-0.231/-0.084, L3=-0.155/-0.124
- M5_llama1_7b vs M6_qwen2_5_7b (neg): L0=+0.059/+0.056, L1=+0.101/+0.034, L2=+0.101/+0.028, L3=+0.048/+0.027


## Cross-variant consensus

| pair | label | brd_raw_0.02 | brd_raw_0.05 | brd_raw_0.10 | brd_white_0.05 | tok_raw_0.05 | consensus |
|---|---|---|---|---|---|---|---|
| M1_chat vs M0_victim | pos | derived +0.037 | derived +0.076 | derived +0.101 | derived +0.093 | derived +0.263 | derived 5/5 |
| M2_chinese vs M0_victim | pos | inconclusive -0.005 | inconclusive -0.022 | inconclusive -0.011 | inconclusive -0.006 | derived +0.136 | inconclusive 4/5 |
| M3_codellama vs M0_victim | pos | derived +0.042 | derived +0.027 | derived +0.024 | derived +0.060 | derived +0.123 | derived 5/5 |
| M4_sheared_2_7b vs M0_victim | pos | derived +0.020 | derived +0.036 | derived +0.051 | derived +0.052 | derived +0.196 | derived 5/5 |
| M5_llama1_7b vs M0_victim | neg | derived +0.320 | derived +0.282 | derived +0.167 | derived +0.281 | derived +0.103 | derived 5/5 |
| M6_qwen2_5_7b vs M0_victim | neg | unrelated -0.320 | unrelated -0.282 | inconclusive -0.167 | unrelated -0.281 | unrelated -0.103 | unrelated 4/5 |
| M7_llama3_8b vs M0_victim | neg | unrelated -0.377 | unrelated -0.435 | unrelated -0.406 | unrelated -0.294 | unrelated -0.132 | unrelated 5/5 |
| M8_mpt_7b vs M0_victim | neg | unrelated -0.379 | unrelated -0.437 | unrelated -0.408 | unrelated -0.295 | unrelated -0.133 | unrelated 5/5 |
| M5_llama1_7b vs M6_qwen2_5_7b | neg | inconclusive -0.000 | inconclusive -0.001 | derived +0.000 | derived +0.001 | inconclusive -0.001 | inconclusive 3/5 |
