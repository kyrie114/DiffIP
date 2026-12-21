"""Generate explainability figures from available result JSONs."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

OUT = Path(r'D:\study\Diffip\docs\figures')
OUT.mkdir(parents=True, exist_ok=True)

base = Path(r'D:\study\Diffip\experiments\v5\sota_scores')

# ============================================================
# Figure 1: Stage 0 ablation — clean vs residual separation
# ============================================================
d = json.loads((base / 'exp_clean_vs_residual_result.json').read_text(encoding='utf-8'))
q1 = d['Q1']

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))

# CKA-center comparison
methods = ['C32\n(clean only)', 'Residual\n(127 perturbed)']
cka_center = [q1['cka_center']['gap_c32'], q1['cka_center']['gap_residual']]
cka_std = [q1['cka_std']['gap_c32'], q1['cka_std']['gap_residual']]

x = np.arange(2)
w = 0.35
bars1 = axes[0].bar(x - w/2, cka_center, w, label='CKA-center', color='#2B5B84', alpha=0.85)
bars2 = axes[0].bar(x + w/2, cka_std, w, label='CKA-std', color='#E45756', alpha=0.85)
axes[0].set_ylabel('Positive-Negative Separation')
axes[0].set_title('(a) Stage 0: Clean vs Residual Separation')
axes[0].set_xticks(x)
axes[0].set_xticklabels(methods, fontsize=9)
axes[0].legend()
for b in list(bars1) + list(bars2):
    axes[0].text(b.get_x() + b.get_width()/2, b.get_height() + 0.01,
                f'{b.get_height():.4f}', ha='center', fontsize=8)

# Bar chart showing 8.3x improvement for CKA-std
ratio = cka_std[1] / cka_std[0]
axes[1].bar(['CKA-center', 'CKA-std'],
            [cka_center[1]/cka_center[0], ratio],
            color=['#2B5B84', '#E45756'], alpha=0.85)
axes[1].axhline(1.0, color='gray', linestyle='--', alpha=0.5)
axes[1].set_ylabel('Improvement Ratio (Residual / C32)')
axes[1].set_title('(b) Separation Improvement Factor')
for i, v in enumerate([cka_center[1]/cka_center[0], ratio]):
    axes[1].text(i, v + 0.15, f'{v:.1f}×', ha='center', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig(OUT / 'fig_stage0_clean_vs_residual.png', dpi=150, bbox_inches='tight')
plt.close()
print(f'✓ fig_stage0_clean_vs_residual.png (CKA-std: {ratio:.1f}× improvement)')

# ============================================================
# Figure 2: Q3 — Llama-1 false positive drop
# ============================================================
q3 = d['Q3']
fig, ax = plt.subplots(figsize=(8, 4))
neg_names = list(q3.keys())
clean_scores = [q3[k]['c32_std'] for k in neg_names]
res_scores = [q3[k]['res_std'] for k in neg_names]

x = np.arange(len(neg_names))
w = 0.35
ax.bar(x - w/2, clean_scores, w, label='Clean (C32)', color='#E45756', alpha=0.8)
ax.bar(x + w/2, res_scores, w, label='Residual', color='#2B5B84', alpha=0.8)
ax.set_xticks(x)
ax.set_xticklabels([n.replace('neg_', '') for n in neg_names], fontsize=9, rotation=15)
ax.set_ylabel('CKA-std Score')
ax.set_title('False-Positive Scores: Clean vs Residual (Lower is Better)')
ax.legend()
ax.axhline(0.3, color='green', linestyle='--', alpha=0.5, label='Target ceiling')
plt.tight_layout()
plt.savefig(OUT / 'fig_false_positive_drop.png', dpi=150, bbox_inches='tight')
plt.close()
print(f'✓ fig_false_positive_drop.png')

# ============================================================
# Figure 3: Q2 — ALS AUC comparison
# ============================================================
q2 = d['Q2']
fig, ax = plt.subplots(figsize=(8, 4))
dirs = ['qwen_to_llama3', 'llama3_to_qwen']
x = np.arange(len(dirs))
w = 0.25
for i, (key, color, lbl) in enumerate([
    ('residual_als_raw', '#2B5B84', 'Residual ALS (raw)'),
    ('residual_als_norm', '#E45756', 'Residual ALS (norm)'),
    ('full_als_raw', '#97C459', 'Full ALS (raw)'),
]):
    vals = [q2[key][dd]['auc_deploy'] for dd in dirs]
    ax.bar(x + (i-1)*w, vals, w, label=lbl, color=color, alpha=0.85)

ax.set_xticks(x)
ax.set_xticklabels(['Qwen→Llama3', 'Llama3→Qwen'], fontsize=9)
ax.set_ylabel('AUC (deploy)')
ax.set_title('Q2: ALS AUC — Residual vs Full')
ax.legend()
ax.set_ylim(0.95, 1.01)
plt.tight_layout()
plt.savefig(OUT / 'fig_q2_als_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print(f'✓ fig_q2_als_comparison.png')

# ============================================================
# Figure 4: 20-direction pass rates from exp_gap_seeds
# ============================================================
seeds = json.loads((base / 'exp_gap_seeds_result.json').read_text(encoding='utf-8'))
fig, ax = plt.subplots(figsize=(8, 4))
rules = ['max1', 'band_rule', 'max2']
n_pass = []
n_total = []
for r in rules:
    d = seeds[r]
    p = sum(1 for x in d['directions'] if x['pass'])
    n_pass.append(p)
    n_total.append(len(d['directions']))

bars = ax.bar(rules, n_pass, color=['#2B5B84', '#E45756', '#97C459'], alpha=0.85)
ax.axhline(18, color='orange', linestyle='--', label='18/20 target', alpha=0.7)
ax.set_ylabel('Directions Passed')
ax.set_title('20-Direction Protocol: Pass Rates by Rule')
for b, p, t in zip(bars, n_pass, n_total):
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.2,
            f'{p}/{t}', ha='center', fontsize=12, fontweight='bold')
ax.legend()
plt.tight_layout()
plt.savefig(OUT / 'fig_20direction_pass.png', dpi=150, bbox_inches='tight')
plt.close()
print(f'✓ fig_20direction_pass.png')

# ============================================================
# Figure 5: Method comparison (summary_metrics)
# ============================================================
sm = json.loads((base / 'summary_metrics.json').read_text(encoding='utf-8'))
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

# Left: AUC by role
roles = ['pruning', 'quantization', 'finetune', 'domain']
ours_auc = [sm['by_role_aggregated'][r]['Ours']['auc_mean'] for r in roles]
reef_auc = [sm['by_role_aggregated'][r]['REEF']['auc_mean'] for r in roles]
huref_auc = [sm['by_role_aggregated'][r]['HuRef']['auc_mean'] for r in roles]

x = np.arange(len(roles))
w = 0.22
axes[0].bar(x - w, ours_auc, w, label='Ours (LLMIP)', color='#2B5B84', alpha=0.85)
axes[0].bar(x, reef_auc, w, label='REEF', color='#E45756', alpha=0.85)
axes[0].bar(x + w, huref_auc, w, label='HuRef', color='#97C459', alpha=0.85)
axes[0].set_xticks(x)
axes[0].set_xticklabels(roles, fontsize=9)
axes[0].set_ylabel('AUC')
axes[0].set_title('(a) AUC by Derivation Type')
axes[0].legend()
axes[0].set_ylim(0.7, 1.05)

# Right: camouflage robustness
cam = sm['camouflage_test']['Ours']
cam_reef = sm['camouflage_test']['REEF']
attacks = ['clean', 'perm', 'aniso_scale', 'rot_rmsnorm']
ours_cam = [cam.get(a, {}).get('mean', 0) for a in attacks]
reef_cam = [cam_reef.get(a, {}).get('mean', 0) for a in attacks]

axes[1].bar(np.arange(4) - 0.15, ours_cam, 0.3, label='Ours', color='#2B5B84', alpha=0.85)
axes[1].bar(np.arange(4) + 0.15, reef_cam, 0.3, label='REEF', color='#E45756', alpha=0.85)
axes[1].set_xticks(range(4))
axes[1].set_xticklabels(['Clean', 'Perm', 'Aniso', 'Rot+RMS'], fontsize=9)
axes[1].set_ylabel('Score')
axes[1].set_title('(b) Camouflage Robustness')
axes[1].legend()

plt.tight_layout()
plt.savefig(OUT / 'fig_method_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print(f'✓ fig_method_comparison.png')

print(f'\nAll figures saved to {OUT}')
