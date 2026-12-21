"""Generate additional experimental result figures."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

OUT = Path(r'D:\study\Diffip\docs\figures')
base = Path(r'D:\study\Diffip\experiments\v5\sota_scores')

# ============================================================
# Figure 1: Cross-base discrimination matrix (4x4 heatmap)
# ============================================================
sm = json.loads((base / 'summary_metrics.json').read_text(encoding='utf-8'))
cross = sm.get('cross_base_matrix', {})
bases = ['baseA', 'baseB', 'baseC', 'baseD']
base_labels = ['Llama-2-7B', 'Llama-3-8B', 'Qwen3-8B', 'MPT-7B']

fig, ax = plt.subplots(figsize=(7, 5.5))
mat = np.zeros((4, 4))
for i, src in enumerate(bases):
    for j, dst in enumerate(bases):
        mat[i, j] = cross.get(src, {}).get(dst, {}).get('mean', 0)

im = ax.imshow(mat, cmap='YlGnBu', vmin=0.3, vmax=1.0)
ax.set_xticks(range(4))
ax.set_yticks(range(4))
ax.set_xticklabels(base_labels, fontsize=10, rotation=15)
ax.set_yticklabels(base_labels, fontsize=10)
ax.set_xlabel('Target Suspect', fontsize=11, fontweight='bold')
ax.set_ylabel('Source Victim', fontsize=11, fontweight='bold')
ax.set_title('Cross-Base Discrimination Matrix (LLMIP)\nDiagonal = Same Base (High) | Off-diagonal = Different Base (Low)',
             fontsize=12, fontweight='bold')

for i in range(4):
    for j in range(4):
        color = 'white' if mat[i, j] > 0.7 else 'black'
        ax.text(j, i, f'{mat[i, j]:.3f}', ha='center', va='center',
                fontsize=11, fontweight='bold', color=color)

plt.colorbar(im, ax=ax, label='Similarity Score')
plt.tight_layout()
plt.savefig(OUT / 'fig_cross_base_matrix.png', dpi=150, bbox_inches='tight')
plt.close()
print('fig_cross_base_matrix.png')

# ============================================================
# Figure 2: Q3 negative model scores (clean vs residual)
# ============================================================
q3 = json.loads((base / 'exp_clean_vs_residual_result.json').read_text(encoding='utf-8'))['Q3']
neg_names = list(q3.keys())
clean_c = [q3[k]['c32_center'] for k in neg_names]
res_c = [q3[k]['res_center'] for k in neg_names]
clean_s = [q3[k]['c32_std'] for k in neg_names]
res_s = [q3[k]['res_std'] for k in neg_names]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

x = np.arange(len(neg_names))
w = 0.35

# CKA-center
axes[0].bar(x - w/2, clean_c, w, label='Clean (C32)', color='#E45756', alpha=0.8)
axes[0].bar(x + w/2, res_c, w, label='Residual', color='#2B5B84', alpha=0.8)
axes[0].set_xticks(x)
axes[0].set_xticklabels([n.replace('neg_', '') for n in neg_names], fontsize=8, rotation=25)
axes[0].set_ylabel('CKA-center Score')
axes[0].set_title('(a) CKA-center: Clean vs Residual')
axes[0].legend()
axes[0].axhline(0.4, color='green', linestyle='--', alpha=0.5, label='Target')

# CKA-std
axes[1].bar(x - w/2, clean_s, w, label='Clean (C32)', color='#E45756', alpha=0.8)
axes[1].bar(x + w/2, res_s, w, label='Residual', color='#2B5B84', alpha=0.8)
axes[1].set_xticks(x)
axes[1].set_xticklabels([n.replace('neg_', '') for n in neg_names], fontsize=8, rotation=25)
axes[1].set_ylabel('CKA-std Score')
axes[1].set_title('(b) CKA-std: Clean vs Residual (Lower = Better)')
axes[1].legend()
axes[1].axhline(0.3, color='green', linestyle='--', alpha=0.5, label='Target ceiling')

plt.tight_layout()
plt.savefig(OUT / 'fig_q3_negative_scores.png', dpi=150, bbox_inches='tight')
plt.close()
print('fig_q3_negative_scores.png')

# ============================================================
# Figure 3: Margin distribution from exp_gap_seeds
# ============================================================
seeds = json.loads((base / 'exp_gap_seeds_result.json').read_text(encoding='utf-8'))
fig, ax = plt.subplots(figsize=(9, 5))

# Collect margins for passing and failing directions
pass_margins = []
fail_margins = []
for rule in ['max1', 'band_rule', 'max2']:
    for d in seeds[rule]['directions']:
        if 'held' in d:
            for h in d['held']:
                if isinstance(h, dict):
                    m = h.get('strong_tpr', 0) - h.get('fpr', 0)
                    if d.get('pass'):
                        pass_margins.append(m)
                    else:
                        fail_margins.append(m)

if pass_margins or fail_margins:
    ax.hist(pass_margins, bins=15, alpha=0.7, label=f'Passing (n={len(pass_margins)})',
            color='#2B5B84', density=True)
    ax.hist(fail_margins, bins=15, alpha=0.7, label=f'Failing (n={len(fail_margins)})',
            color='#E45756', density=True)
    ax.set_xlabel('TPR - FPR Margin', fontsize=11)
    ax.set_ylabel('Density', fontsize=11)
    ax.set_title('Margin Distribution: Passing vs Failing Directions', fontsize=12, fontweight='bold')
    ax.legend()
else:
    # Alternative: show direction pass/fail counts
    rules = ['max1', 'band_rule', 'max2']
    passes = [sum(1 for d in seeds[r]['directions'] if d['pass']) for r in rules]
    fails = [20 - p for p in passes]
    x = np.arange(3)
    ax.bar(x, passes, 0.5, label='Pass', color='#2B5B84', alpha=0.85)
    ax.bar(x, fails, 0.5, bottom=passes, label='Fail', color='#E45756', alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(rules)
    ax.set_ylabel('Number of Directions')
    ax.set_title('Pass/Fail Distribution by Rule', fontsize=12, fontweight='bold')
    ax.legend()

plt.tight_layout()
plt.savefig(OUT / 'fig_margin_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print('fig_margin_distribution.png')

# ============================================================
# Figure 4: Mechanism 2x2 decomposition
# ============================================================
mech = sm.get('mechanism_2x2', {})
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

# Left: perturbed cloud ALS
if 'perturbed_cloud_als_ours_norm' in mech:
    pc = mech['perturbed_cloud_als_ours_norm']
    keys = [k for k in pc.keys() if isinstance(pc[k], (int, float))]
    vals = [pc[k] for k in keys]
    axes[0].barh(keys, vals, color='#2B5B84', alpha=0.85)
    axes[0].set_xlabel('Score')
    axes[0].set_title('(a) Perturbed Cloud ALS (Normalized)')
    for i, v in enumerate(vals):
        axes[0].text(v + 0.01, i, f'{v:.4f}', va='center', fontsize=9)

# Right: truthfulqa CKA
if 'truthfulqa_heterogeneous' in mech:
    tq = mech['truthfulqa_heterogeneous']
    if 'cka_sft_clean' in tq:
        labels = ['SFT Clean', 'SFT Aniso']
        vals = [tq.get('cka_sft_clean', 0), tq.get('cka_sft_aniso_scale', 0)]
        axes[1].bar(labels, vals, color=['#2B5B84', '#E45756'], alpha=0.85)
        axes[1].set_ylabel('CKA Score')
        axes[1].set_title('(b) TruthfulQA CKA: SFT Clean vs Aniso')
        for i, v in enumerate(vals):
            axes[1].text(i, v + 0.01, f'{v:.4f}', ha='center', fontsize=10)

plt.tight_layout()
plt.savefig(OUT / 'fig_mechanism_2x2.png', dpi=150, bbox_inches='tight')
plt.close()
print('fig_mechanism_2x2.png')

# ============================================================
# Figure 5: Identity check & numerical stability
# ============================================================
d = json.loads((base / 'exp_clean_vs_residual_result.json').read_text(encoding='utf-8'))
idc = d['identity_check']

fig, ax = plt.subplots(figsize=(8, 4.5))
metrics = ['Max Abs Diff', 'Mean Similarity']
values = [idc['max_abs_diff'], idc['fine_tune_full_mean']]
thresholds = [1e-4, None]

bars = ax.barh(metrics, values, color=['#2B5B84', '#97C459'], alpha=0.85, height=0.5)
ax.set_xscale('log')
ax.set_xlabel('Value (log scale)')
ax.set_title('Numerical Stability: Identity Check\n(Reference vs Recomputed)',
             fontsize=12, fontweight='bold')

for bar, v, t in zip(bars, values, thresholds):
    ax.text(v * 1.3, bar.get_y() + bar.get_height()/2,
            f'{v:.2e}' if v < 0.01 else f'{v:.4f}',
            va='center', fontsize=11, fontweight='bold')

ax.axvline(1e-4, color='red', linestyle='--', label='Tolerance (1e-4)', alpha=0.7)
ax.legend()
plt.tight_layout()
plt.savefig(OUT / 'fig_identity_check.png', dpi=150, bbox_inches='tight')
plt.close()
print('fig_identity_check.png')

print(f'\nAll 5 additional figures saved to {OUT}')
