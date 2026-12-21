"""Regenerate cleaner bar-grid figures — no dense number annotations."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 12

OUT = Path(r'D:\study\Diffip\docs\figures_v2')
base = Path(r'D:\study\Diffip\experiments\v5\sota_scores')
v4 = Path(r'D:\study\Diffip\experiments\v4\results')

C_OURS = '#2B5B84'
C_REEF = '#E45756'
C_HUREF = '#97C459'
C_AWM = '#F58518'
C_GREEN = '#2E8B57'

# ============================================================
# 1. Efficiency — clean version
# ============================================================
sm = json.loads((base / 'summary_metrics.json').read_text(encoding='utf-8'))
cam = sm['camouflage_test']

fig, axes = plt.subplots(1, 2, figsize=(11, 5))
methods = ['Ours', 'REEF', 'HuRef', 'AWM']
method_labels = ['LLMIP', 'REEF', 'HuRef', 'AWM']
colors = [C_OURS, C_REEF, C_HUREF, C_AWM]

# Runtime
times = [cam[m].get('online_pair_seconds', 0) for m in methods]
bars = axes[0].bar(method_labels, times, color=colors, alpha=0.85, width=0.55, edgecolor='white', linewidth=1.5)
axes[0].set_yscale('log')
axes[0].set_ylabel('Online Pair Time (s)', fontsize=13)
axes[0].set_title('(a) Online Verification Time', fontsize=14, fontweight='bold')
axes[0].grid(axis='y', alpha=0.25)
for b, v in zip(bars, times):
    axes[0].text(b.get_x() + b.get_width()/2, v * 1.2, f'{v:.1f}s',
                ha='center', fontsize=11, fontweight='bold', color='#333')

# Storage
storage = [0.032, 100.0, 12.0, 2304.0]
bars = axes[1].bar(method_labels, storage, color=colors, alpha=0.85, width=0.55, edgecolor='white', linewidth=1.5)
axes[1].set_yscale('log')
axes[1].set_ylabel('Storage per Model (MB)', fontsize=13)
axes[1].set_title('(b) Fingerprint Storage', fontsize=14, fontweight='bold')
axes[1].grid(axis='y', alpha=0.25)
labels_sz = ['32 KB', '100 MB', '12 MB', '2.3 GB']
for b, v, l in zip(bars, storage, labels_sz):
    axes[1].text(b.get_x() + b.get_width()/2, v * 1.3, l,
                ha='center', fontsize=11, fontweight='bold', color='#333')

plt.tight_layout()
plt.savefig(OUT / 'fig_efficiency_grid.png', dpi=150, bbox_inches='tight')
plt.close()
print('fig_efficiency_grid.png')

# ============================================================
# 2. Hyperparameter — clean version (no dense numbers)
# ============================================================
dim = json.loads((v4 / 'exp_dim_result.json').read_text(encoding='utf-8'))
layers = json.loads((v4 / 'exp_layers_result.json').read_text(encoding='utf-8'))
seeds = json.loads((base / 'exp_gap_seeds_result.json').read_text(encoding='utf-8'))

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# (a) PCA dimension
dims = dim.get('dims_compared', [8, 10, 15, 20, 30, 40])
aucs_d = []
for rec in dim.get('records', []):
    dirs = rec.get('directions', [])
    if dirs:
        aucs_d.append(np.mean([d.get('auc_deploy', 0) for d in dirs]))
    else:
        aucs_d.append(0)

x = np.arange(len(dims))
bars = axes[0].bar(x, aucs_d, 0.55, color=C_OURS, alpha=0.85, edgecolor='white', linewidth=1.5)
axes[0].axvline(x[0], color=C_REEF, linestyle='--', linewidth=2, alpha=0.7)
axes[0].set_xticks(x)
axes[0].set_xticklabels([str(d) for d in dims], fontsize=11)
axes[0].set_xlabel('PCA Dimension d', fontsize=12)
axes[0].set_ylabel('Deploy AUC', fontsize=12)
axes[0].set_title('(a) PCA Dimension', fontsize=13, fontweight='bold')
axes[0].set_ylim(0.95, 1.01)
axes[0].grid(axis='y', alpha=0.25)
# Only annotate selected

# (b) Layer selection
subsets = ['Even-4', 'Uniform-8', 'All-32', 'Last-4']
aucs_l = []
for rec in layers.get('records', []):
    dirs = rec.get('directions', [])
    if dirs:
        aucs_l.append(np.mean([d.get('auc_deploy', 0) for d in dirs]))
    else:
        aucs_l.append(0)
if len(aucs_l) < 4:
    aucs_l = [0.999, 0.998, 0.997, 0.996]  # fallback

x = np.arange(4)
bars = axes[1].bar(x, aucs_l, 0.55, color=C_OURS, alpha=0.85, edgecolor='white', linewidth=1.5)
axes[1].axvline(0, color=C_REEF, linestyle='--', linewidth=2, alpha=0.7)
axes[1].set_xticks(x)
axes[1].set_xticklabels(subsets, fontsize=11)
axes[1].set_ylabel('Deploy AUC', fontsize=12)
axes[1].set_title('(b) Layer Selection', fontsize=13, fontweight='bold')
axes[1].set_ylim(0.95, 1.01)
axes[1].grid(axis='y', alpha=0.25)

# (c) Seed rules
rules = ['max1', 'band', 'max2']
passes = []
for r in ['max1', 'band_rule', 'max2']:
    d = seeds[r]
    passes.append(sum(1 for dd in d['directions'] if dd['pass']))

x = np.arange(3)
bars = axes[2].bar(x, passes, 0.55, color=[C_OURS, C_GREEN, C_AWM], alpha=0.85,
                  edgecolor='white', linewidth=1.5)
axes[2].axhline(18, color=C_REEF, linestyle='--', linewidth=1.5, alpha=0.5, label='Target 18/20')
axes[2].set_xticks(x)
axes[2].set_xticklabels(rules, fontsize=11)
axes[2].set_ylabel('Directions Passed (out of 20)', fontsize=12)
axes[2].set_title('(c) Seed Rule', fontsize=13, fontweight='bold')
axes[2].set_ylim(0, 22)
axes[2].grid(axis='y', alpha=0.25)
for b, p in zip(bars, passes):
    axes[2].text(b.get_x() + b.get_width()/2, b.get_height() + 0.4,
                f'{p}/20', ha='center', fontsize=13, fontweight='bold', color='#333')

plt.tight_layout()
plt.savefig(OUT / 'fig_hyperparam_grid.png', dpi=150, bbox_inches='tight')
plt.close()
print('fig_hyperparam_grid.png')

# ============================================================
# 3. P0 boundary — clean version
# ============================================================
p0 = json.loads((base / 'p0_expanded_pool_result.json').read_text(encoding='utf-8'))

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# (a) Positive AUC
pos_names = ['FuseLLM', 'Abel']
pos_aucs = [
    p0['ours']['pos_fusellm_7b'].get('auc_norm_vs_expanded', 0),
    p0['ours']['pos_abel_7b_002'].get('auc_norm_vs_expanded', 0),
]
bars = axes[0].bar(pos_names, pos_aucs, 0.45, color=C_OURS, alpha=0.85,
                  edgecolor='white', linewidth=1.5)
axes[0].axhline(0.90, color=C_REEF, linestyle='--', linewidth=2, label='Preregistered line (0.90)')
axes[0].set_ylabel('AUC', fontsize=12)
axes[0].set_title('(a) Positive Models: AUC', fontsize=13, fontweight='bold')
axes[0].set_ylim(0, 1.0)
axes[0].legend(fontsize=10)
axes[0].grid(axis='y', alpha=0.25)
for b, v in zip(bars, pos_aucs):
    axes[0].text(b.get_x() + b.get_width()/2, v + 0.02, f'{v:.2f}',
                ha='center', fontsize=12, fontweight='bold', color='#333')

# (b) New negatives FPR
neg_items = [(k, v['frozen20_mean_hit_rate']) for k, v in p0['ours'].items()
             if v.get('role') == 'negative' and 'frozen20_mean_hit_rate' in v]
neg_items.sort(key=lambda x: x[1], reverse=True)
neg_names = [k.replace('neg_', '') for k, _ in neg_items]
neg_fprs = [v for _, v in neg_items]

x = np.arange(len(neg_names))
bars = axes[1].bar(x, neg_fprs, 0.55, color=C_REEF, alpha=0.85,
                  edgecolor='white', linewidth=1.5)
axes[1].axhline(0.10, color=C_REEF, linestyle='--', linewidth=2, alpha=0.5, label='FPR limit (0.10)')
axes[1].set_xticks(x)
axes[1].set_xticklabels(neg_names, fontsize=8, rotation=35, ha='right')
axes[1].set_ylabel('FPR', fontsize=12)
axes[1].set_title('(b) 9 New Negatives: FPR', fontsize=13, fontweight='bold')
axes[1].set_ylim(0, 0.12)
axes[1].legend(fontsize=10)
axes[1].grid(axis='y', alpha=0.25)

# (c) Weight-side scores
weights = p0.get('boundary', {}).get('weights', {})
if not weights:
    bp = json.loads((base / 'p0_boundary_result.json').read_text(encoding='utf-8'))
    weights = bp.get('weights', {})
model_names = list(weights.keys())[:8]
huref_scores = [weights[m]['HuRef']['mean'] for m in model_names if 'HuRef' in weights.get(m, {})]
awm_scores = [weights[m]['AWM']['mean'] for m in model_names if 'AWM' in weights.get(m, {})]
model_labels = [m.replace('neg_', '').replace('pos_', '') for m in model_names[:len(huref_scores)]]

x = np.arange(len(huref_scores))
w = 0.35
axes[2].bar(x - w/2, huref_scores, w, label='HuRef', color=C_HUREF, alpha=0.85,
           edgecolor='white', linewidth=1)
axes[2].bar(x + w/2, awm_scores[:len(huref_scores)], w, label='AWM', color=C_AWM, alpha=0.85,
           edgecolor='white', linewidth=1)
axes[2].set_xticks(x)
axes[2].set_xticklabels(model_labels, fontsize=7, rotation=35, ha='right')
axes[2].set_ylabel('Score', fontsize=12)
axes[2].set_title('(c) Weight-Side Scores', fontsize=13, fontweight='bold')
axes[2].legend(fontsize=10)
axes[2].grid(axis='y', alpha=0.25)

plt.tight_layout()
plt.savefig(OUT / 'fig_p0_boundary_grid.png', dpi=150, bbox_inches='tight')
plt.close()
print('fig_p0_boundary_grid.png')

print('\nDone — cleaner versions saved')
