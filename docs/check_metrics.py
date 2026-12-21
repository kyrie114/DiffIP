import json
from pathlib import Path

base = Path(r'D:\study\Diffip\experiments\v5\sota_scores')
sm = json.loads((base / 'summary_metrics.json').read_text(encoding='utf-8'))

print('=== AUC by Role ===')
for role in ['pruning', 'quantization', 'finetune', 'domain']:
    d = sm['by_role_aggregated'][role]
    ours = d.get('Ours', {}).get('auc_mean', 0)
    reef = d.get('REEF', {}).get('auc_mean', 0)
    huref = d.get('HuRef', {}).get('auc_mean', 0)
    awm = d.get('AWM', {}).get('auc_mean', 0)
    print(f'{role:15s} Ours={ours:.4f}  REEF={reef:.4f}  HuRef={huref:.4f}  AWM={awm:.4f}')
    if max(reef, huref, awm) > ours:
        winner = 'REEF' if reef > ours else ('HuRef' if huref > ours else 'AWM')
        print(f'  ^^^ {winner} higher!')

print()
print('=== Camouflage Test ===')
cam = sm['camouflage_test']
for method in ['Ours', 'REEF', 'HuRef', 'AWM']:
    if method in cam:
        d = cam[method]
        vals = {}
        for k in ['clean', 'perm', 'aniso_scale', 'rot_rmsnorm']:
            vals[k] = d.get(k, {}).get('mean', 0)
        print(f'{method:8s} clean={vals["clean"]:.4f}  perm={vals["perm"]:.4f}  aniso={vals["aniso_scale"]:.4f}  rot={vals["rot_rmsnorm"]:.4f}')

print()
print('=== matched_rule (20-direction) ===')
mr = json.loads((base / 'matched_rule.json').read_text(encoding='utf-8'))
for method in ['ours', 'perturb_cka', 'reef']:
    d = mr[method]
    auc = d.get('auc_mean', 0)
    n_dirs = d.get('n_directions', 20)
    n_failed = d.get('n_failed', 0)
    print(f'{method:15s} auc_mean={auc:.4f}  n_pass={n_dirs - n_failed}/{n_dirs}')
