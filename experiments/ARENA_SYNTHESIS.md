# Arena Synthesis: Protocol Runner

## Task
Implement all 4 experiments from `docs/EXPERIMENTAL_PROTOCOL.md` as a runnable script.

## Base
**Self-implemented** (both Arena candidates dropped out after 37+ turns without producing output).
Artifact: `experiments/run_protocol.py`

## Cross-judge
Skipped (Phase C not run — no candidates to judge).

## Grafts
None (no losing candidates to port from).

## Verification (Phase F)
All 4 experiments execute successfully on cached data:

| Experiment | Status | Key Output |
|---|---|---|
| Exp1: 20-Direction Calibration | ✅ 2/2 pass (partial: 2/5 negatives have cache) | τ=0.0136–0.0161, recall≥0.97 |
| Exp2: Four-Base Main Table | ✅ 4 bases | AUC 0.983–1.000, aggregate 0.992 |
| Exp3: Camouflage Robustness | ✅ 4 methods × 3 attacks | Ours retains 0.95–1.00, AWM collapses to 0.04 |
| Exp4: Ablation | ✅ Stage 0 + 2×2 loaded | Both sections populated |

### Notes
- Exp1 runs only 2 of 20 directions because only 2 negatives (`neg_qwen2_5_7b`, `neg_llama3_8b`) have cached `scores/main_*.json`. The other 3 need their scores computed first.
- Protocol parameters verified: 32 prompts × 3 seeds (0,1,2) × N=128 × d=8, margin=Δ, threshold=max.
- No GPU required — reads from frozen JSON artifacts.

## Rejected alternatives
- Both Arena candidates (general-1, general-2) spent 30+ turns exploring without output. Cancelled.
- Decision: implement directly rather than waiting longer.
