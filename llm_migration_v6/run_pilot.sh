#!/usr/bin/env bash
# Frozen stage-1 runner. PY must be the diffip-llm interpreter.
# Writes only under llm_migration_v6/. Does not start stage 2.
set -uo pipefail
cd "$(dirname "$0")"

PY="${PY:-python3}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1
export V4_THREADS="${V4_THREADS:-8}"
export OMP_NUM_THREADS="${V4_THREADS}" MKL_NUM_THREADS="${V4_THREADS}" OPENBLAS_NUM_THREADS="${V4_THREADS}"
export DIFFIP_DEVICE="${DIFFIP_DEVICE:-cpu}"
export PILOT_CHUNK="${PILOT_CHUNK:-128}"
export PILOT_WORKERS="${PILOT_WORKERS:-2}"

mkdir -p logs feats_pilot results
echo "PILOT_BEGIN device=${DIFFIP_DEVICE} workers=${PILOT_WORKERS} $(date -Iseconds)"
if ! "$PY" -u pilot_gl_equiv.py selftest; then
  echo "PILOT_SELFTEST_FAIL $(date -Iseconds)"
  exit 1
fi
if ! "$PY" -u pilot_gl_equiv.py v5-baseline; then
  echo "PILOT_V5_FAIL $(date -Iseconds)"
  exit 1
fi
if ! "$PY" -u pilot_gl_equiv.py smoke; then
  echo "PILOT_SMOKE_FAIL $(date -Iseconds)"
  exit 1
fi
if ! "$PY" -u pilot_gl_equiv.py assert-logits; then
  echo "PILOT_ATTACKS_BLOCKED $(date -Iseconds)"
else
  echo "PILOT_ASSERT_DONE $(date -Iseconds)"
fi
if ! "$PY" -u pilot_gl_equiv.py run; then
  echo "PILOT_SCORE_INCOMPLETE $(date -Iseconds)"
  exit 1
fi
echo "PILOT_DONE $(date -Iseconds)"
