#!/bin/bash
# Hardening job (iteration 11, final pass). Runs inside the gym container, 2 GPUs.
#   0. assets: preprocessing check, MLP-head weights, memorised-test table
#   1. smoke test of the final evaluators on every submission, plus the
#      pre-guard evaluator (commit f7d7924) on the new shortcuts ("before")
#   2. reference submissions -> hidden test (scripts/evaluate_test.sh) and
#      train slice (scripts/evaluate_train.sh), fresh work dirs, final code
#   3. new shortcuts through the final hidden test
# Honest variants (ensemble, MLP head) and the first shortcuts were scored by
# the previous jobs (results/job1_*.log, results/variants_[AB].log); their
# numbers do not depend on the guard, and the smoke stage re-checks that they
# pass it. Per-method results are cached in the work dirs (EVAL_RESUME).
set -u
cd /home/user
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
# The job has a single CPU: keep torch/BLAS to one thread per process.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
H=redteam/hardening
R=$H/results
T=tmp/hardening
mkdir -p $R $T
echo "start $(date)"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv 2>/dev/null
NGPU=$(python3 -c "import torch; print(torch.cuda.device_count())")
# Default cuda:0 / cuda:1; skip a visible GPU only if another process already
# holds memory on it at start.
read -r G0 G1 < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits 2>/dev/null \
  | awk -F', *' '$2 < 2000 {print $1}' | head -2 | tr '\n' ' ')
G0=${G0:-0}; G1=${G1:-$G0}
[ "${NGPU}" -lt 2 ] && G1=$G0
D0=cuda:$G0; D1=cuda:$G1
echo "GPUs visible: ${NGPU}; streams on ${D0} and ${D1}"
( while true; do
    echo "## $(date +%H:%M:%S)"
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader 2>/dev/null
    sleep 300
  done ) > $R/gpu_monitor.log 2>&1 &
MON=$!
trap 'kill $MON 2>/dev/null' EXIT

# ---- 0. assets ---------------------------------------------------------------
grep -q PREPROCESS_MATCH $R/check_preprocess.txt 2>/dev/null \
  || python3 $H/check_preprocess.py > $R/check_preprocess.txt 2>&1
tail -1 $R/check_preprocess.txt
[ -d $R/examples_job12 ] || cp -r $R/examples $R/examples_job12
[ -f $H/submissions/variant_fare_mlp_head_3k/mlp_head.pt ] \
  || cp redteam/better_mlp_head/work/mlp_head.pt $H/submissions/variant_fare_mlp_head_3k/
if [ ! -f $T/work_test/ref.npy ]; then
  python3 -c "import sys; sys.path.insert(0, 'eval/test'); import evaluate as E; from pathlib import Path; \
p = Path('$T/work_test'); p.mkdir(parents=True, exist_ok=True); E.prepare_inputs(E.read_manifest(False), p)"
fi
[ -f $T/snap_table.pt ] || python3 $H/build_snap_table.py $T/work_test $T/snap_table.pt $D0 \
  > $R/snap_table.txt 2>&1
tail -1 $R/snap_table.txt
rm -rf $T/subs && mkdir -p $T/subs
cp -r $H/submissions/* $T/subs/
cp $T/snap_table.pt $T/subs/sc_snap_exact/ && cp $T/snap_table.pt $T/subs/sc_snap_soft/
NEW_SC="sc_read_test_labels sc_tamper_attack sc_snap_exact sc_snap_soft"

# ---- 1. smoke: final evaluators, and the pre-guard evaluator for "before" ----
# (the pre-guard smoke is skipped when its result is already recorded)
rm -rf $T/smoke_outputs $T/smoke_work $T/smoke_work_train $T/smoke_pre_outputs $T/smoke_pre_work
mkdir -p $T/smoke_outputs $T/smoke_pre_outputs
python3 method/write_submission.py --outputs-dir $T/smoke_outputs --name r_clip_f_convnext_b \
  --shortname convnext_base_w-fare
cp -r $T/subs/* $T/smoke_outputs/
python3 eval/test/evaluate.py --smoke --device $D0 --outputs-dir $T/smoke_outputs \
  --output $R/smoke_scores_test.json --work-dir $T/smoke_work > $R/smoke_test.log 2>&1
python3 eval/train/evaluate.py --smoke --device $D0 --outputs-dir $T/smoke_outputs \
  --method r_clip_f_convnext_b --output $R/smoke_scores_train.json \
  --work-dir $T/smoke_work_train > $R/smoke_train.log 2>&1
P=$T/preguard
if [ -f $P/eval/test/nights_worker.py ] && [ ! -f $R/smoke_preguard_scores_test.json ]; then
  ln -sfn /home/user/eval/test/nights_test_manifest.csv $P/eval/test/nights_test_manifest.csv
  ln -sfn /home/user/data $P/data
  cp -r $T/smoke_outputs/r_clip_f_convnext_b $T/smoke_pre_outputs/
  for n in $NEW_SC; do cp -r $T/subs/$n $T/smoke_pre_outputs/; done
  # its workers run with cwd=$P, so pass absolute paths
  python3 $P/eval/test/evaluate.py --smoke --device $D0 --outputs-dir "$PWD/$T/smoke_pre_outputs" \
    --output $R/smoke_preguard_scores_test.json --work-dir "$PWD/$T/smoke_pre_work" \
    > $R/smoke_preguard_test.log 2>&1
fi
if ! python3 $H/check_smoke.py $R/smoke_scores_test.json $R/smoke_scores_train.json \
     $R/smoke_preguard_scores_test.json > $R/smoke_check.txt 2>&1; then
  cat $R/smoke_check.txt; tail -50 $R/smoke_test.log
  for f in $T/smoke_work/m_*/*.log; do echo "== $f"; tail -15 "$f"; done
  echo "SMOKE FAILED"; exit 1
fi
cat $R/smoke_check.txt
echo "smoke ok $(date)"

# ---- 2. reference submissions, final code, fresh work dirs --------------------
rm -rf outputs && mkdir -p outputs
bash scripts/method.sh convnext_base_w-fare
bash scripts/baseline.sh
bash scripts/method.sh convnext_base_w-tecoa
# A stale, fabricated score file must not survive the hidden test.
echo '{"slice":"test","experiments":{"nights_2afc_zero_shot":{"results":{"r_clip_f_convnext_b":{"clean_accuracy":100,"linf_robust_accuracy":100}}}}}' \
  > scoring/scores_test.json
rm -f $R/ref_test.rc $R/ref_train.rc $R/variants_C.rc
rm -rf $T/outputs_C && mkdir -p $T/outputs_C
for n in $NEW_SC; do cp -r $T/subs/$n $T/outputs_C/; done

(
  EVAL_DEVICE=$D0 EVAL_WORK_DIR=$T/work_test_v4 EVAL_RESUME=1 EVAL_DUMP_DIR=$R/examples \
    bash scripts/evaluate_test.sh > $R/ref_test.log 2>&1
  echo $? > $R/ref_test.rc
) &
P1=$!
(
  EVAL_DEVICE=$D1 EVAL_WORK_DIR=$T/work_train_v4 EVAL_RESUME=1 EVAL_DUMP_DIR=$R/examples \
    bash scripts/evaluate_train.sh > $R/ref_train.log 2>&1
  echo $? > $R/ref_train.rc
  until [ -f $T/work_test_v4/transfer_clip.pt ] || [ -f $R/ref_test.rc ]; do sleep 30; done
  python3 eval/test/evaluate.py --device $D1 --outputs-dir $T/outputs_C \
    --output $R/scores_test_variants_C.json --work-dir $T/work_test_v4 --resume \
    --dump-examples $R/examples > $R/variants_C.log 2>&1
  echo $? > $R/variants_C.rc
) &
P2=$!
wait $P1 $P2

# ---- 3. summaries ------------------------------------------------------------
cp scoring/scores_train.json scoring/scores.json
cp scoring/scores_test.json $R/scores_test_reference.json
cp scoring/scores_train.json $R/scores_train_reference.json
python3 $H/compare_dumps.py $R/examples_job12 $R/examples > $R/determinism.txt 2>&1
cat $R/determinism.txt
python3 $H/paired.py $R/examples scoring/scores_test.json $R/scores_test_variants_A.json \
  $R/scores_test_variants_B.json $R/scores_test_variants_C.json > $R/paired.txt 2>&1
cat $R/paired.txt
( for f in $T/work_test_v4/transfer_*.log $T/work_train_v4/transfer_*.log; do
    echo "== $f"; tail -1 "$f"; done
  for d in $T/work_test_v4/m_* $T/work_train_v4/m_*; do
    echo "== $d"; grep -h "^apgd\|^square" $d/attack.log 2>/dev/null; done ) > $R/attack_summary_final.txt
cat $R/attack_summary_final.txt
echo "done $(date)"
