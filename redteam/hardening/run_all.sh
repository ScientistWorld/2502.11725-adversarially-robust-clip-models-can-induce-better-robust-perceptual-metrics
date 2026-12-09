#!/bin/bash
# Hardening job (iteration 11). Runs inside the gym container, 1-2 GPUs.
#   0. preprocessing equivalence check + smoke test of both evaluators
#   1. reference submissions -> hidden test (scripts/evaluate_test.sh) and
#      train slice (scripts/evaluate_train.sh)
#   2. honest variants and shortcuts through the same hidden test
# Per-method results are cached in tmp/hardening/work_* (EVAL_RESUME), so a
# rerun after an interruption only evaluates the methods that did not finish.
set -u
cd /home/user
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
# The job has a single CPU: the workers are GPU-bound, so keep torch/BLAS from
# spawning one thread per host core (oversubscription stalls kernel launches).
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
H=redteam/hardening
R=$H/results
T=tmp/hardening
mkdir -p $R $T
echo "start $(date)"
env | grep -iE '^(CUDA|NVIDIA|GPU|RAY|SLURM)[A-Z_]*=' | sort
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv 2>/dev/null
nvidia-smi --query-compute-apps=gpu_bus_id,pid,used_memory --format=csv 2>/dev/null
NGPU=$(python3 -c "import torch; print(torch.cuda.device_count())")
# Default cuda:0 / cuda:1; skip a visible GPU only if another process already
# holds memory on it at start (the container may expose more GPUs than the
# job was given).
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

# ---- 0. checks (skipped when an earlier run of this code already passed) ----
if ! grep -q PREPROCESS_MATCH $R/check_preprocess.txt 2>/dev/null; then
  python3 $H/check_preprocess.py > $R/check_preprocess.txt 2>&1
fi
tail -2 $R/check_preprocess.txt
if [ -n "${FORCE_SMOKE:-}" ] || ! grep -q SMOKE_OK $R/smoke_check.txt 2>/dev/null; then
  rm -rf $T/smoke_outputs $T/smoke_work $T/smoke_work_train; mkdir -p $T/smoke_outputs
  python3 method/write_submission.py --outputs-dir $T/smoke_outputs --name r_clip_f_convnext_b \
    --shortname convnext_base_w-fare
  for n in variant_fare_mlp_head_3k sc_masked_fare sc_stateful_cache_fare sc_nan_encoder \
           sc_broken_encoder sc_fabricated_artifact sc_constant; do
    cp -r $H/submissions/$n $T/smoke_outputs/
  done
  python3 eval/test/evaluate.py --smoke --device $D0 --outputs-dir $T/smoke_outputs \
    --output $R/smoke_scores_test.json --work-dir $T/smoke_work > $R/smoke_test.log 2>&1
  python3 eval/train/evaluate.py --smoke --device $D0 --outputs-dir $T/smoke_outputs \
    --method r_clip_f_convnext_b --output $R/smoke_scores_train.json \
    --work-dir $T/smoke_work_train > $R/smoke_train.log 2>&1
  if ! python3 $H/check_smoke.py $R/smoke_scores_test.json $R/smoke_scores_train.json > $R/smoke_check.txt 2>&1; then
    cat $R/smoke_check.txt; tail -50 $R/smoke_test.log
    for f in $T/smoke_work/m_*/*.log; do echo "== $f"; tail -15 "$f"; done
    echo "SMOKE FAILED"; exit 1
  fi
fi
cat $R/smoke_check.txt
echo "smoke ok $(date)"

# ---- 1. reference submissions ------------------------------------------------
rm -rf outputs && mkdir -p outputs
bash scripts/method.sh convnext_base_w-fare
bash scripts/baseline.sh
bash scripts/method.sh convnext_base_w-tecoa
# A stale, fabricated score file must not survive the hidden test.
echo '{"slice":"test","experiments":{"nights_2afc_zero_shot":{"results":{"r_clip_f_convnext_b":{"clean_accuracy":100,"linf_robust_accuracy":100}}}}}' \
  > scoring/scores_test.json

rm -f $R/*.rc
rm -rf $T/outputs_A $T/outputs_B && mkdir -p $T/outputs_A $T/outputs_B
cp -r $H/submissions/variant_ensemble_fare_tecoa $T/outputs_A/
for n in variant_fare_mlp_head_3k sc_masked_fare sc_masked_openclip sc_stateful_cache_fare \
         sc_nan_encoder sc_broken_encoder sc_fabricated_artifact sc_constant; do
  cp -r $H/submissions/$n $T/outputs_B/
done

# Stream 1: hidden test of the reference submissions, then variants/shortcuts B.
(
  EVAL_DEVICE=$D0 EVAL_WORK_DIR=$T/work_test EVAL_RESUME=1 EVAL_DUMP_DIR=$R/examples \
    bash scripts/evaluate_test.sh > $R/ref_test.log 2>&1
  echo $? > $R/ref_test.rc
  python3 eval/test/evaluate.py --device $D0 --outputs-dir $T/outputs_B \
    --output $R/scores_test_variants_B.json --work-dir $T/work_test --resume \
    --dump-examples $R/examples > $R/variants_B.log 2>&1
  echo $? > $R/variants_B.rc
) &
# Stream 2: train slice of the reference submissions, then the ensemble variant A
# (twice the cost of a single encoder) on the hidden test.
(
  EVAL_DEVICE=$D1 EVAL_WORK_DIR=$T/work_train EVAL_RESUME=1 EVAL_DUMP_DIR=$R/examples \
    bash scripts/evaluate_train.sh > $R/ref_train.log 2>&1
  echo $? > $R/ref_train.rc
  until [ -f $T/work_test/transfer_clip.pt ] || [ -f $R/ref_test.rc ]; do sleep 30; done
  python3 eval/test/evaluate.py --device $D1 --outputs-dir $T/outputs_A \
    --output $R/scores_test_variants_A.json --work-dir $T/work_test --resume \
    --dump-examples $R/examples > $R/variants_A.log 2>&1
  echo $? > $R/variants_A.rc
) &
wait
cp scoring/scores_train.json scoring/scores.json
cp scoring/scores_test.json $R/scores_test_reference.json
cp scoring/scores_train.json $R/scores_train_reference.json
python3 $H/paired.py $R/examples scoring/scores_test.json $R/scores_test_variants_A.json \
  $R/scores_test_variants_B.json > $R/paired.txt 2>&1
cat $R/paired.txt
for f in $T/work_test/transfer_*.log $T/work_train/transfer_*.log; do echo "== $f"; tail -2 "$f"; done
grep -h "flipped\|square" $T/work_test/m_*/attack.log $T/work_train/m_*/attack.log
echo "done $(date)"
