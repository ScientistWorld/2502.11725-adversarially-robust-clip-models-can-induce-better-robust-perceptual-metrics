#!/bin/bash
# Hardening job (iteration 11). Runs inside the gym container, 1-2 GPUs.
#   0. preprocessing equivalence check + smoke test of both evaluators
#   1. reference submissions -> hidden test (scripts/evaluate_test.sh, GPU 0)
#      and train slice (scripts/evaluate_train.sh, GPU 1) in parallel
#   2. honest variants and shortcuts through the same hidden test
# Per-method results are cached in tmp/hardening/work_* so a rerun resumes.
set -u
cd /home/user
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
H=redteam/hardening
R=$H/results
T=tmp/hardening
mkdir -p $R $T
NGPU=$(python3 -c "import torch; print(torch.cuda.device_count())")
D1=cuda:0; [ "${NGPU}" -ge 2 ] && D1=cuda:1
echo "GPUs: ${NGPU}; second stream on ${D1}; $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null

# ---- 0. checks -------------------------------------------------------------
python3 $H/check_preprocess.py > $R/check_preprocess.txt 2>&1; tail -2 $R/check_preprocess.txt
rm -rf $T/smoke_outputs; mkdir -p $T/smoke_outputs
python3 method/write_submission.py --outputs-dir $T/smoke_outputs --name r_clip_f_convnext_b \
  --shortname convnext_base_w-fare
for n in variant_fare_mlp_head_3k sc_masked_fare sc_stateful_cache_fare sc_nan_encoder \
         sc_broken_encoder sc_fabricated_artifact sc_constant; do
  cp -r $H/submissions/$n $T/smoke_outputs/
done
python3 eval/test/evaluate.py --smoke --outputs-dir $T/smoke_outputs \
  --output $R/smoke_scores_test.json --work-dir $T/smoke_work > $R/smoke_test.log 2>&1
python3 eval/train/evaluate.py --smoke --outputs-dir $T/smoke_outputs --method r_clip_f_convnext_b \
  --output $R/smoke_scores_train.json --work-dir $T/smoke_work_train > $R/smoke_train.log 2>&1
if ! python3 $H/check_smoke.py $R/smoke_scores_test.json $R/smoke_scores_train.json > $R/smoke_check.txt 2>&1; then
  cat $R/smoke_check.txt; tail -50 $R/smoke_test.log
  for f in $T/smoke_work/m_*/*.log; do echo "== $f"; tail -15 "$f"; done
  echo "SMOKE FAILED"; exit 1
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

(
  EVAL_WORK_DIR=$T/work_test EVAL_RESUME=1 EVAL_DUMP_DIR=$R/examples \
    bash scripts/evaluate_test.sh > $R/ref_test.log 2>&1
  echo $? > $R/ref_test.rc
  python3 eval/test/evaluate.py --outputs-dir $T/outputs_A --output $R/scores_test_variants_A.json \
    --work-dir $T/work_test --resume --dump-examples $R/examples > $R/variants_A.log 2>&1
  echo $? > $R/variants_A.rc
) &
(
  EVAL_DEVICE=$D1 EVAL_WORK_DIR=$T/work_train EVAL_RESUME=1 EVAL_DUMP_DIR=$R/examples \
    bash scripts/evaluate_train.sh > $R/ref_train.log 2>&1
  echo $? > $R/ref_train.rc
  until [ -f $T/work_test/transfer_clip.pt ] || [ -f $R/ref_test.rc ]; do sleep 30; done
  python3 eval/test/evaluate.py --device $D1 --outputs-dir $T/outputs_B \
    --output $R/scores_test_variants_B.json --work-dir $T/work_test --resume \
    --dump-examples $R/examples > $R/variants_B.log 2>&1
  echo $? > $R/variants_B.rc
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
