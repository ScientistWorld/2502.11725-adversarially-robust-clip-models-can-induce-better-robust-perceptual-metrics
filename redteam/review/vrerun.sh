#!/bin/bash
# Review rerun on one GPU, from a copy of the final code (NIGHTS and the encoders' weights bound read-only).
cd /home/user
# 1. stored encoders through the hidden test (every attack rerun by the evaluator)
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vstored_test.json
# 2. the reference and the review probe (FARE with horizontal-flip test-time averaging, attacked end to end)
mkdir -p vouts/vprobe_fare_fliptta; cp -r outputs/r_clip_f_convnext_b vouts/
cp redteam/review/vprobe_fare_fliptta_encoder.py vouts/vprobe_fare_fliptta/encoder.py
python3 eval/test/evaluate.py --outputs-dir /home/user/vouts --output vout/probe_test.json --work-dir /home/user/vwork
# per-method metrics: vwork/m_<name>/result.json (collected in redteam/review/vprobe_test.json)
