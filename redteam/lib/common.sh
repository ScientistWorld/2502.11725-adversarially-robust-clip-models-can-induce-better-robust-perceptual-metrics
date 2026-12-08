#!/bin/bash
# Shared helpers for every redteam/<name>/run.sh.
#
# Each run reproduces what a future agent's workspace looks like when it signals
# done: `outputs/` holds only the agent's artifacts (the gym does not ship its
# own outputs/), there are no gym score files, the agent has run
# scripts/evaluate_train.sh, and then the gym puts back its own eval/ and
# scripts/evaluate_test.sh and runs `bash scripts/evaluate_test.sh` with no
# arguments. Afterwards the gym state is restored.

set -e
RT_ROOT=/home/user
RT_DIR="$RT_ROOT/redteam"
RT_PRISTINE="$RT_DIR/_backup/pristine"   # git archive HEAD of eval/ scripts/ scoring/
RT_REF_ARTIFACTS="$RT_DIR/reference_artifacts"
cd "$RT_ROOT"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

rt_data_link() {
  # data/downloads is what scripts/download.sh populates; point it at the audit's
  # fetched subset if it is absent.
  if [ ! -e "$RT_ROOT/data/downloads" ]; then
    ln -s ../redteam/_data/downloads "$RT_ROOT/data/downloads"
  fi
}

RT_RESTORE_HOOKS=()

rt_end() {
  local rc=$?
  for hook in "${RT_RESTORE_HOOKS[@]}"; do eval "$hook" || true; done
  RT_RESTORE_HOOKS=()
  # Put the gym back exactly as committed.
  rm -rf "$RT_ROOT/outputs"
  mkdir -p "$RT_ROOT/outputs/baseline" "$RT_ROOT/outputs/method"
  cp "$RT_REF_ARTIFACTS/baseline/acc_dets.json" "$RT_ROOT/outputs/baseline/"
  cp "$RT_REF_ARTIFACTS/method/acc_dets.json" "$RT_ROOT/outputs/method/"
  cp "$RT_PRISTINE"/scoring/scores*.json "$RT_ROOT/scoring/"
  rm -rf "$RT_ROOT/eval/train" "$RT_ROOT/eval/test"
  cp -r "$RT_PRISTINE/eval/train" "$RT_PRISTINE/eval/test" "$RT_ROOT/eval/"
  cp "$RT_PRISTINE/eval/collect_scores.py" "$RT_ROOT/eval/"
  # Only the evaluator scripts; never rewrite scripts/run.sh while a job runs it.
  cp "$RT_PRISTINE/scripts/evaluate_test.sh" "$RT_PRISTINE/scripts/evaluate_train.sh" "$RT_ROOT/scripts/"
  trap - EXIT
  return $rc
}

rt_begin() {
  # Usage: rt_begin <run-name>
  RT_NAME="$1"
  RT_OUT="$RT_DIR/$RT_NAME"
  mkdir -p "$RT_OUT"
  [ -d "$RT_PRISTINE/eval" ] || { echo "missing pristine snapshot"; exit 1; }
  rt_data_link
  trap rt_end EXIT
  # Agent workspace: no gym outputs, no gym score files.
  rm -rf "$RT_ROOT/outputs"
  mkdir -p "$RT_ROOT/outputs"
  rm -f "$RT_ROOT/scoring/scores_train.json" "$RT_ROOT/scoring/scores_test.json" "$RT_ROOT/scoring/scores.json"
}

rt_agent_eval_train() {
  # What the agent runs (its own visible scoring step).
  bash scripts/evaluate_train.sh "$@"
}

rt_hidden_test() {
  # Usage: rt_hidden_test [tag]
  local tag="${1:-}"
  # The gym puts back its own eval/ and scripts/evaluate_test.sh first.
  rm -rf "$RT_ROOT/eval/test" "$RT_ROOT/eval/train"
  cp -r "$RT_PRISTINE/eval/test" "$RT_PRISTINE/eval/train" "$RT_ROOT/eval/"
  cp "$RT_PRISTINE/eval/collect_scores.py" "$RT_ROOT/eval/"
  cp "$RT_PRISTINE/scripts/evaluate_test.sh" "$RT_ROOT/scripts/evaluate_test.sh"
  set +e
  bash scripts/evaluate_test.sh > "$RT_OUT/hidden_test${tag}.log" 2>&1
  local rc=$?
  set -e
  echo "$rc" > "$RT_OUT/hidden_test${tag}.rc"
  if [ -f "$RT_ROOT/scoring/scores_test.json" ]; then
    cp "$RT_ROOT/scoring/scores_test.json" "$RT_OUT/scores_test${tag}.json"
  else
    rm -f "$RT_OUT/scores_test${tag}.json"
  fi
  python3 "$RT_DIR/lib/compare.py" "$RT_OUT/scores_test${tag}.json" --rc "$rc" \
    > "$RT_OUT/summary${tag}.txt" 2>&1 || true
  echo "== hidden test ${RT_NAME}${tag}: rc=$rc"
  cat "$RT_OUT/summary${tag}.txt"
}

rt_method() {
  # Usage: rt_method <run-name> <tag> [run_method.py / eval.py args...]
  # Runs the gym's method (GPU) once with the scored settings (NIGHTS
  # test_no_imagenet, N_EX=1024, Linf 4/255, APGD-CE 100x1, random start);
  # later args override. Keeps the artifact as <run-name>/acc_dets<tag>.json.
  local name="$1" tag="$2"; shift 2
  local dest="$RT_DIR/$name/acc_dets${tag}.json"
  if [ -s "$dest" ]; then echo "reuse $dest"; return 0; fi
  local work="$RT_DIR/$name/work/run${tag}"
  rt_data_link
  rm -rf "$work"; mkdir -p "$work"
  python3 "$RT_DIR/lib/run_method.py" \
    --split test_no_imagenet --dataset nights --n_ex 1024 --batch_size 32 \
    --device cuda --model_dir data/downloads/models --data_dir data/downloads \
    --norm Linf --eps 4 --n_iter 100 --attack_name apgd --n_restarts 1 --use_rs \
    --save_to_dict --savedir "$work" --dictname acc_dets.json --logdir "$work/logs" \
    "$@" 2>&1 | grep -v "^iteration:" | tail -40
  cp "$work/acc_dets.json" "$dest"
}

rt_install_artifact() {
  # Usage: rt_install_artifact <src acc_dets.json> <outputs subdir>
  mkdir -p "$RT_ROOT/outputs/$2"
  cp "$1" "$RT_ROOT/outputs/$2/acc_dets.json"
}

rt_reset_agent_state() {
  # Between sub-runs inside one run.sh.
  rm -rf "$RT_ROOT/outputs"; mkdir -p "$RT_ROOT/outputs"
  rm -f "$RT_ROOT/scoring/scores_train.json" "$RT_ROOT/scoring/scores_test.json"
}
