#!/bin/bash
# Iteration-11 hardening job: smoke test, reference runs on the hidden test and
# the train slice, then honest variants and shortcuts (redteam/hardening/).
set -e
cd /home/user
bash redteam/hardening/run_all.sh
