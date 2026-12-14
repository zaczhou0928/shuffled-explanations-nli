#!/usr/bin/env bash
# Full experiment pipeline: tune the learning rate on the baseline, then run every group.
set -u
export PYTHONIOENCODING=utf8
PY=.venv/Scripts/python.exe
mkdir -p logs
$PY src/run_queue.py --group tune >> logs/tune.log 2>&1
LR=$($PY src/pick_lr.py)
echo "selected lr: $LR" | tee logs/selected_lr.txt
# seeds 5-9 ("replicate") were run only after results/replication_hypotheses.md was written
$PY src/run_queue.py --group core shuffle component replicate lowdata tokloss lowdata_long baseline --lr "$LR" >> logs/main.log 2>&1
# loss that each student (seeds 0-2) assigns to held-out explanations in each form
$PY src/probe_expl.py '^(A|B|C|Clocal|Cchunk|D|E|F)(-n999|-n999e18)?_s[0-2]$' > logs/probe.log 2>&1
$PY src/analyze.py > results/analysis/_last_stdout.txt 2>&1
grep -c "done" logs/main.log
