#!/bin/zsh
# 余裕(最小距離)の下見を 3 プールで順に回す(低優先度、収集と同居)。nohup zsh work/run_clearance_probe.sh &
cd ~/dev/PARC2026_pre; export PYTHONPATH=$HOME/dev/LIBERO-plus; mkdir -p work/clearance
for spec in "pool_mac_t12 oft 80" "pool_mac_t12_pi pi 80" "pool_fast_t12 human 60"; do
  set -- ${=spec}
  [ -s work/clearance/$2.csv ] && grep -q DONE work/logs/clearance_$2.log 2>/dev/null && continue
  nice -n 15 ./venv/bin/python work/clearance_probe.py --pool work/$1 --limit $3 --per-task 2 --out work/clearance/$2.csv > work/logs/clearance_$2.log 2>&1
done
echo "$(date '+%m/%d %H:%M') CLEARANCE_ALL_DONE" >> work/logs/clearance_all.log
