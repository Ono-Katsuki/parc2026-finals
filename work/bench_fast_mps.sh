#!/bin/zsh
# 高速トレーナーの MPS ベンチ。3条件を直列に。秒/step と 本/秒 を出す
cd ~/dev/PARC2026_pre
export HF_HOME="$HOME/dev/PARC2026_pre/finals_pi/model_weights/hf_cache" HF_HUB_CACHE="$HOME/dev/PARC2026_pre/finals_pi/model_weights/hf_cache" PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre"
COMMON=(--policy finals_pi/model_weights/policy --data work/pool_official_flat --labels work/t3_labels_official.csv
  --holdout 0 --holdout-file work/evalcfg/t3_holdout_stems.txt --boundary-stride 1 --surface expert --lr 2.5e-5
  --batch 2 --device mps --bench 20 --out work/bench_fast_tmp)
for cond in ${=CONDS:-joint:1 cached:1 cached:8}; do
  set -- ${(s.:.)cond}
  echo "=== path=$1 k=$2 $(date '+%H:%M:%S') ==="
  ./venv/bin/python work/train_sft_pi05_fast.py "${COMMON[@]}" --path $1 --k-noise $2 2>&1 | grep -vE "WARNING|^Gym|^Please|^See" | tail -12
done
echo "=== 完了 $(date '+%H:%M:%S') ==="
