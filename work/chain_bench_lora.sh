#!/bin/zsh
# base起点A/B完走後に expert_vislora 面の20stepベンチ(勾配プローブ+メモリ+速度)
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw
export PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre"
while pgrep -f "chain_train_base2.sh" > /dev/null; do sleep 180; done
echo "=== vislora ベンチ $(date '+%H:%M') ==="
PARC_LORA_PROBE=1 ./venv/bin/python work/train_sft_pi05.py \
  --policy work/pi05_libero_base_bf16 \
  --data work/pool_t3_v5_flat --labels work/t3_labels_v5.csv \
  --holdout 0 --holdout-file work/evalcfg/t3_holdout_v5.txt \
  --boundary-stride 1 --surface expert_vislora --lr 2.5e-5 \
  --bench 20 --batch 2 --out work/sft_t3_vislora_bench > work/t3_vislora_bench.log 2>&1
grep -E "勾配プローブ|LoRA|ベンチ完了|Error|memory" work/t3_vislora_bench.log | tail -8
echo "=== ベンチ完了 $(date '+%H:%M') ==="
