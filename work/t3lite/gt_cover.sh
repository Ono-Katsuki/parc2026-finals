#!/bin/zsh
# ★ 11/10 Qwen の置き場所の網羅データ(gt_cover.py)。学習用 133 課題 × 16 枚 → gt_cover、試験用 u40 の評価 init(E 型の正解つき)→ gt_u40e
cd ~/dev/PARC2026_pre; PY=./venv/bin/python
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
for k in 0 1; do caffeinate -i $PY work/t3lite/gt_cover.py --out work/t3lite/gt_cover --n 16 --shard $k/2 > work/t3lite/gt_cover_$k.log 2>&1 & done; wait
[ "$(cat work/t3lite/gt_cover_?.log | grep -c GT_COVER_DONE)" = 2 ] || { echo "生成が完走せず停止"; exit 1; }
caffeinate -i $PY work/t3lite/gt_cover.py --out work/t3lite/gt_u40e --u40 > work/t3lite/gt_u40e.log 2>&1
grep -q GT_COVER_DONE work/t3lite/gt_u40e.log || { echo "u40 の生成が完走せず停止"; exit 1; }
echo GTCOVER_SH_DONE $(ls work/t3lite/gt_cover | wc -l) $(ls work/t3lite/gt_u40e | wc -l)
