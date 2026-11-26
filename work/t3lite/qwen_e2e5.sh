#!/bin/zsh
# ★ 11/06 Qwen 0.8B に画面の点 + 高さを教える → カメラ行列で世界へ → 超ミニの頭。カメラは場面の 3 種(測定用に課題名で選ぶ。提出ではこの選び方は使えない)。
cd ~/dev/PARC2026_pre; L=work/t2eval/.mac_busy; PY=./venv/bin/python; D=work/t3lite/mini2
sleep 30; while [ -f $L ]; do sleep 30; done; echo "qwen_e2e5 $$" > $L
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
caffeinate -i $PY work/t3lite/vlm_ft5.py Qwen/Qwen3.5-0.8B work/t3lite/ft5_q08 --epochs 3 2>&1 | grep -E '学習の例|FT_DONE|Error'
$PY work/t3lite/vlm_ground5.py Qwen/Qwen3.5-0.8B rot180 --adapter work/t3lite/ft5_q08 2>&1 | grep -E 'pick|place|秒/枚|Error'
J=work/t3lite/ground5_Qwen3.5-0.8B_rot180_ft_gt_u40.json
for h in 2 4 4rel; do
  for k in 0 1 2; do $PY work/t3lite/mini_dagger.py eval --head $D/head_$h.pt --qwen-json $J --shard $k/3 --out $D/u40_q5_${h}_$k.json > $D/u40_q5_${h}_$k.log 2>&1 & done; wait
  echo "頭 $h + Qwen v5:"; grep -h -E 'EVAL_DONE|Traceback' $D/u40_q5_${h}_*.log | cut -c1-80
done
rm -f $L; echo QWEN_E2E5_DONE
