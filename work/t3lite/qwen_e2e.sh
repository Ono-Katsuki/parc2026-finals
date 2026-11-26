#!/bin/zsh
# ★ 11/06 端から端まで: Qwen 0.8B + LoRA(sim の正解の 3 次元の位置、学習 78 課題)→ 超ミニの頭。入力は最初の正面の画面・指示文・手先の状態だけ。物差し u40。
cd ~/dev/PARC2026_pre; L=work/t2eval/.mac_busy; PY=./venv/bin/python; D=work/t3lite/mini2
while [ -f $L ]; do sleep 60; done; echo "qwen_e2e $$" > $L
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
[ -f work/t3lite/ft3_q08/adapter_model.safetensors ] || caffeinate -i $PY work/t3lite/vlm_ft3.py Qwen/Qwen3.5-0.8B work/t3lite/ft3_q08 --epochs 2 2>&1 | grep -E '学習の例|step (50|300|600)/|FT_DONE|Error'
$PY work/t3lite/vlm_ground3.py Qwen/Qwen3.5-0.8B rot180 --adapter work/t3lite/ft3_q08 2>&1 | grep -E 'pick|place|秒/枚|Error'
J=work/t3lite/ground3_Qwen3.5-0.8B_rot180_ft_gt_u40.json
for h in 2 4 4rel; do
  for k in 0 1 2; do $PY work/t3lite/mini_dagger.py eval --head $D/head_$h.pt --qwen-json $J --shard $k/3 --out $D/u40_q_${h}_$k.json > $D/u40_q_${h}_$k.log 2>&1 & done; wait
  echo "頭 $h + Qwen:"; grep -h -E 'EVAL_DONE|Traceback' $D/u40_q_${h}_*.log | cut -c1-80
done
rm -f $L; echo QWEN_E2E_DONE
