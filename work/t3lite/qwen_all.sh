#!/bin/zsh
# ★ 11/07 全プールの後付けラベル + gt_train で Qwen 0.8B を学習(u55 の課題は入らない)→ u40 の位置当て。
cd ~/dev/PARC2026_pre; L=work/t2eval/.mac_busy; PY=./venv/bin/python
while [ -f $L ]; do sleep 30; done; echo "qwen_all $$" > $L
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
caffeinate -i $PY work/t3lite/vlm_ft5.py Qwen/Qwen3.5-0.8B work/t3lite/ft7_q08 --epochs 1 --data work/t3lite/gt_pool,work/t3lite/gt_train > work/t3lite/ft7.log 2>&1
caffeinate -i $PY work/t3lite/vlm_ground5.py Qwen/Qwen3.5-0.8B rot180 --adapter work/t3lite/ft7_q08 2>&1 | grep -E 'pick|place|秒/枚|Error' 
mv work/t3lite/ground5_Qwen3.5-0.8B_rot180_ft_gt_u40.json work/t3lite/ground7_u40.json; cp work/t3lite/ground5_ft5_q08_u40.json work/t3lite/ground5_Qwen3.5-0.8B_rot180_ft_gt_u40.json
rm -f $L; echo QWEN_ALL_DONE
