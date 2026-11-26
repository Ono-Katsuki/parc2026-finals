#!/bin/zsh
# ★ 11/04 v2(掴む位置と置く位置): 素の 0.8B の基準 → LoRA(vlm_ft2.py)→ 試験。u40 の 80 枚(置き場所の正解は 46 枚)
cd ~/dev/PARC2026_pre
L=work/t2eval/.mac_busy; while [ -f $L ]; do sleep 60; done; echo "vlm_ft2 $$" > $L
PYTHONPATH=. ./venv/bin/python work/t3lite/vlm_ground2.py Qwen/Qwen3.5-0.8B rot180 2>&1 | grep -E 'Qwen/|秒/枚'
caffeinate -i ./venv/bin/python work/t3lite/vlm_ft2.py Qwen/Qwen3.5-0.8B work/t3lite/ft2_q08 --epochs 2 2>&1 | grep -E '学習の例|step 150|step 300|FT_DONE|Error'
PYTHONPATH=. ./venv/bin/python work/t3lite/vlm_ground2.py Qwen/Qwen3.5-0.8B rot180 --adapter work/t3lite/ft2_q08 2>&1 | grep -E 'Qwen/|秒/枚'
rm -f $L; echo FT2_RUN_DONE
