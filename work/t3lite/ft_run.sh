#!/bin/zsh
# ★ 11/04 位置当ての軽いチューニング: 0.8B を LoRA で(vlm_ft.py)→ u40 の 80 枚で試験(vlm_ground.py --adapter)。Mac の列の後に
cd ~/dev/PARC2026_pre
L=work/t2eval/.mac_busy; while [ -f $L ]; do sleep 60; done; echo "vlm_ft $$" > $L
caffeinate -i ./venv/bin/python work/t3lite/vlm_ft.py Qwen/Qwen3.5-0.8B work/t3lite/ft_q08 --epochs 2 2>&1 | grep -vE 'Warn|warn|it/s]'
PYTHONPATH=. ./venv/bin/python work/t3lite/vlm_ground.py Qwen/Qwen3.5-0.8B rot180 --adapter work/t3lite/ft_q08 2>&1 | grep 'Qwen/'
rm -f $L; echo FT_RUN_DONE
