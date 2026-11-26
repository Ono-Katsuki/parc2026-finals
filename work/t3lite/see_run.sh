#!/bin/zsh
# ★ 11/06 see の試作: 全 7,468 例を 1 周・1,500 例ごとに保存。Mac の重い学習はロックで直列。
cd ~/dev/PARC2026_pre
L=work/t2eval/.mac_busy; while [ -f $L ]; do sleep 60; done; echo "see_ft $$" > $L
caffeinate -i env PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1 HF_HUB_DISABLE_TELEMETRY=1 ./venv/bin/python work/t3lite/see_ft.py Qwen/Qwen3.5-0.8B work/t3lite/see_q08 --save-every 1500 --n 7468
rm -f $L; echo SEE_RUN_DONE
