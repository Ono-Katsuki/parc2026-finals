#!/bin/zsh
# 10/05 「先生 K step → R1」の確認(K=0/8/16/32、元エピソード 40 本)。R1 のサーバ 8017 が起きている前提。
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" MPLBACKEND=Agg PYTHONUNBUFFERED=1
curl -s -o /dev/null http://127.0.0.1:8017/health || { echo "★ サーバ 8017 が居ない"; exit 1; }
./venv/bin/python work/teacher/handback_check.py --n 40 --ks 0,8,16,32 --out work/teacher/handback_1005.json > work/logs/handback_1005.log 2>&1
echo "$(date '+%m/%d %H:%M') HANDBACK_DONE" >> work/logs/handback_1005.log
