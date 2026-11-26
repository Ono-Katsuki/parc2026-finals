#!/bin/zsh
# ★ 11/09 ユーザーの指示→ u55 以外の T3 向き(18,328 本)を全部、続けて順方向(10,689 本)も全部、頭の学習データへ。pool_head(u55 分)の後
cd ~/dev/PARC2026_pre
until grep -q "POOL_HEAD_DONE" work/t3lite/pool_head.log 2>/dev/null; do sleep 60; done
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1 SENSE_CLIP=.1 SENSE_GATE=.012 DREF_CLIP=.04 PLACE_HYS=1 PLACE_NEAR=.04 TFIX=1
caffeinate -i ./venv/bin/python work/t3lite/pool_head.py --out work/t3lite/mini17/ph2 --others 1 > work/t3lite/pool_head2.log 2>&1; tail -1 work/t3lite/pool_head2.log
caffeinate -i ./venv/bin/python work/t3lite/pool_head.py --out work/t3lite/mini17/ph3 --fwd 1 > work/t3lite/pool_head3.log 2>&1; tail -1 work/t3lite/pool_head3.log
echo POOL_HEAD2_DONE
