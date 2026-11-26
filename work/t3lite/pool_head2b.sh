#!/bin/zsh
# ★ 11/10 pool_head2 の続き(メモリ 8.4GB でスワップ空回り → 15,524 本で一旦停止)。ph2 は先頭 $1 本を飛ばして続き、その後 ph3(順方向 10,689 本)
cd ~/dev/PARC2026_pre
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1 SENSE_CLIP=.1 SENSE_GATE=.012 DREF_CLIP=.04 PLACE_HYS=1 PLACE_NEAR=.04 TFIX=1
caffeinate -i ./venv/bin/python work/t3lite/pool_head.py --out work/t3lite/mini17/ph2 --others 1 --skip $1 > work/t3lite/pool_head2b.log 2>&1; tail -1 work/t3lite/pool_head2b.log
caffeinate -i ./venv/bin/python work/t3lite/pool_head.py --out work/t3lite/mini17/ph3 --fwd 1 > work/t3lite/pool_head3.log 2>&1; tail -1 work/t3lite/pool_head3.log
echo POOL_HEAD2_DONE
