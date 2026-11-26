#!/bin/zsh
cd ~/dev/PARC2026_pre; until grep -q "JEVQ2_DONE\|Traceback" work/t3lite/jevq/jevq2.out; do sleep 20; done
PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1 ./venv/bin/python work/t3lite/jevq3.py > work/t3lite/jevq/jevq3.out 2>&1
