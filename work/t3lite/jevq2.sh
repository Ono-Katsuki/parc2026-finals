#!/bin/zsh
cd ~/dev/PARC2026_pre; L=work/t2eval/.mac_busy
until ( set -o noclobber; echo "jevq2 $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1 ./venv/bin/python work/t3lite/jevq2.py > work/t3lite/jevq/jevq2.out 2>&1
