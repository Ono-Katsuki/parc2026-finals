#!/bin/zsh
cd ~/dev/PARC2026_pre
until grep -q PL_DONE work/t3lite/e2eq_pl.out 2>/dev/null; do sleep 30; done
L=work/t2eval/.mac_busy
until ( set -o noclobber; echo "kind3 $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1 ./venv/bin/python work/t3lite/kind_net.py --ref work/t3sub_k/model_weights/yaw.pt --per 3000 --epochs 120 --out work/t3lite/kindd/kind3.pt > work/t3lite/kindd/kind3.out 2>&1
