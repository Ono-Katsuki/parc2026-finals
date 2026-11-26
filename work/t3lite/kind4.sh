#!/bin/zsh
# ★ 11/18 切り出しつきの種類の網 kind4(名前分岐の通し比較 P_DONE の後、ロックで直列)。印 KIND4_DONE
cd ~/dev/PARC2026_pre; L=work/t2eval/.mac_busy
until grep -q P_DONE work/t3lite/e2eq_p.out 2>/dev/null; do sleep 30; done
until ( set -o noclobber; echo "kind4 $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1 ./venv/bin/python work/t3lite/kind_net2.py --seed 0 --out work/t3lite/kindd/kind4_s0.pt > work/t3lite/kindd/kind4_s0.out 2>&1
echo "$(date +%H:%M) KIND4_DONE" >> work/t3lite/kindd/kind4_s0.out
