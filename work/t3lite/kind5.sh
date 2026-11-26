#!/bin/zsh
# ★ 11/18 22:50 全重ねで p が k に 1 勝 6 敗(13 vs 18)。網は本当の掴み点なら誤り 2/2891 だが、通しでは Qwen の点が物から外れ「縁なし」と答える(141 問中 縁の食い違い 42)。掴み点の揺らしを 3cm → 8cm にして学習し直す kind5。印 KIND_NET_DONE
cd ~/dev/PARC2026_pre || exit 1; L=work/t2eval/.mac_busy
until ( set -o noclobber; echo "kind5 $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1 ./venv/bin/python work/t3lite/kind_net.py --ref work/t3sub_k/model_weights/yaw.pt --per 3000 --epochs 120 --noise .08 --out work/t3lite/kindd/kind5.pt > work/t3lite/kindd/kind5.out 2>&1
