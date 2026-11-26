#!/bin/bash
# ★ 11/20 11:35 掴み方の網(kind)を全重ねの画(c7_all)入りで学習し直す。根拠: 掴み方の値を摂動なしの回の値に差し替えると cs60 全重ね 32 → 39(得 8 失 1)。印 KN_DONE
cd /root/kn || exit 1; export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1; PY=/root/simenv/bin/python; A="--ref work/t3sub_k/model_weights/yaw.pt --noise .08"
KN_EXTRA=gt_view3 KN_EVAL=work/t3lite/kindd/kind6.pt $PY kn/kind_net.py $A --per 3000 --out /dev/null 2>&1 | grep -v Warning | grep -a "学習\|見当\|DONE\|Error\|Traceback" 
KN_EXTRA=gt_view3,c7_all $PY kn/kind_net.py $A --per 3000 --epochs 120 --out work/t3lite/kindd/kind8a.pt 2>&1 | grep -a "学習\|周 \|見当\|DONE\|Error\|Traceback"
KN_EXTRA=gt_view3,c7_all $PY kn/kind_net.py $A --per 12000 --epochs 120 --out work/t3lite/kindd/kind8b.pt 2>&1 | grep -a "学習\|周 \|見当\|DONE\|Error\|Traceback"
echo KN_DONE
