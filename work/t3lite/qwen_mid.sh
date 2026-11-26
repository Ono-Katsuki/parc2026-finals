#!/bin/zsh
# ★ 11/09 qwen_ep3 は 1525 step でディスク残 176MB(スワップ膨張)になり番が止めた → 1400 step の mid(約 1.6 エポック)で u40 の位置当てを ft7 と比べる
set -e
cd ~/dev/PARC2026_pre; L=work/t2eval/.mac_busy; PY=./venv/bin/python
while [ -f $L ]; do sleep 30; done; echo "qwen_mid $$" > $L; trap 'rm -f $L' EXIT
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
G=work/t3lite/ground5_Qwen3.5-0.8B_rot180_ft_gt_u40.json; [ -f $G ] && cp $G $G.keep
caffeinate -i $PY work/t3lite/vlm_ground5.py Qwen/Qwen3.5-0.8B rot180 --adapter work/t3lite/ft9_q08_s1400 --force-place 2>&1 | grep -E 'pick|place|秒/枚|Error' || true
mv $G work/t3lite/ground9_u40.json; [ -f $G.keep ] && mv $G.keep $G
[ "$($PY -c "import json;print(len(json.load(open('work/t3lite/ground9_u40.json'))))")" = 80 ] || { echo "件数が 80 でない"; exit 1; }
$PY -c "
import json,numpy as np
for f in ('ground8','ground9'):
    d=json.load(open(f'work/t3lite/{f}_u40.json')); pk=[r['pick_xy'] for r in d if r['pick_xy'] is not None]; pl=[r['place_xy'] for r in d if r.get('place_xy') is not None]
    print(f,'pick 中央',round(np.median(pk),2),'5cm内',sum(x<=5 for x in pk),'place 中央',round(np.median(pl),2),'5cm内',sum(x<=5 for x in pl),'n',len(pl))"
echo QWEN_MID_DONE
