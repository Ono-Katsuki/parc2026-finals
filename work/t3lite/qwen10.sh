#!/bin/zsh
# ★ 11/09 プールの T3 向きの手本から作った例 334(gt_t3d、u40 の評価 init と同じ画面 339 は除外)を 3 倍で足して Qwen 0.8B を 1 エポック。ft7 = ground8 と比べる
set -e
cd ~/dev/PARC2026_pre; L=work/t2eval/.mac_busy; PY=./venv/bin/python
until grep -qE "COV55_DONE|停止" work/t3lite/cov55.out 2>/dev/null; do sleep 30; done   # ★ ema.sh を先に
while [ -f $L ]; do sleep 30; done; echo "qwen10 $$" > $L; trap 'rm -f $L' EXIT
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
G=work/t3lite/ground5_Qwen3.5-0.8B_rot180_ft_gt_u40.json; [ -f $G ] && cp $G $G.keep
caffeinate -i $PY work/t3lite/vlm_ft5.py Qwen/Qwen3.5-0.8B work/t3lite/ft10_q08 --epochs 1 --data work/t3lite/gt_pool,work/t3lite/gt_train,work/t3lite/gt_t3d,work/t3lite/gt_t3d,work/t3lite/gt_t3d > work/t3lite/ft10.log 2>&1
grep -q FT_DONE work/t3lite/ft10.log || { echo "学習が完走せず停止"; exit 1; }
caffeinate -i $PY work/t3lite/vlm_ground5.py Qwen/Qwen3.5-0.8B rot180 --adapter work/t3lite/ft10_q08 --force-place 2>&1 | grep -E 'pick|place|秒/枚|Error' || true
mv $G work/t3lite/ground10_u40.json; [ -f $G.keep ] && mv $G.keep $G
[ "$($PY -c "import json;print(len(json.load(open('work/t3lite/ground10_u40.json'))))")" = 80 ] || { echo "件数が 80 でない"; exit 1; }
$PY -c "
import json,numpy as np
for f in ('ground8','ground10'):
    d=json.load(open(f'work/t3lite/{f}_u40.json')); pk=[r['pick_xy'] for r in d if r['pick_xy'] is not None]; pl=[r['place_xy'] for r in d if r.get('place_xy') is not None]
    print(f,'pick 中央',round(np.median(pk),2),'5cm内',sum(x<=5 for x in pk),'place 中央',round(np.median(pl),2),'5cm内',sum(x<=5 for x in pl),'n',len(pl))"
echo QWEN10_DONE
