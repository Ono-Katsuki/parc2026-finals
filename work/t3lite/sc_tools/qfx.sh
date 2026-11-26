#!/bin/zsh
# 固定物の点を Qwen に教える: ft13k → ft15k(gt_fx 660 + 忘れ止め 600)→ 物差し gt_fx_r で A・B の誤差
setopt null_glob; cd ~/dev/PARC2026_pre || exit 1
PY=./venv/bin/python; S=work/t3lite
L=work/t2eval/.mac_busy; until ( set -o noclobber; echo "qfx $$" > $L ) 2>/dev/null; do sleep 20; done
die() { echo "$(date +%H:%M) 停止: $1"; rm -f $L; exit 1; }
[ $(df -k ~ | tail -1 | awk '{print int($4/1048576)}') -ge 5 ] || die "空きが 5GB 未満"
[ "$(ls $S/gt_fx | wc -l | tr -d ' ')" = 660 ] || die "gt_fx が 660 枚でない"
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
if ! grep -q FT_DONE $S/ft15k_q08.log 2>/dev/null; then
  caffeinate -i $PY $S/vlm_ft5.py Qwen/Qwen3.5-0.8B $S/ft15k_q08 --epochs 1 --lr 1e-4 --resume $S/ft13k_q08 --data $S/gt_fx --replay $S/gt_pool,$S/gt_train,$S/gt_t3d,$S/gt_cover,$S/gt_cad,$S/gt_off --replay-n 600 > $S/ft15k_q08.log 2>&1 < /dev/null
  grep -q FT_DONE $S/ft15k_q08.log || die "学習 ft15k"
fi
echo "$(date +%H:%M) ft15k: $(grep '学習の例' $S/ft15k_q08.log | cut -c1-120) $(grep 'step' $S/ft15k_q08.log | tail -1 | cut -c1-80)"
$PY $S/fx_qeval.py $S/ft15k_q08 --gt $S/gt_fx_r --out $S/fx_qeval15.json 2>&1 < /dev/null | grep -a "mm\|FX_QEVAL_DONE\|Error" || die "精度試験"
rm -f $L; echo "$(date +%H:%M) QFX_DONE"
