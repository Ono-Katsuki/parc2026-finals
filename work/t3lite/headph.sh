#!/bin/zsh
# ★ 11/09 プールの T3 向き手本(u55 分 1,372 本、評価 init と同じ画面 730 本は除外)を先生の答えで頭の学習へ。gtr 付け直し + u55 先生 + プール u55
#
set -e
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; L=work/t2eval/.mac_busy; R=work/t3lite/refd/dref4.pt; D=work/t3lite/mini17; mkdir -p $D; J=work/t3lite/ground8_u40.json
while [ -f $L ]; do sleep 30; done; echo "headph $$" > $L; trap 'rm -f $L' EXIT
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2 SENSE_CLIP=.1 SENSE_GATE=.012 TFIX=1 DREF_CLIP=.04 PLACE_HYS=1 PLACE_NEAR=.04 BOW_TYPE=1 ENDS_ALL=1
unset BOW BOW_ZERO RIM RIM_SIDE NEAR
$PY work/t3lite/mini3.py train --data work/t3lite/mini15/rl,work/t3lite/mini16/u0,$D/ph --head $D/head_p0.pt 2>&1 | grep -E '試行|周 60|Error|Traceback'
for k in 0 1 2; do caffeinate -i $PY work/t3lite/mini4.py eval --ref $R --head $D/head_p0.pt --qwen-json $J --shard $k/3 --out $D/u40_p0_$k.json > $D/u40_p0_$k.log 2>&1 & done; wait
[ "$(cat $D/u40_p0_*.log | grep -c EVAL_DONE)" = 3 ] || { echo "評価が完走せず停止"; exit 1; }
cat $D/u40_p0_*.log | grep EVAL_DONE | awk '{split($3,a,"/");s+=a[1];n+=a[2];l+=$5;c+=$7;x+=$9} END{print "頭 p0: 成功",s"/"n,"持ち上げ",l,"5cm",c,"衝突",x}'
$PY -c "
import json,glob; R=sum((json.load(open(f)) for f in sorted(glob.glob('$D/u40_p0_?.json'))),[]); print('  ep0',sum(r['success'] for r in R if r['ep']==0),'/40')"
grep -h "成功 True" $D/u40_p0_*.log | cut -c1-80 || true
echo HEADPH_DONE
