#!/bin/zsh
# ★ 11/10 先生 = つかえ対策(RETRY)+ 置く判定のヒステリシス + 縁は種類 2 ビット。頭の入力 = 種類 2 ビット + 持ち判定 3 ビット(HFEAT、腕の状態の履歴だけ)。
#   既存の手本(gtr・u55 先生・プールの T3 手本)を全部付け直して頭 → u40(mini4、ground810 = 掴む ft7・置く ft10)
set -e
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; L=work/t2eval/.mac_busy; R=work/t3lite/refd/dref5.pt; D=work/t3lite/mini20; mkdir -p $D; J=work/t3lite/ground810_u40.json
until grep -qE "GEN220_DONE|停止" work/t3lite/gen220.out 2>/dev/null; do sleep 60; done
while [ -f $L ]; do sleep 30; done; echo "hfeat $$" > $L; trap 'rm -f $L' EXIT
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2 SENSE_CLIP=.1 SENSE_GATE=.012 TFIX=1 DREF_CLIP=.04 PLACE_HYS=1 PLACE_NEAR=.04 BOW_TYPE=1 HFEAT=1 RETRY=1
unset BOW BOW_ZERO RIM RIM_SIDE NEAR HELD_W
S=work/t3lite; SRC=$S/mini7/r0,$S/mini7/r1,$S/mini7/r2,$S/mini7/r3,$S/mini7/r4,$S/mini7/r5,$S/mini11/r6,$S/mini11/r7,$S/mini12/r8,$S/mini12/r9,$S/mini13/r10,$S/mini13/r11,$S/mini14/r0,$S/mini14/r1
$PY $S/relabel.py --data $SRC --out $D/rl 2>&1 | tail -1
$PY $S/relabel.py --data $S/mini16/u0 --out $D/rlu --bddl work/t3_u55 2>&1 | tail -1
$PY $S/relabel.py --data $S/mini17/ph,$S/mini17/ph2 --out $D/rlp 2>&1 | tail -1
echo "付け直し gtr $(ls $D/rl | wc -l) u55 $(ls $D/rlu | wc -l) プール $(ls $D/rlp | wc -l)"
$PY $S/mini3.py train --data $D/rl,$D/rlu,$D/rlp --head $D/head_h0.pt 2>&1 | grep -E '試行|周 60|Error|Traceback'
for k in 0 1 2; do caffeinate -i $PY $S/mini4.py eval --ref $R --head $D/head_h0.pt --qwen-json $J --shard $k/3 --out $D/u40_h0_$k.json > $D/u40_h0_$k.log 2>&1 & done; wait
[ "$(cat $D/u40_h0_*.log | grep -c EVAL_DONE)" = 3 ] || { echo "評価が完走せず停止"; exit 1; }
cat $D/u40_h0_*.log | grep EVAL_DONE | awk '{split($3,a,"/");s+=a[1];n+=a[2];l+=$5;c+=$7;x+=$9} END{print "頭 h0: 成功",s"/"n,"持ち上げ",l,"5cm",c,"衝突",x}'
$PY -c "
import json,glob; R=sum((json.load(open(f)) for f in sorted(glob.glob('$D/u40_h0_?.json'))),[]); print('  ep0',sum(r['success'] for r in R if r['ep']==0),'/40')"
grep -h "成功 True" $D/u40_h0_*.log | cut -c1-80 || true
echo HFEAT_DONE
