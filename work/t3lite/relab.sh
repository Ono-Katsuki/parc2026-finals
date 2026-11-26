#!/bin/zsh
# ★ 11/09 既存の手本 1 万試行超を今の先生(種類 2 ビットの縁・置く判定のヒステリシス)で付け直し(relabel.py、新しい手本で差 0.0 を確認済み)→ 頭 → u40
set -e
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; L=work/t2eval/.mac_busy; R=work/t3lite/refd/dref4.pt; D=work/t3lite/mini15; mkdir -p $D; J=work/t3lite/ground8_u40.json
while [ -f $L ]; do sleep 30; done; echo "relab $$" > $L; trap 'rm -f $L' EXIT
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2 SENSE_CLIP=.1 SENSE_GATE=.012 TFIX=1 DREF_CLIP=.04 PLACE_HYS=1 PLACE_NEAR=.04 BOW_TYPE=1
unset BOW BOW_ZERO RIM RIM_SIDE NEAR
S=work/t3lite; SRC=$S/mini7/r0,$S/mini7/r1,$S/mini7/r2,$S/mini7/r3,$S/mini7/r4,$S/mini7/r5,$S/mini11/r6,$S/mini11/r7,$S/mini12/r8,$S/mini12/r9,$S/mini13/r10,$S/mini13/r11,$S/mini14/r0,$S/mini14/r1
$PY $S/relabel.py --data $SRC --out $D/rl 2>&1 | tail -1
echo "付け直し $(ls $D/rl | wc -l) 試行"
$PY $S/mini3.py train --data $D/rl --head $D/head_rl.pt 2>&1 | grep -E '試行|周 60|Error|Traceback'
for k in 0 1 2; do caffeinate -i $PY $S/mini4.py eval --ref $R --head $D/head_rl.pt --qwen-json $J --shard $k/3 --out $D/u40_rl_$k.json > $D/u40_rl_$k.log 2>&1 & done; wait
[ "$(cat $D/u40_rl_*.log | grep -c EVAL_DONE)" = 3 ] || { echo "評価が完走せず停止"; exit 1; }
cat $D/u40_rl_*.log | grep EVAL_DONE | awk '{split($3,a,"/");s+=a[1];n+=a[2];l+=$5;c+=$7;x+=$9} END{print "頭 rl: 成功",s"/"n,"持ち上げ",l,"5cm",c,"衝突",x}'
$PY -c "
import json,glob; R=sum((json.load(open(f)) for f in sorted(glob.glob('$D/u40_rl_?.json'))),[]); print('  ep0',sum(r['success'] for r in R if r['ep']==0),'/40')"
grep -h "成功 True" $D/u40_rl_*.log | cut -c1-80 || true
echo RELAB_DONE
