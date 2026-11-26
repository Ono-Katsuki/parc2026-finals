#!/bin/zsh
# ★ 11/10 掴み直しで狙いをずらす(RETRY=1)を規則(推定の経路、dref4+near1)で。基準 7/80(perc55 old)
set -e
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; L=work/t2eval/.mac_busy; D=work/t3lite/refd; M=work/t3lite/mini18; J=work/t3lite/ground8_u40.json
while [ -f $L ]; do sleep 30; done; echo "retry $$" > $L; trap 'rm -f $L' EXIT
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
export SENSE_CLIP=.1 SENSE_GATE=.012 RIM=1 RIM_SIDE=eef BOW=32 TFIX=1 DREF_CLIP=.04 PLACE_HYS=1 PLACE_NEAR=.04 RETRY=1 NEAR=$D/near1.pt
for k in 0 1 2; do caffeinate -i $PY work/t3lite/mini3.py eval --sense-teacher --ref $D/dref4.pt --qwen-json $J --shard $k/3 --out $M/rule_retry_$k.json > $M/rule_retry_$k.log 2>&1 & done; wait
[ "$(cat $M/rule_retry_*.log | grep -c EVAL_DONE)" = 3 ] || { echo "測定が完走せず停止"; exit 1; }
cat $M/rule_retry_*.log | grep EVAL_DONE | awk '{split($3,a,"/");s+=a[1];n+=a[2];l+=$5;c+=$7;x+=$9} END{print "規則 + 掴み直しずらし: 成功",s"/"n,"持ち上げ",l,"5cm",c,"衝突",x}'
$PY -c "
import json,glob; R=sum((json.load(open(f)) for f in sorted(glob.glob('$M/rule_retry_?.json'))),[]); print('  ep0',sum(r['success'] for r in R if r['ep']==0),'/40')"
echo RETRY_DONE
