#!/bin/zsh
# ★ 11/10 置く段の伸びしろ: 推定の規則(rule_v2 a = 8/80・持ち上げ 26)で置き場所の見当だけ本当の位置にする。x1 = 補正器も留める(±5mm)、x2 = 補正器は自由、x3 = Qwen の見当のまま補正器だけ留める
set -e
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; D=work/t3lite/refd; M=work/t3lite/mini21; J=work/t3lite/ground810_u40.json
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
export SENSE_CLIP=.1 SENSE_GATE=.012 RIM=1 RIM_SIDE=eef BOW=32 TFIX=1 DREF_CLIP=.04 PLACE_HYS=1 PLACE_NEAR=.04 HELD_W=1 NEAR=$D/near5.pt WIDE=1 MISSW=.002 RIM_KEYS=bowl,plate,mug
for tag in $@; do
  unset ORACLE_PLACE PLACE_CLIP
  [ $tag = x1 ] && export ORACLE_PLACE=1 PLACE_CLIP=.005
  [ $tag = x2 ] && export ORACLE_PLACE=1
  [ $tag = x3 ] && export PLACE_CLIP=.005
  for k in 0 1 2; do caffeinate -i $PY work/t3lite/mini3.py eval --sense-teacher --ref $D/dref5.pt --qwen-json $J --shard $k/3 --out $M/place_$tag\_$k.json > $M/place_$tag\_$k.log 2>&1 & done; wait
  [ "$(cat $M/place_$tag\_*.log | grep -c EVAL_DONE)" = 3 ] || { echo "測定が完走せず停止 $tag"; exit 1; }
  cat $M/place_$tag\_*.log | grep EVAL_DONE | awk -v t=$tag '{split($3,a,"/");s+=a[1];n+=a[2];l+=$5;c+=$7;x+=$9} END{print "置く段 " t ": 成功",s"/"n,"持ち上げ",l,"5cm",c,"衝突",x}'
  $PY -c "
import json,glob; R=sum((json.load(open(f)) for f in sorted(glob.glob('$M/place_${tag}_?.json'))),[]); print('  ep0',sum(r['success'] for r in R if r['ep']==0),'/40'); [print('   ',r['task'][:70],'ep',r['ep']) for r in R if r['success']]"
done
echo PLACEX_DONE
