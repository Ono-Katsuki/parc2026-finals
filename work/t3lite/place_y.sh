#!/bin/zsh
# ★ 11/10 place_x の訂正版。mini3 は見当を Qwen の json から直に作るので ORACLE_PLACE(mini_dagger の gerr)は効いていなかった
#   → 走った x1 の実体は「Qwen の見当 ±5mm(補正器を留める)」。本当の置き場所は既存の TRUE_PLACE=1 で測る
#   使い方: place_y.sh <止めてある place_x.sh の pid>
set -e
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; D=work/t3lite/refd; M=work/t3lite/mini21; J=work/t3lite/ground810_u40.json
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
export SENSE_CLIP=.1 SENSE_GATE=.012 RIM=1 RIM_SIDE=eef BOW=32 TFIX=1 DREF_CLIP=.04 PLACE_HYS=1 PLACE_NEAR=.04 HELD_W=1 NEAR=$D/near5.pt WIDE=1 MISSW=.002 RIM_KEYS=bowl,plate,mug
sm() { cat $M/place_$1\_?.log | grep EVAL_DONE | awk -v t="$2" '{split($3,a,"/");s+=a[1];n+=a[2];l+=$5;c+=$7;x+=$9} END{print "置く段 " t ": 成功",s"/"n,"持ち上げ",l,"5cm",c,"衝突",x}'
  $PY -c "
import json,glob; R=sum((json.load(open(f)) for f in sorted(glob.glob('$M/place_$1_?.json'))),[]); print('  ep0',sum(r['success'] for r in R if r['ep']==0),'/40'); [print('   ',r['task'][:70],'ep',r['ep']) for r in R if r['success']]"; }
while [ "$(cat $M/place_x1_?.log | grep -c EVAL_DONE)" != 3 ]; do sleep 30; done
kill -KILL $1 2>/dev/null || true
sm x1 "Qwen の見当 ±5mm"
for k in 0 1 2; do TRUE_PLACE=1 caffeinate -i $PY work/t3lite/mini3.py eval --sense-teacher --ref $D/dref5.pt --qwen-json $J --shard $k/3 --out $M/place_xt_$k.json > $M/place_xt_$k.log 2>&1 & done; wait
[ "$(cat $M/place_xt_?.log | grep -c EVAL_DONE)" = 3 ] || { echo "測定が完走せず停止 xt"; exit 1; }
sm xt "本当の置き場所"
echo PLACEY_DONE
