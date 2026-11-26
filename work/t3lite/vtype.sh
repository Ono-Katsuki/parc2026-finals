#!/bin/zsh
# ★ 11/09 頭と先生を同じ見える情報にそろえる: 物の種類 2 ビット(BOW_TYPE=1)+ 縁は種類ごとの半径・高さと推定位置から(本当の形を使わない、先生 17→16/80)。
#   周 0 は先生だけ(DRIVE_TRUE .6)→ 頭 → DAgger 2 周。見え方は dref4 4cm・near なし・置く判定のヒステリシス
set -e
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; L=work/t2eval/.mac_busy; R=work/t3lite/refd/dref4.pt; D=work/t3lite/mini14; mkdir -p $D; J=work/t3lite/ground8_u40.json
while [ -f $L ]; do sleep 30; done; echo "vtype $$" > $L; trap 'rm -f $L' EXIT
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2 SENSE_CLIP=.1 SENSE_GATE=.012 TFIX=1 DREF_CLIP=.04 PLACE_HYS=1 PLACE_NEAR=.04 BOW_TYPE=1
unset BOW BOW_ZERO RIM RIM_SIDE NEAR
sum() { cat $@ | grep EVAL_DONE | awk '{split($3,a,"/");s+=a[1];n+=a[2];l+=$5;c+=$7;x+=$9} END{print "成功",s"/"n,"持ち上げ",l,"5cm",c,"衝突",x}'; }
ev() { for k in 0 1 2; do caffeinate -i $PY work/t3lite/mini4.py eval --ref $R --head $1 --qwen-json $J --shard $k/3 --out $D/u40_$2_$k.json > $D/u40_$2_$k.log 2>&1 & done; wait
  [ "$(cat $D/u40_$2_*.log | grep -c EVAL_DONE)" = 3 ] || { echo "評価が完走せず停止"; exit 1; }
  echo "頭 $2:"; sum $D/u40_$2_*.log; $PY -c "
import json,glob; R=sum((json.load(open(f)) for f in sorted(glob.glob('$D/u40_$2_?.json'))),[]); print('  ep0',sum(r['success'] for r in R if r['ep']==0),'/40')"; grep -h "成功 True" $D/u40_$2_*.log | cut -c1-80 || true; }
teach() { for k in 0 1 2 3 4 5; do caffeinate -i $PY work/t3lite/mini4.py teach --ref $R --out $D/r$1 --seed $(($1+51)) --shard $k/6 ${@:2} > $D/teach_$1_$k.log 2>&1 & done; wait
  [ "$(cat $D/teach_$1_*.log | grep -c TEACH_DONE)" = 6 ] || { echo "収集が完走せず停止"; exit 1; }
  grep -h TEACH_DONE $D/teach_$1_*.log | awk '{s+=$3;n+=$4;f+=$5} END{print "収集 周 '$1' 成功",s"/"n,"コマ",f}'; }
DRIVE_TRUE=.6 teach 0 --eps 8; DATA=$D/r0; H=$D/head_v0.pt
$PY work/t3lite/mini3.py train --data $DATA --head $H 2>&1 | grep -E '試行|周 60|Error|Traceback'; ev $H v0
for r in 1 2; do
  DRIVE_TRUE=.6 teach $r --eps 8 --head $H --beta .3; DATA="$DATA,$D/r$r"; H=$D/head_v$r.pt
  $PY work/t3lite/mini3.py train --data $DATA --head $H 2>&1 | grep -E '試行|周 60|Error|Traceback'; ev $H v$r
done
echo VTYPE_DONE
