#!/bin/zsh
# ★ 11/07 頭 v4 の DAgger。失敗で止まる。usage: mini4_loop.sh <補正器> <出力> [周の数]
set -e
cd ~/dev/PARC2026_pre; R=$1; D=$2; N=${3:-3}; mkdir -p $D; PY=./venv/bin/python; L=work/t2eval/.mac_busy
while [ -f $L ]; do sleep 30; done; echo "mini4 $$" > $L; trap 'rm -f $L' EXIT
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
sum() { cat $@ | grep EVAL_DONE | awk '{split($3,a,"/");s+=a[1];n+=a[2];l+=$5;c+=$7;x+=$9} END{print "成功",s"/"n,"持ち上げ",l,"5cm",c,"衝突",x}'; }
JS=(work/t3lite/ground5_ft5_q08_u40.json); [ -f work/t3lite/ground7_ok ] && JS+=(work/t3lite/ground7_u40.json)
DATA=""
for r in {0..$((N-1))}; do
  if [ $r = 0 ]; then AR=(--eps 8); else AR=(--eps 8 --head $D/head_$((r-1)).pt --beta 0.3); fi
  for k in 0 1 2 3 4 5; do caffeinate -i $PY work/t3lite/mini4.py teach --ref $R --out $D/r$r --seed $((r+1)) --shard $k/6 $AR > $D/teach_${r}_$k.log 2>&1 & done; wait
  [ "$(cat $D/teach_${r}_*.log | grep -c TEACH_DONE)" = 6 ] || { echo "収集が完走せず停止"; exit 1; }
  echo "周 $r 収集:"; grep -h TEACH_DONE $D/teach_${r}_*.log | awk '{s+=$3;n+=$4;f+=$5} END{print "成功",s"/"n,"コマ",f}'
  DATA="$DATA${DATA:+,}$D/r$r"; $PY work/t3lite/mini3.py train --data $DATA --head $D/head_$r.pt 2>&1 | grep -E '試行|周 |Error|Traceback'
  i=0; for J in $JS; do i=$((i+1))
    for k in 0 1 2; do caffeinate -i $PY work/t3lite/mini4.py eval --ref $R --head $D/head_$r.pt --qwen-json $J --shard $k/3 --out $D/u40_${r}_${i}_$k.json > $D/u40_${r}_${i}_$k.log 2>&1 & done; wait
    [ "$(cat $D/u40_${r}_${i}_*.log | grep -c EVAL_DONE)" = 3 ] || { echo "評価が完走せず停止"; exit 1; }
    echo "周 $r u40 [$J]:"; sum $D/u40_${r}_${i}_*.log; grep -h "成功 True" $D/u40_${r}_${i}_*.log | cut -c1-90 || true
  done
done
echo MINI4_DONE
