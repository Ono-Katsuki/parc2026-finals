#!/bin/zsh
# ★ 11/07 mini4 の DAgger の次。運ぶ・置く場面を足す: 本当の位置で動かし答えは補正器から(r3)+ 全データで学び直す
set -e
cd ~/dev/PARC2026_pre; R=work/t3lite/refd/dref4.pt; D=work/t3lite/mini4; PY=./venv/bin/python; L=work/t2eval/.mac_busy
until grep -q MINI4_DONE work/t3lite/day3.log; do sleep 30; ps aux | grep -q "[d]ay3.sh" || grep -q MINI4_DONE work/t3lite/day3.log || { echo "day3 が途中で止まった"; exit 1; }; done
while [ -f $L ]; do sleep 30; done; echo "day4 $$" > $L; trap 'rm -f $L' EXIT
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 SENSE_CLIP=.1 DRIVE_TRUE=1
for k in 0 1 2 3 4 5; do caffeinate -i $PY work/t3lite/mini4.py teach --ref $R --out $D/r3 --seed 4 --eps 8 --shard $k/6 > $D/teach_3_$k.log 2>&1 & done; wait
[ "$(cat $D/teach_3_*.log | grep -c TEACH_DONE)" = 6 ] || { echo "収集が完走せず停止"; exit 1; }
grep -h TEACH_DONE $D/teach_3_*.log | awk '{s+=$3;n+=$4;f+=$5} END{print "本当の位置で動かす 成功",s"/"n,"コマ",f}'
$PY work/t3lite/mini3.py train --data $D/r0,$D/r1,$D/r2,$D/r3 --head $D/head_3.pt 2>&1 | grep -E '試行|周 |Error|Traceback'
unset DRIVE_TRUE
for k in 0 1 2; do caffeinate -i $PY work/t3lite/mini4.py eval --ref $R --head $D/head_3.pt --qwen-json work/t3lite/ground7_u40.json --shard $k/3 --out $D/u40_3_$k.json > $D/u40_3_$k.log 2>&1 & done; wait
[ "$(cat $D/u40_3_*.log | grep -c EVAL_DONE)" = 3 ] || { echo "評価が完走せず停止"; exit 1; }
cat $D/u40_3_*.log | grep EVAL_DONE | awk '{split($3,a,"/");s+=a[1];n+=a[2];l+=$5;c+=$7;x+=$9} END{print "頭 r3 成功",s"/"n,"持ち上げ",l,"5cm",c,"衝突",x}'; grep -h "成功 True" $D/u40_3_*.log | cut -c1-90 || true
echo DAY4_DONE
