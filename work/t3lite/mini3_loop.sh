#!/bin/zsh
# ★ 11/06 補正器つきの頭の DAgger。usage: mini3_loop.sh <補正器> <出力> [周の数]
cd ~/dev/PARC2026_pre; R=$1; D=$2; N=${3:-4}; mkdir -p $D; PY=./venv/bin/python; L=work/t2eval/.mac_busy; J=work/t3lite/ground5_Qwen3.5-0.8B_rot180_ft_gt_u40.json
while [ -f $L ]; do sleep 30; done; echo "mini3_loop $$" > $L
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
DATA=""
for r in {0..$((N-1))}; do
  if [ $r = 0 ]; then AR=(--eps 12); else AR=(--eps 8 --head $D/head_$((r-1)).pt --beta 0.3 --solved $D/r0); fi
  for k in 0 1 2 3 4 5; do caffeinate -i $PY work/t3lite/mini3.py teach --ref $R --out $D/r$r --seed $((r+1)) --shard $k/6 $AR > $D/teach_${r}_$k.log 2>&1 & done; wait
  DATA="$DATA${DATA:+,}$D/r$r"; echo "周 $r 収集:"; grep -h -E 'TEACH_DONE' $D/teach_${r}_*.log | cut -c1-60; grep -h -c Traceback $D/teach_${r}_*.log | paste -sd+ - | bc
  $PY work/t3lite/mini3.py train --data $DATA --head $D/head_$r.pt 2>&1 | grep -E '試行|周 |Error|Traceback'
  for mode in "--goal-noise 0" "--qwen-json $J"; do
    tag=${${mode// /_}//[^a-z0-9_]/}; tag=${tag:0:6}
    for k in 0 1 2 3 4 5; do caffeinate -i $PY work/t3lite/mini3.py eval --ref $R --head $D/head_$r.pt $=mode --shard $k/6 --out $D/u40_${r}_${tag}_$k.json > $D/u40_${r}_${tag}_$k.log 2>&1 & done; wait
    echo "周 $r u40 [$mode]:"; cat $D/u40_${r}_${tag}_*.log | grep -E 'EVAL_DONE|Traceback' | awk '{split($3,a,"/");s+=a[1];n+=a[2];l+=$5;c+=$7;x+=$9} END{print "成功",s"/"n,"持ち上げ",l,"5cm",c,"衝突",x}'
  done
done
rm -f $L; echo MINI3_DONE
