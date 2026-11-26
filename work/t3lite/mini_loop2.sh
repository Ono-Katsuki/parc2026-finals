#!/bin/zsh
# ★ 11/06 状態だけで決まる先生 + 1 手の生徒 + 全コマにラベルの DAgger。画像なし = 段取りを学習で置き換えられるかの測定。学習は 78 課題、物差しは u40。
cd ~/dev/PARC2026_pre; D=work/t3lite/mini2; mkdir -p $D; PY=./venv/bin/python; L=work/t2eval/.mac_busy
while [ -f $L ]; do sleep 60; done; echo "mini_loop2 $$" > $L
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
DATA=""
for r in 0 1 2 3 4; do
  if [ $r = 0 ]; then AR="--eps 12"; else AR="--eps 8 --head $D/head_$((r-1)).pt --beta 0.3 --solved $D/r0"; fi
  for k in 0 1 2; do $PY work/t3lite/mini_dagger.py teach --noimg --out $D/r$r --seed $((r+1)) --shard $k/3 --stride 1 $=AR > $D/teach_${r}_$k.log 2>&1 & done; wait
  DATA="$DATA${DATA:+,}$D/r$r"; echo "周 $r 収集:"; grep -h TEACH_DONE $D/teach_${r}_*.log
  $PY work/t3lite/mini_dagger.py train --noimg --data $DATA --head $D/head_$r.pt --epochs 60 2>&1 | grep -E '試行|周 60 |Error'
  for k in 0 1 2; do $PY work/t3lite/mini_dagger.py eval --head $D/head_$r.pt --shard $k/3 --out $D/u40_${r}_$k.json > $D/u40_${r}_$k.log 2>&1 & done; wait
  echo "周 $r u40:"; grep -h -E 'EVAL_DONE|Traceback' $D/u40_${r}_*.log
done
rm -f $L; echo MINI_LOOP_DONE
