#!/bin/zsh
# ★ 11/06 超ミニ + DAgger の段階 1: 先生だけ(周 0)→ 生徒+先生の立て直し(周 1〜3)。学習は学習用 78 課題(u55 と重ならない)だけ、物差しは u40。本当の位置を渡す上限の測定。
cd ~/dev/PARC2026_pre; D=work/t3lite/mini; PY=./venv/bin/python; L=work/t2eval/.mac_busy
while [ -f $L ]; do sleep 60; done; echo "mini_loop $$" > $L
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
DATA=""
for r in 0 1 2 3; do
  head_arg=""; [ $r -gt 0 ] && head_arg="--head $D/head_$((r-1)).pt"
  eps=12; [ $r -gt 0 ] && eps=8
  [ -f $D/head_$r.pt ] || {
    for k in 0 1 2; do $PY work/t3lite/mini_dagger.py teach --out $D/r$r --eps $eps --seed $((r+1)) --shard $k/3 $=head_arg > $D/teach_${r}_$k.log 2>&1 & done; wait
    DATA="$DATA${DATA:+,}$D/r$r"
    grep -h TEACH_DONE $D/teach_${r}_*.log
    $PY work/t3lite/mini_dagger.py train --data $DATA --head $D/head_$r.pt 2>&1 | grep -E '試行|パラメータ|周 (5|30) |TRAIN_DONE|Error'
  }
  for k in 0 1 2; do $PY work/t3lite/mini_dagger.py eval --head $D/head_$r.pt --shard $k/3 --out $D/u40_${r}_$k.json > $D/u40_${r}_$k.log 2>&1 & done; wait
  echo "周 $r u40:"; grep -h EVAL_DONE $D/u40_${r}_*.log
done
rm -f $L; echo MINI_LOOP_DONE
