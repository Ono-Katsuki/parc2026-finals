#!/bin/zsh
# ★ 11/11 78 課題の側(u40 に無い課題)を本当の位置の先生で: いまの規則(回転なし)の地力を、評価 init と別の初期状態(順方向の終わり+ずらし)で測る
cd ~/dev/PARC2026_pre; export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2 PLACE_HYS=1 PLACE_NEAR=.04 TFIX=1 WIDE=1 MISSW=.002 INHAND=1 HF_HUB_OFFLINE=1 BDDL=work/t3lite/gtr_bddl INIT=work/none RIM=1
S=work/t3lite; rm -f $S/tyaw_g78_?.jsonl
( env YAW=0 ./venv/bin/python $S/tyaw.py KITCHEN 0,1 $S/tyaw_g78_0.jsonl > $S/tyaw_g78_0.log 2>&1 ) &
( env YAW=0 ./venv/bin/python $S/tyaw.py LIVING 0,1 $S/tyaw_g78_1.jsonl > $S/tyaw_g78_1.log 2>&1 ) &
wait
echo "78 課題(本を除く): 成功 $(cat $S/tyaw_g78_?.jsonl | grep -c '"ok": true') / $(cat $S/tyaw_g78_?.jsonl | wc -l | tr -d ' ') 完走 $(cat $S/tyaw_g78_?.log | grep -c TYAW_DONE)"
echo G78_DONE
