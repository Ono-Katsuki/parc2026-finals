#!/bin/zsh
# ★ 11/12 公式と同じ「物が寝ている・立っていない」置き方(work/t3_gtr_init_z、make_init_zup.py)を本当の位置の先生で: 回転なし(YAW=0)と物の向きに合わせる(YAW=obj)の地力
cd ~/dev/PARC2026_pre; export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2 PLACE_HYS=1 PLACE_NEAR=.04 TFIX=1 WIDE=1 MISSW=.002 INHAND=1 HF_HUB_OFFLINE=1 BDDL=work/t3lite/zup_bddl INIT=work/t3_gtr_init_z RIM=1
S=work/t3lite; rm -f $S/tyaw_zup_?_?.jsonl
for Y in 0 obj; do
  ( env YAW=$Y ./venv/bin/python $S/tyaw.py KITCHEN,LIVING 0,1,2,3 $S/tyaw_zup_${Y[1]}_0.jsonl > $S/tyaw_zup_${Y[1]}_0.log 2>&1 < /dev/null ) &
  p1=$!
  ( env YAW=$Y ./venv/bin/python $S/tyaw.py STUDY 0,1,2,3 $S/tyaw_zup_${Y[1]}_1.jsonl > $S/tyaw_zup_${Y[1]}_1.log 2>&1 < /dev/null ) &
  p2=$!
  wait $p1 $p2
  echo "$(date '+%H:%M') z 上 init YAW=$Y: 成功 $(cat $S/tyaw_zup_${Y[1]}_?.jsonl | grep -c '"ok": true') / $(cat $S/tyaw_zup_${Y[1]}_?.jsonl | wc -l | tr -d ' ') 完走 $(cat $S/tyaw_zup_${Y[1]}_?.log | grep -c TYAW_DONE)"
done
echo TYAW_ZUP_DONE
