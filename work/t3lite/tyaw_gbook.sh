#!/bin/zsh
# ★ 11/11 78 課題の側の本 10 課題(立て掛けた本を棚から机へ)を本当の位置の先生で: 回転なし・元の掴み高さ / 手本の向き(−40°)+上端掴み
cd ~/dev/PARC2026_pre; export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2 PLACE_HYS=1 PLACE_NEAR=.04 TFIX=1 WIDE=1 MISSW=.002 INHAND=1 HF_HUB_OFFLINE=1 BDDL=work/t3lite/gtr_bddl INIT=work/none
S=work/t3lite; rm -f $S/tyaw_gbook_base.jsonl $S/tyaw_gbook_y40.jsonl $S/tyaw_gbook_y40lo.jsonl
( env YAW=0 ./venv/bin/python $S/tyaw.py STUDY 0,1 $S/tyaw_gbook_base.jsonl > $S/tyaw_gbook_base.log 2>&1 ) &
( env YAW=-40 OFF=0,0,0.10 ./venv/bin/python $S/tyaw.py STUDY 0,1 $S/tyaw_gbook_y40.jsonl > $S/tyaw_gbook_y40.log 2>&1 ) &
wait
env YAW=-40 ./venv/bin/python $S/tyaw.py STUDY 0,1 $S/tyaw_gbook_y40lo.jsonl > $S/tyaw_gbook_y40lo.log 2>&1
for k in base y40 y40lo; do echo "$k: 成功 $(grep -c '"ok": true' $S/tyaw_gbook_$k.jsonl) / $(wc -l < $S/tyaw_gbook_$k.jsonl | tr -d ' ') 完走 $(grep -c TYAW_DONE $S/tyaw_gbook_$k.log)"; done
echo GBOOK_DONE
